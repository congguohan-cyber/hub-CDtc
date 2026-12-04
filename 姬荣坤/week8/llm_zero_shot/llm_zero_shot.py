#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
llm_zero_shot.py —— 用 DeepSeek 大模型做零样本（zero-shot）语义匹配
======================================================================

任务：给两句话，判断是否表达同一个意思（相关 label=1，不相关 label=0）。
本脚本不做任何训练，直接让大模型逐条判断，再根据模型的返回结果计算指标。

流程：
  1. 读取 data/test.jsonl 的前 N 条（默认 200 条，和参考脚本一样取前 N）；
  2. 对每条构造 prompt，调用 DeepSeek，要求只输出 {"label": 0} 或 {"label": 1}；
  3. 解析返回（兼容 JSON / 裸 0-1 / 中文“相关/不相关”），与真实 label 对比；
  4. 计算 Accuracy / Precision / Recall / F1（相关类）/ 加权 F1 / 混淆矩阵，
     并把逐条预测、原始响应、指标分别存成 jsonl / json。

API 说明（与 week7 api_few_shot.py 保持一致）：
  - 走 DeepSeek 的 Anthropic 兼容端点：/anthropic/v1/messages
  - 默认模型 deepseek-flash，temperature=0（贪心，结果可复现）
  - 默认关闭 thinking（thinking={"type":"disabled"}）：分类任务不需要思维链，
    响应更快、更省 token，也让返回格式更稳定；如果端点不支持会自动去掉重试。

密钥：
  - 优先 --api_key，其次环境变量 DEEPSEEK_API_KEY
  - PowerShell 示例：$env:DEEPSEEK_API_KEY="sk-xxx"

用法（任意目录执行均可，路径默认相对本文件位置）：
  python llm_zero_shot.py
  python llm_zero_shot.py --n 200 --model_name deepseek-flash
  python llm_zero_shot.py --start 200 --n 200      # 换一批（第 201~400 条）
  python llm_zero_shot.py --sleep 0.2              # 控制请求频率

产物（默认在脚本所在目录 outputs/llm_zero_shot/）：
  llm_zero_shot_predictions.jsonl  逐条：句子、label、pred、原始返回、耗时
  llm_zero_shot_metrics.json       指标 + 配置 + prompt + 运行时间
  llm_zero_shot_console.log        本次运行的完整屏幕输出

依赖：requests, tqdm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

# ── 默认路径：脚本在 homework/outputs/llm_zero_shot/ 下 ─────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
HOMEWORK_DIR = SCRIPT_DIR.parents[1]          # outputs/llm_zero_shot → homework
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR

API_URL = "https://api.deepseek.com/anthropic/v1/messages"
DEFAULT_MODEL = "deepseek-flash"
TEMPERATURE = 0.0
MAX_TOKENS = 32

SYSTEM_PROMPT = (
    "你是一名中文语义匹配标注员。请判断两句话是否在表达同一类诉求/同一个问题（语义相关），"
    "不要只看字面是否相似。\n"
    "- 忽略措辞、语序、口语化、错别字、缩写、句子长短和省略；\n"
    "- 只要核心意图相同（例如都在问还款时间、都在问怎么关闭），就判相关；\n"
    "- 如果问的是不同的事情（即使有相同关键词），判不相关。\n"
    '只输出一个 JSON 对象：{"label": 1} 表示相关，{"label": 0} 表示不相关。不要解释。'
)

USER_TEMPLATE = "句子1：{sentence1}\n句子2：{sentence2}\n\n这两句话是否相关？只输出 JSON。"


# ============================================================================
# 1. 数据
# ============================================================================

def load_rows(path: Path, start: int, n: int) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if line_no < start:
                continue
            row = json.loads(line)
            rows.append({
                "sentence1": str(row["sentence1"]),
                "sentence2": str(row["sentence2"]),
                "label": int(row["label"]),
            })
            if len(rows) >= n:
                break
    if not rows:
        raise ValueError(f"{path} 从第 {start} 行起没有读到样本")
    return rows


# ============================================================================
# 2. 调用 DeepSeek
# ============================================================================

def call_api(api_key: str, api_base: str, model: str, user_content: str,
             max_tokens: int, temperature: float, max_retries: int) -> tuple[str, str]:
    """返回 (模型文本, 错误信息)；成功时错误信息为空字符串。"""
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": SYSTEM_PROMPT,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": user_content}],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    last_error = ""
    for attempt in range(max_retries):
        try:
            resp = requests.post(api_base, headers=headers, json=payload, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                text = "".join(
                    str(block.get("text", ""))
                    for block in data.get("content", [])
                    if block.get("type") == "text"
                ).strip()
                if text:
                    return text, ""
                last_error = "空响应"
                time.sleep(0.5)
                continue

            if resp.status_code == 429:
                last_error = "HTTP 429（限流）"
                time.sleep(2 ** attempt + 1)
                continue

            if resp.status_code in (401, 403):
                return "", f"HTTP {resp.status_code} 鉴权失败，请检查 DEEPSEEK_API_KEY"

            # 某些端点不支持 thinking 参数：去掉后重试一次
            if resp.status_code == 400 and "thinking" in resp.text.lower():
                payload.pop("thinking", None)
                last_error = "thinking 参数不被支持，已去掉重试"
                continue

            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            time.sleep(1 + attempt)
        except Exception as exc:                     # 网络异常 / 超时
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1 + attempt)

    return "", last_error or "重试次数耗尽"


# ============================================================================
# 3. 解析模型输出
# ============================================================================

def extract_json_object(text: str) -> dict | None:
    """从模型返回里截取第一个合法 JSON 对象（容忍 ```json 包裹与前后废话）。"""
    start = text.find("{")
    while start >= 0:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)
    return None


def normalize_label(value) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if value >= 0.5 else 0
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "相关", "同义", "相同", "是"):
        return 1
    if text in ("0", "false", "no", "n", "不相关", "不同义", "不同", "否"):
        return 0
    return None


def parse_label(raw: str) -> int | None:
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()

    obj = extract_json_object(text)
    if isinstance(obj, dict):
        for key in ("label", "related", "prediction", "is_related", "result"):
            if key in obj:
                label = normalize_label(obj[key])
                if label is not None:
                    return label

    match = re.search(r'"(?:label|related)"\s*:\s*"?([01])"?', text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))

    # 兜底：中文判断 / 裸 0-1
    if re.search(r"不相关|不同义|不同", text):
        return 0
    if re.search(r"相关|同义|相同", text):
        return 1
    match = re.fullmatch(r"\s*([01])\s*", text)
    return int(match.group(1)) if match else None


# ============================================================================
# 4. 指标
# ============================================================================

def binary_metrics(labels: list[int], preds: list[int]) -> dict:
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    total = tp + fp + tn + fn

    def prf(tp_: int, fp_: int, fn_: int) -> tuple[float, float, float]:
        precision = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        recall = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    precision, recall, f1 = prf(tp, fp, fn)
    _, _, neg_f1 = prf(tn, fn, fp)
    n_pos, n_neg = tp + fn, tn + fp
    f1_weighted = (f1 * n_pos + neg_f1 * n_neg) / total if total else 0.0

    return {
        "n": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_weighted": f1_weighted,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


# ============================================================================
# 5. 输出
# ============================================================================

class Tee:
    """把 stdout 同时写到控制台和文件。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


# ============================================================================
# 6. 主流程
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepSeek zero-shot 语义匹配（测试集前 N 条）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--api_key", default=os.environ.get("DEEPSEEK_API_KEY", ""),
                        type=str, help="DeepSeek API key；默认读环境变量 DEEPSEEK_API_KEY")
    parser.add_argument("--api_base", default=API_URL, type=str)
    parser.add_argument("--model_name", default=DEFAULT_MODEL, type=str)
    parser.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR), type=str)
    parser.add_argument("--split_file", default="test.jsonl", type=str)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), type=str)
    parser.add_argument("--n", default=200, type=int, help="评测条数")
    parser.add_argument("--start", default=0, type=int, help="从第几条开始（0-based）")
    parser.add_argument("--sleep", default=0.1, type=float, help="每次请求后的间隔秒数")
    parser.add_argument("--max_retries", default=4, type=int)
    parser.add_argument("--max_tokens", default=MAX_TOKENS, type=int)
    parser.add_argument("--temperature", default=TEMPERATURE, type=float)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.api_key:
        print("[错误] 没有 API key：请用 --api_key sk-xxx，或设置环境变量 DEEPSEEK_API_KEY。")
        return 2

    data_path = Path(args.data_dir).resolve() / args.split_file
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    console_path = out_dir / "llm_zero_shot_console.log"
    log_file = console_path.open("w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)

    try:
        print("=" * 78)
        print("DeepSeek Zero-Shot 语义匹配")
        print("=" * 78)
        print(f"数据文件   : {data_path}")
        print(f"模型       : {args.model_name}  (temperature={args.temperature:g}, "
              f"thinking=disabled)")
        print(f"样本       : 第 {args.start} 条起的前 {args.n} 条")
        print(f"输出目录   : {out_dir}")

        if not data_path.exists():
            print(f"[错误] 找不到数据文件：{data_path}")
            return 2

        rows = load_rows(data_path, args.start, args.n)
        n_pos = sum(r["label"] for r in rows)
        print(f"实际读入   : {len(rows)} 条（正例 {n_pos}，负例 {len(rows) - n_pos}）")

        results: list[dict] = []
        valid = 0
        failed = 0
        consecutive_failures = 0
        started = time.time()

        for index, row in enumerate(tqdm(rows, desc="LLM 预测", file=sys.stdout)):
            user_content = USER_TEMPLATE.format(sentence1=row["sentence1"],
                                                sentence2=row["sentence2"])
            t0 = time.time()
            raw, error = call_api(
                api_key=args.api_key,
                api_base=args.api_base,
                model=args.model_name,
                user_content=user_content,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                max_retries=args.max_retries,
            )
            elapsed_ms = round((time.time() - t0) * 1000, 1)
            pred = parse_label(raw) if not error else None

            if error and "鉴权失败" in error:
                print(f"\n[错误] {error}")
                return 2

            if pred is None:
                failed += 1
                consecutive_failures += 1
                if error:
                    print(f"\n[请求失败 #{index}] {error}")
                else:
                    print(f"\n[解析失败 #{index}] raw={raw[:120]!r}")
                if consecutive_failures >= 5:
                    print("\n[错误] 连续 5 条失败，停止请求，请检查 key / 网络 / 模型名。")
                    break
            else:
                valid += 1
                consecutive_failures = 0

            results.append({
                "index": args.start + index,
                "sentence1": row["sentence1"],
                "sentence2": row["sentence2"],
                "label": row["label"],
                "pred": pred,
                "correct": (pred == row["label"]) if pred is not None else None,
                "raw_response": raw,
                "error": error,
                "latency_ms": elapsed_ms,
            })
            time.sleep(args.sleep)

        elapsed = time.time() - started
        valid_rows = [r for r in results if r["pred"] is not None]
        if not valid_rows:
            print("\n[错误] 没有任何有效预测，无法计算指标。")
            return 2

        metrics = binary_metrics(
            [r["label"] for r in valid_rows],
            [r["pred"] for r in valid_rows],
        )
        coverage = len(valid_rows) / len(results) if results else 0.0

        print("\n" + "=" * 78)
        print("Zero-Shot 测试结果")
        print("=" * 78)
        print(f"请求条数   : {len(results)}")
        print(f"有效响应   : {len(valid_rows)}（解析成功 {coverage:.1%}）")
        print(f"失败/解析失败: {failed}")
        print(f"Accuracy   : {metrics['accuracy']:.4f}")
        print(f"Precision  : {metrics['precision']:.4f}   (相关类 label=1)")
        print(f"Recall     : {metrics['recall']:.4f}   (相关类 label=1)")
        print(f"F1         : {metrics['f1']:.4f}   (相关类 label=1)")
        print(f"F1 weighted: {metrics['f1_weighted']:.4f}   (仅参考)")
        cm = metrics["confusion_matrix"]
        print(f"混淆矩阵   : TP={cm['tp']}  FP={cm['fp']}  FN={cm['fn']}  TN={cm['tn']}")
        print(f"耗时       : {elapsed:.1f}s（{elapsed / max(len(results), 1) * 1000:.0f} ms/条）")

        label_ratio = sum(r["label"] for r in results) / len(results)
        print(f"参考线     : 全判相关 Acc={label_ratio:.4f}  "
              f"F1={2 * label_ratio / (1 + label_ratio):.4f}（正例占比 {label_ratio:.2%}）")

        # ── 保存逐条预测 ────────────────────────────────────────────────
        pred_path = out_dir / "llm_zero_shot_predictions.jsonl"
        with pred_path.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # ── 保存指标 ────────────────────────────────────────────────────
        payload = {
            "method": "LLM zero-shot (DeepSeek)",
            "meta": {
                "model": args.model_name,
                "api_base": args.api_base,
                "temperature": args.temperature,
                "thinking": "disabled",
                "max_tokens": args.max_tokens,
                "n_requested": len(results),
                "n_valid": len(valid_rows),
                "n_failed": failed,
                "coverage": coverage,
                "data_file": str(data_path),
                "start_index": args.start,
                "elapsed_sec": round(elapsed, 1),
                "ms_per_item": round(elapsed / max(len(results), 1) * 1000, 1),
                "system_prompt": SYSTEM_PROMPT,
                "user_template": USER_TEMPLATE,
            },
            "metrics": metrics,
        }
        metrics_path = out_dir / "llm_zero_shot_metrics.json"
        metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                encoding="utf-8")

        print(f"\n逐条预测   → {pred_path}")
        print(f"指标       → {metrics_path}")
        print(f"日志       → {console_path}")
        return 0

    finally:
        sys.stdout = original_stdout
        log_file.close()


if __name__ == "__main__":
    sys.exit(main())
