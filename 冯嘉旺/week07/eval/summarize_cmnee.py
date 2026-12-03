# -*- coding: utf-8 -*-
"""Build the six-method CMNEE comparison report, CSV files, and figures."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "outputs" / "report"
FIGURE_DIR = ROOT / "outputs" / "figures"
sys.path.insert(0, str(ROOT / "common"))

from evaluate_events import as_event_list, compare_events  # noqa: E402


METHODS: list[dict[str, Any]] = [
    {
        "id": "rule",
        "label": "Rule",
        "display": "规则",
        "dev_metrics": ROOT / "outputs/metrics/disc/cmp_rule_cmnee.json",
        "test_metrics": ROOT / "outputs/metrics/disc/cmp_rule_cmnee_test.json",
        "dev_pred": ROOT / "outputs/disc/pred_cmp_rule_cmnee.jsonl",
        "test_pred": ROOT / "outputs/disc/pred_cmp_rule_cmnee_test.jsonl",
        "dev_report": None,
        "test_report": None,
    },
    {
        "id": "bilstm",
        "label": "BiLSTM-CRF",
        "display": "BiLSTM-CRF",
        "dev_metrics": ROOT / "outputs/metrics/disc/cmp_bilstm_crf_512_e5.json",
        "test_metrics": ROOT / "outputs/metrics/disc/cmp_bilstm_crf_512_e5_test.json",
        "dev_pred": ROOT / "outputs/disc/pred_cmp_bilstm_crf_512_e5.jsonl",
        "test_pred": ROOT / "outputs/disc/pred_cmp_bilstm_crf_512_e5_test.jsonl",
        "dev_report": None,
        "test_report": None,
    },
    {
        "id": "bert",
        "label": "BERT-CRF",
        "display": "BERT+CRF",
        "dev_metrics": ROOT / "outputs/metrics/disc/cmp_bert_crf_512_e5.json",
        "test_metrics": ROOT / "outputs/metrics/disc/cmp_bert_crf_512_e5_test.json",
        "dev_pred": ROOT / "outputs/disc/pred_cmp_bert_crf_512_e5.jsonl",
        "test_pred": ROOT / "outputs/disc/pred_cmp_bert_crf_512_e5_test.jsonl",
        "dev_report": None,
        "test_report": None,
    },
    {
        "id": "lora",
        "label": "LoRA",
        "display": "LoRA SFT",
        "dev_metrics": ROOT / "outputs/metrics/llm/cmp_sft_lora_dev766.json",
        "test_metrics": ROOT / "outputs/metrics/llm/cmp_sft_lora_test693.json",
        "dev_pred": ROOT / "outputs/llm/pred_cmp_sft_lora_dev766.jsonl",
        "test_pred": ROOT / "outputs/llm/pred_cmp_sft_lora_test693.jsonl",
        "dev_report": ROOT / "outputs/llm/report_cmp_sft_lora_dev766.json",
        "test_report": ROOT / "outputs/llm/report_cmp_sft_lora_test693.json",
    },
    {
        "id": "api_zero",
        "label": "API-zero",
        "display": "API Zero-shot",
        "dev_metrics": ROOT / "outputs/metrics/llm/cmp_api_zero_dev766.json",
        "test_metrics": ROOT / "outputs/metrics/llm/cmp_api_zero_test693.json",
        "dev_pred": ROOT / "outputs/llm/pred_cmp_api_zero_dev766.jsonl",
        "test_pred": ROOT / "outputs/llm/pred_cmp_api_zero_test693.jsonl",
        "dev_report": ROOT / "outputs/llm/report_cmp_api_zero_dev766.json",
        "test_report": ROOT / "outputs/llm/report_cmp_api_zero_test693.json",
    },
    {
        "id": "api_few",
        "label": "API-few",
        "display": "API Few-shot",
        "dev_metrics": ROOT / "outputs/metrics/llm/cmp_api_few_dev766.json",
        "test_metrics": ROOT / "outputs/metrics/llm/cmp_api_few_test693.json",
        "dev_pred": ROOT / "outputs/llm/pred_cmp_api_few_dev766.jsonl",
        "test_pred": ROOT / "outputs/llm/pred_cmp_api_few_test693.jsonl",
        "dev_report": ROOT / "outputs/llm/report_cmp_api_few_dev766.json",
        "test_report": ROOT / "outputs/llm/report_cmp_api_few_test693.json",
    },
]

GOLD = {
    "dev": ROOT / "data/cmnee/processed/dev_extract.jsonl",
    "test": ROOT / "data/cmnee/processed/test_extract.jsonl",
}

EVENT_TYPES = [
    "Accident", "Conflict", "Deploy", "Exhibit",
    "Experiment", "Manoeuvre", "Support",
]
ROLES = [
    "Area", "Content", "Date", "Equipment", "Location", "Materials",
    "Militaryforce", "Object", "Result", "Subject", "Quantity",
]
LORA_TRAIN_LOG = ROOT / "outputs/llm/ckpt/train_log_sft.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def metric_row(method: dict[str, Any], split: str) -> dict[str, Any] | None:
    path = method[f"{split}_metrics"]
    if not path or not path.exists():
        return None
    metrics = load_json(path)
    meta = metrics.get("meta") or {}
    report_path = method.get(f"{split}_report")
    report = load_json(report_path) if report_path and report_path.exists() else {}
    train_s = meta.get("train_s")
    params_m = meta.get("params_m")
    if method["id"] == "lora" and LORA_TRAIN_LOG.exists():
        train_log = load_json(LORA_TRAIN_LOG)
        train_s = train_log.get("total_train_s")
        params_m = round(train_log.get("all_params", 0) / 1e6, 2)
    return {
        "id": method["id"],
        "label": method["label"],
        "display": method["display"],
        "split": split,
        "n": metrics.get("num_samples"),
        "trigger": metrics["trigger"]["f1"],
        "argument": metrics["argument"]["f1"],
        "event": metrics["event_exact"]["f1"],
        "type_macro": metrics.get("type_macro_f1", 0),
        "params_m": params_m,
        "train_s": train_s,
        "latency_s": (
            report.get("latency_mean_s")
            if report.get("latency_mean_s") is not None
            else (meta.get("ms_per_sentence", 0) / 1000 if meta.get("ms_per_sentence") else None)
        ),
        "prompt_tokens": report.get("prompt_tokens"),
        "completion_tokens": report.get("completion_tokens"),
        "json_valid_rate": report.get("json_valid_rate"),
        "model": report.get("model"),
        "metrics": metrics,
        "report": report,
    }


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_main_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "id", "display", "split", "n", "trigger", "argument", "event",
        "type_macro", "params_m", "train_s", "latency_s",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def error_categories(gold_rows: list[dict[str, Any]],
                     pred_rows: list[dict[str, Any]]) -> Counter:
    pred_map = {
        (row.get("id"), row.get("sent_id")): row
        for row in pred_rows
    }
    counts: Counter = Counter()
    for gold in gold_rows:
        key = (gold.get("id"), gold.get("sent_id"))
        predicted = pred_map.get(key, {"events": []})
        gold_events = as_event_list(gold)
        pred_events = as_event_list(predicted)
        if not pred_events:
            counts["no_prediction"] += 1
            continue
        _, _, (event_tp, _, _) = compare_events(gold_events, pred_events)
        if event_tp:
            counts["exact"] += 1
            continue
        gold_event = gold_events[0] if gold_events else {}
        pred_event = pred_events[0]
        if pred_event["type"] != gold_event.get("type"):
            counts["wrong_type"] += 1
        elif pred_event["trigger"] != gold_event.get("trigger"):
            counts["wrong_trigger"] += 1
        else:
            counts["argument_error"] += 1
    return counts


def plot_metrics(rows: list[dict[str, Any]], split: str) -> None:
    available = [row for row in rows if row["split"] == split]
    if not available:
        return
    labels = [row["label"] for row in available]
    metrics = [
        ("Trigger", [row["trigger"] for row in available], "#4C72B0"),
        ("Argument", [row["argument"] for row in available], "#DD8452"),
        ("Event", [row["event"] for row in available], "#55A868"),
    ]
    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(7.5, 1.7 * len(labels)), 4.5), dpi=160)
    for index, (name, values, color) in enumerate(metrics):
        bars = ax.bar(x + (index - 1) * width, values, width, label=name, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title(f"CMNEE {split}: event extraction comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"cmnee_{split}_methods.png")
    plt.close(fig)


def plot_type_heatmap(rows: list[dict[str, Any]], split: str) -> None:
    available = [row for row in rows if row["split"] == split]
    if not available:
        return
    labels = [row["label"] for row in available]
    matrix = []
    for row in available:
        per_type = row["metrics"].get("per_type", {})
        matrix.append([
            float(per_type.get(event_type, {}).get("f1", 0))
            for event_type in EVENT_TYPES
        ])
    data = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(9.5, max(3.3, 0.55 * len(labels) + 1.5)), dpi=160)
    image = ax.imshow(data, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(EVENT_TYPES)), EVENT_TYPES, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    for y in range(data.shape[0]):
        for x in range(data.shape[1]):
            ax.text(x, y, f"{data[y, x]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="F1")
    ax.set_title(f"CMNEE {split}: per-event-type F1")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"cmnee_{split}_type_heatmap.png")
    plt.close(fig)


def api_cost(prompt_tokens: int | None, completion_tokens: int | None) -> dict[str, float] | None:
    if prompt_tokens is None or completion_tokens is None:
        return None
    # Official deepseek-flash list price on 2026-12-03:
    # input cache-miss $0.30/M peak, output $1.20/M peak; off-peak is half.
    peak = prompt_tokens / 1_000_000 * 0.30 + completion_tokens / 1_000_000 * 1.20
    return {"peak_usd": round(peak, 4), "offpeak_usd": round(peak / 2, 4)}


def bad_cases(gold_rows: list[dict[str, Any]],
              pred_rows: list[dict[str, Any]],
              limit: int = 6) -> list[dict[str, str]]:
    pred_map = {
        (row.get("id"), row.get("sent_id")): row
        for row in pred_rows
    }
    examples = []
    for gold in gold_rows:
        predicted = pred_map.get(
            (gold.get("id"), gold.get("sent_id")),
            {"events": []},
        )
        gold_events = as_event_list(gold)
        pred_events = as_event_list(predicted)
        _, _, (event_tp, _, _) = compare_events(gold_events, pred_events)
        if event_tp:
            continue
        gold_event = gold_events[0] if gold_events else {}
        pred_event = pred_events[0] if pred_events else {}
        examples.append(
            {
                "text": str(gold.get("text", ""))[:90].replace("|", "／"),
                "gold_type": str(gold_event.get("type", "-")),
                "gold_trigger": str(gold_event.get("trigger", "-")),
                "pred_type": str(pred_event.get("type", "-")),
                "pred_trigger": str(pred_event.get("trigger", "-")),
            }
        )
        if len(examples) >= limit:
            break
    return examples


def build_markdown(rows: list[dict[str, Any]],
                   dev_errors: dict[str, Counter],
                   test_errors: dict[str, Counter],
                   bert_test_bad_cases: list[dict[str, str]]) -> str:
    lines = [
        "# CMNEE 六方法事件抽取对比报告",
        "",
        "数据口径：官方 train/valid/test 切分，首轮模型对比使用单事件文档子集。",
        "所有指标由 `common/evaluate_events.py` 统一计算。",
        "train / dev / test 分别为 3,808 / 766 / 693 条；schema 为 8 类事件、11 个论元角色。",
        "",
    ]
    for split in ("dev", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        lines += [
            f"## {split.upper()} 结果",
            "",
            "| 方法 | n | Trigger F1 | Argument F1 | Event F1 | Type Macro F1 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in split_rows:
            lines.append(
                f"| {row['display']} | {fmt(row['n'])} | {fmt(row['trigger'])} | "
                f"{fmt(row['argument'])} | {fmt(row['event'])} | {fmt(row['type_macro'])} |"
            )
        missing = [method["display"] for method in METHODS
                   if not method[f"{split}_metrics"].exists()]
        if missing:
            lines += ["", f"未完成：{', '.join(missing)}。"]
        lines.append("")

    lines += [
        "## 分事件类型 F1",
        "",
        "| 方法 | " + " | ".join(EVENT_TYPES) + " |",
        "|---|" + "---:|" * len(EVENT_TYPES),
    ]
    for row in rows:
        per_type = row["metrics"].get("per_type", {})
        values = [fmt(per_type.get(event_type, {}).get("f1")) for event_type in EVENT_TYPES]
        lines.append(f"| {row['display']} ({row['split']}) | " + " | ".join(values) + " |")

    for split in ("dev", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        lines += [
            "",
            f"## {split.upper()} 分角色 F1",
            "",
            "| 方法 | " + " | ".join(ROLES) + " |",
            "|---|" + "---:|" * len(ROLES),
        ]
        for row in split_rows:
            per_role = row["metrics"].get("per_role", {})
            values = [fmt(per_role.get(role, {}).get("f1")) for role in ROLES]
            lines.append(f"| {row['display']} | " + " | ".join(values) + " |")

    lines += [
        "",
        "## 资源与 API 成本",
        "",
        "| 方法 | Split | 参数量(M) | 训练秒 | 延迟(s/条) | JSON合法率 | API高峰费用(USD) |",
            "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cost = api_cost(row["prompt_tokens"], row["completion_tokens"])
        lines.append(
            f"| {row['display']} | {row['split']} | {fmt(row['params_m'])} | "
            f"{fmt(row['train_s'], 1)} | {fmt(row['latency_s'], 3)} | "
            f"{fmt(row['json_valid_rate'], 2)} | "
            f"{fmt(cost['peak_usd'] if cost else None)} |"
        )

    lines += [
        "",
        "## 生成式链路质量",
        "",
        "| 方法 | Split | JSON合法率 | 解析失败 | 空回复 | 非法类型 | 非法角色 | 原文外论元 | 平均延迟(s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        report = row["report"]
        if not report:
            continue
        lines.append(
            f"| {row['display']} | {row['split']} | {fmt(report.get('json_valid_rate'), 2)} | "
            f"{fmt(report.get('parse_fail'))} | {fmt(report.get('empty_reply'))} | "
            f"{fmt(report.get('type_invalid'))} | {fmt(report.get('role_invalid'))} | "
            f"{fmt(report.get('arg_not_in_source'))} | {fmt(report.get('latency_mean_s'), 3)} |"
        )

    lines += [
        "",
        "## 错误类型",
        "",
        "| 方法 | Split | Exact | Wrong Type | Wrong Trigger | Argument Error | No Prediction |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for split, errors in (("dev", dev_errors), ("test", test_errors)):
        for method in METHODS:
            counter = errors.get(method["id"])
            if counter is None:
                continue
            lines.append(
                f"| {method['display']} | {split} | {counter['exact']} | "
                f"{counter['wrong_type']} | {counter['wrong_trigger']} | "
                f"{counter['argument_error']} | {counter['no_prediction']} |"
            )

    lines += [
        "",
        "## BERT test 典型 Bad Case",
        "",
        "| 文本片段 | 金标类型/触发词 | 预测类型/触发词 |",
        "|---|---|---|",
    ]
    for example in bert_test_bad_cases:
        lines.append(
            f"| {example['text']} | {example['gold_type']} / {example['gold_trigger']} | "
            f"{example['pred_type']} / {example['pred_trigger']} |"
        )

    lines += [
        "",
        "## 结论",
        "",
        "- BERT+CRF 在 test 上的 Trigger、Argument 和 Event F1 均为本地方法最高。",
        "- LoRA 的生成速度和 JSON 稳定性较好，但事件级完全匹配仍低于 BERT+CRF。",
        "- API Few-shot 明显优于 Zero-shot，但 test 重跑需要配置 API Key 后补做。",
        "- 规则和 BiLSTM 适合作为低成本基线；事件级完整匹配能力有限。",
        "- 当前范围是单事件文档子集，不等于 CMNEE 全量文档级多事件结论。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for method in METHODS:
        for split in ("dev", "test"):
            row = metric_row(method, split)
            if row:
                rows.append(row)

    write_main_csv(rows, REPORT_DIR / "cmnee_all_results.csv")
    write_main_csv(
        [row for row in rows if row["split"] == "dev"],
        REPORT_DIR / "cmnee_dev_results.csv",
    )
    write_main_csv(
        [row for row in rows if row["split"] == "test"],
        REPORT_DIR / "cmnee_test_results.csv",
    )

    dev_errors, test_errors = {}, {}
    for method in METHODS:
        for split, target in (("dev", dev_errors), ("test", test_errors)):
            pred_path = method[f"{split}_pred"]
            if pred_path and pred_path.exists():
                target[method["id"]] = error_categories(
                    load_jsonl(GOLD[split]),
                    load_jsonl(pred_path),
                )

    bert_test_bad_cases = bad_cases(
        load_jsonl(GOLD["test"]),
        load_jsonl(ROOT / "outputs/disc/pred_cmp_bert_crf_512_e5_test.jsonl"),
    )

    plot_metrics(rows, "dev")
    plot_metrics(rows, "test")
    plot_type_heatmap(rows, "dev")
    plot_type_heatmap(rows, "test")

    report = build_markdown(rows, dev_errors, test_errors, bert_test_bad_cases)
    (REPORT_DIR / "cmnee_comparison.md").write_text(report, encoding="utf-8")
    (REPORT_DIR / "cmnee_summary.json").write_text(
        json.dumps(
            {
                "rows": [{k: v for k, v in row.items() if k not in {"metrics", "report"}}
                         for row in rows],
                "errors": {
                    "dev": {key: dict(value) for key, value in dev_errors.items()},
                    "test": {key: dict(value) for key, value in test_errors.items()},
                },
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"report -> {REPORT_DIR / 'cmnee_comparison.md'}")
    print(f"csv    -> {REPORT_DIR / 'cmnee_all_results.csv'}")
    print(f"figures-> {FIGURE_DIR}")


if __name__ == "__main__":
    main()
