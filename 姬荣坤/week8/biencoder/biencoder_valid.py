#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
biencoder_valid.py —— 用训练好的 BiEncoder checkpoint 在测试集上做最终验证
==========================================================================

这个脚本**只做推理和评测，不训练、也不重新调阈值**：
  - 模型结构、BERT 路径、max_length、余弦阈值全部从 checkpoint 里读；
  - 测试集只用来算指标，不会回头改任何参数；
  - 输出 Accuracy / Precision / Recall / F1（相关类）/ 加权 F1 / AUC / 混淆矩阵。

默认读取：
  checkpoint : homework/outputs/biencoder/biencoder_best.pt
  测试集     : homework/data/test.jsonl
  结果       : homework/outputs/biencoder/biencoder_test_eval.json

用法（任意目录执行均可）：
  python biencoder_valid.py
  python biencoder_valid.py --split validation        # 顺便看验证集
  python biencoder_valid.py --limit 500               # 只评前 500 条（冒烟）
  python biencoder_valid.py --threshold 0.65          # 手动指定阈值
  python biencoder_valid.py --batch-size 128
  python biencoder_valid.py --save-predictions preds.jsonl

说明：
  - 阈值来自 checkpoint（训练时在校准集上选的），不是在这里用测试集重新搜的；
    这样测试集才是「没被调过参」的干净评测。
  - checkpoint 里也记录了训练结束时的测试指标，脚本会一并打印，方便核对。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import BertTokenizer

# ── 保证能 import 同目录下的训练脚本（biencoder_train.py）──────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from biencoder_train import (  # noqa: E402  （放在 sys.path 处理之后）
        BiEncoder,
        PairDataset,
        evaluate,
        load_pairs,
        make_collate_fn,
    )
except ModuleNotFoundError as exc:
    if exc.name in ("biencoder_train", "biencoder"):
        raise SystemExit(
            "找不到训练脚本 biencoder_train.py：\n"
            "请把 biencoder_train.py 和 biencoder_valid.py 放在同一目录（homework/biencoder/）。"
        ) from exc
    raise

HOMEWORK_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = HOMEWORK_DIR / "data"
DEFAULT_CKPT = HOMEWORK_DIR / "outputs" / "biencoder" / "biencoder_best.pt"
DEFAULT_OUTPUT_DIR = HOMEWORK_DIR / "outputs" / "biencoder"

SPLIT_FILES = {
    "test": "test.jsonl",
    "validation": "validation.jsonl",
    "train": "train_sample_10k.jsonl",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用训练好的 BiEncoder checkpoint 在测试集上验证",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CKPT), type=str,
                        help="训练产出的 biencoder_best.pt")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), type=str)
    parser.add_argument("--split", default="test", choices=list(SPLIT_FILES),
                        help="评测哪个 split（默认 test）")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), type=str,
                        help="结果 json 的默认保存目录")
    parser.add_argument("--save-json", default="", type=str,
                        help="结果 json 路径（默认 <output-dir>/biencoder_<split>_eval.json）")
    parser.add_argument("--save-predictions", default="", type=str,
                        help="可选：把逐对分数/预测另存为 jsonl")
    parser.add_argument("--threshold", default=None, type=float,
                        help="手动覆盖阈值（默认用 checkpoint 里的）")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--limit", default=0, type=int,
                        help="只评前 N 条（0=全量）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ckpt_path = Path(args.checkpoint).resolve()
    data_path = Path(args.data_dir).resolve() / SPLIT_FILES[args.split]
    print("=" * 78)
    print("BiEncoder 验证（不训练，阈值来自 checkpoint）")
    print("=" * 78)

    if not ckpt_path.exists():
        print(f"[错误] 找不到 checkpoint：{ckpt_path}")
        print("       请先运行 biencoder.py 训练，或用 --checkpoint 指定路径。")
        return 2
    if not data_path.exists():
        print(f"[错误] 找不到数据文件：{data_path}")
        return 2

    # ── 设备 ────────────────────────────────────────────────────────────
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[警告] 指定了 cuda 但当前环境不可用，回退 cpu。")
        device = torch.device("cpu")

    # ── checkpoint ──────────────────────────────────────────────────────
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    threshold = float(args.threshold) if args.threshold is not None else float(ckpt["threshold"])
    bert_path = Path(ckpt.get("bert_path", HOMEWORK_DIR / "bert-base-chinese"))
    pool = ckpt.get("pool", "mean")
    num_hidden_layers = int(ckpt.get("num_hidden_layers", 0) or 0)
    max_length = int(ckpt.get("max_length", 64))
    best_epoch = ckpt.get("best_epoch", "?")

    print(f"checkpoint : {ckpt_path}")
    print(f"BERT 路径  : {bert_path}")
    print(f"设备       : {device}"
          + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(f"模型配置   : pool={pool}, layers={num_hidden_layers}, max_length={max_length}")
    print(f"判别阈值   : {threshold:.4f}"
          + ("（命令行覆盖）" if args.threshold is not None else "（来自 checkpoint）"))
    print(f"最佳 epoch : {best_epoch}")

    if not bert_path.exists():
        print(f"[错误] checkpoint 里的 BERT 路径不存在：{bert_path}")
        print("       可用 --checkpoint 换一个 checkpoint，或把 bert-base-chinese 放回原位置。")
        return 2

    # ── 数据 ────────────────────────────────────────────────────────────
    pairs = load_pairs(data_path, args.limit)
    print(f"数据       : {data_path}  ({len(pairs):,} 对)")

    tokenizer = BertTokenizer.from_pretrained(str(bert_path))
    dataset = PairDataset(pairs, tokenizer, max_length)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    # ── 模型 ────────────────────────────────────────────────────────────
    model = BiEncoder(bert_path, pool=pool, dropout=0.1,
                      num_hidden_layers=num_hidden_layers).to(device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if missing or unexpected:
        print(f"[警告] state_dict 不完全匹配：missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量 : {n_params / 1e6:.1f}M")

    # ── 评测 ────────────────────────────────────────────────────────────
    print("\n开始评测...")
    t0 = time.time()
    result = evaluate(model, dataset, device, args.batch_size, collate_fn,
                      threshold=threshold)
    elapsed = time.time() - t0
    metrics = result["metrics"]
    sims = result["scores"]
    labels = result["labels"]

    print("\n" + "=" * 78)
    print(f"{args.split} 集结果（{metrics.n:,} 条，阈值 {threshold:.4f}）")
    print("=" * 78)
    print(f"  Accuracy    : {metrics.accuracy:.4f}")
    print(f"  Precision   : {metrics.precision:.4f}   (相关类 label=1)")
    print(f"  Recall      : {metrics.recall:.4f}   (相关类 label=1)")
    print(f"  F1          : {metrics.f1:.4f}   (相关类 label=1)")
    print(f"  F1 weighted : {metrics.f1_weighted:.4f}   (仅参考)")
    print(f"  AUC         : {result['auc']:.4f}")
    print(f"  混淆矩阵    : TP={metrics.tp}  FP={metrics.fp}  "
          f"FN={metrics.fn}  TN={metrics.tn}")
    print(f"  相似度区间  : {sims.min():.4f} ~ {sims.max():.4f}")
    print(f"  判正例比例  : {float(np.mean(sims >= threshold)):.4f}")
    print(f"  耗时        : {elapsed:.1f}s "
          f"({elapsed / max(len(pairs), 1) * 1000:.2f} ms/对)")

    # 和训练时记录在 checkpoint 里的测试指标对照（仅当用默认 test + 默认阈值）
    recorded = ckpt.get("test_metrics")
    if (args.split == "test" and args.threshold is None
            and isinstance(recorded, dict) and "f1" in recorded):
        print(f"\n  对照：checkpoint 记录的训练结束时测试集 "
              f"Acc={recorded.get('accuracy', float('nan')):.4f}  "
              f"F1={recorded['f1']:.4f}")

    # 参考线：全判相关
    pos_ratio = float(np.mean(labels == 1))
    all_pos_f1 = 2 * pos_ratio / (1 + pos_ratio) if pos_ratio else 0.0
    print(f"\n  参考线：全判相关 Acc={pos_ratio:.4f}  F1={all_pos_f1:.4f}"
          f"（正例占比 {pos_ratio:.2%}）")

    # ── 保存结果 ────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json = (Path(args.save_json).resolve() if args.save_json
                 else out_dir / f"biencoder_{args.split}_eval.json")

    payload = {
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "data_file": str(data_path),
        "n": int(metrics.n),
        "threshold": threshold,
        "best_epoch": best_epoch,
        "config": {
            "bert_path": str(bert_path),
            "pool": pool,
            "num_hidden_layers": num_hidden_layers,
            "max_length": max_length,
            "n_params": n_params,
        },
        "metrics": {
            "accuracy": metrics.accuracy,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
            "f1_weighted": metrics.f1_weighted,
            "auc": result["auc"],
            "confusion_matrix": {
                "tp": metrics.tp, "fp": metrics.fp,
                "fn": metrics.fn, "tn": metrics.tn,
            },
        },
        "score_range": [float(sims.min()), float(sims.max())],
        "runtime_s": round(elapsed, 2),
    }
    save_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存 : {save_json}")

    if args.save_predictions:
        pred_path = Path(args.save_predictions).resolve()
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        preds = (sims >= threshold).astype(int)
        with pred_path.open("w", encoding="utf-8") as f:
            for (s1, s2, label), score, pred in zip(pairs, sims, preds):
                f.write(json.dumps({
                    "sentence1": s1,
                    "sentence2": s2,
                    "label": int(label),
                    "score": round(float(score), 6),
                    "pred": int(pred),
                }, ensure_ascii=False) + "\n")
        print(f"预测已保存 : {pred_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
