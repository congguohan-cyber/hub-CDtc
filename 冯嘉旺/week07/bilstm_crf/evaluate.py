# -*- coding: utf-8 -*-
"""Evaluate an existing BiLSTM-CRF checkpoint without retraining."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crf import CRFClassifier  # noqa: E402
from eval_utils import CKPT_DIR, Timer, evaluate_predictions  # noqa: E402
from event_data import (  # noqa: E402
    CharDataset,
    collate_char,
    load_enums,
    load_extract_split,
    make_pred_row,
    spans_to_event,
    decode_bio_spans,
    build_bio_constraint_mask,
    build_start_constraint_mask,
)
from train import BiLSTMEncoder, predict_char_tags  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an existing BiLSTM-CRF checkpoint")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--data_dir", default="data/cmnee/processed")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--run_name", default="")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", default="")
    parser.add_argument("--hard_constraint", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_path = Path(args.ckpt) if args.ckpt else CKPT_DIR / "cmp_bilstm_crf_512_e5.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    vocab = ckpt["vocab"]
    labels = ckpt["labels"]
    label_scheme = {
        "labels": labels,
        "label2id": {label: index for index, label in enumerate(labels)},
        "id2label": {index: label for index, label in enumerate(labels)},
    }

    data_dir = Path(args.data_dir)
    rows = load_extract_split(args.split, data_dir)
    enums = load_enums(data_dir / "event_schema.json")
    dataset = CharDataset(rows, vocab, label_scheme,
                          max_length=int(train_args["max_len"]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_char)

    encoder = BiLSTMEncoder(
        len(vocab),
        emb_dim=int(train_args["emb_dim"]),
        hidden=int(train_args["hidden"]),
        num_layers=int(train_args["num_layers"]),
        dropout=float(train_args["dropout"]),
    )
    constraint = start_constraint = None
    if args.hard_constraint:
        constraint = build_bio_constraint_mask(label_scheme)
        start_constraint = build_start_constraint_mask(label_scheme)
    model = CRFClassifier(
        encoder=encoder,
        hidden_size=encoder.hidden_size,
        num_tags=len(labels),
        dropout=float(train_args["dropout"]),
        use_crf=(train_args["decoder"] == "crf"),
        constraint=constraint,
        start_constraint=start_constraint,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with Timer() as timer:
        tags = predict_char_tags(model, loader, label_scheme["id2label"], device)
    latency = timer.summary(len(rows))
    preds = []
    for row, tag_seq in zip(rows, tags):
        event = spans_to_event(decode_bio_spans(tag_seq), row["text"], enums=enums)
        preds.append(make_pred_row(row, [event] if event else []))

    name = args.run_name or f"{ckpt_path.stem}_{args.split}"
    meta = {
        "display_name": "BiLSTM-CRF（checkpoint 复评）",
        "train_s": 0,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "ms_per_sentence": latency["ms_per_sentence"],
        "peak_gpu_mb": latency["peak_gpu_mb"],
        "decoder": train_args["decoder"],
        "epochs": train_args["epochs"],
        "max_len": train_args["max_len"],
        "best_epoch": ckpt.get("epoch"),
        "inner_val_span_f1": round(float(ckpt.get("inner_val_span_f1", 0)), 4),
        "pretrained": False,
        "seed": train_args["seed"],
        "eval_split": args.split,
        "checkpoint": str(ckpt_path),
        "hard_constraint": bool(args.hard_constraint),
    }
    evaluate_predictions(
        name,
        preds,
        meta=meta,
        gold_path=data_dir / f"{args.split}_extract.jsonl",
    )


if __name__ == "__main__":
    main()
