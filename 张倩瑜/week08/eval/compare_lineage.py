# -*- coding: utf-8 -*-
"""
Credit Risk Lineage Match · 方法横向对比（validation 定阈值 / test 报告）

主指标：F1(正例)。正例仅 30%，Acc 会被多数类托高。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from common.data import CrossEncoderDataset, PairDataset, load_jsonl
from common.metrics import binary_metrics
from common.model import build_biencoder, build_crossencoder
from common.model_paths import BERT_MODEL_DIR, resolve_model_path
from common.threshold import search_threshold

ROOT = PROJECT_ROOT
DATA = ROOT / "data" / "lineage_match"
CKPT = ROOT / "outputs" / "checkpoints"
OUT = ROOT / "outputs" / "logs"
FIG = ROOT / "outputs" / "figures"


def _scores_edit(rows):
    from baseline.edit_distance import char_jaccard, levenshtein_ratio

    lev = [levenshtein_ratio(r["sentence1"], r["sentence2"]) for r in rows]
    jac = [char_jaccard(r["sentence1"], r["sentence2"]) for r in rows]
    return {"edit_distance": lev, "char_jaccard": jac}


def _scores_bm25(train_rows, eval_rows):
    from baseline.bm25 import BM25, tokenize

    corpus, seen = [], set()
    for r in train_rows:
        for s in (r["sentence1"], r["sentence2"]):
            if s not in seen:
                seen.add(s)
                corpus.append(tokenize(s))
    bm25 = BM25(corpus)
    return {
        "bm25": [
            float(bm25.score(tokenize(r["sentence1"]), tokenize(r["sentence2"])))
            for r in eval_rows
        ]
    }


def _scores_tfidf(train_rows, eval_rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    def pair_text(r):
        return r["sentence1"] + " " + r["sentence2"]

    vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[A-Za-z0-9_]+",
        ngram_range=(1, 3),
        min_df=2,
        max_features=300000,
        sublinear_tf=True,
        lowercase=True,
    )
    Xtr = vec.fit_transform([pair_text(r) for r in train_rows])
    ytr = [r["label"] for r in train_rows]
    clf = LinearSVC(C=1.0, max_iter=5000, dual="auto")
    clf.fit(Xtr, ytr)
    Xev = vec.transform([pair_text(r) for r in eval_rows])
    return {"tfidf_svm": clf.decision_function(Xev).tolist()}


@torch.no_grad()
def _scores_bi(ckpt_path, rows, tokenizer, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    model = build_biencoder(
        resolve_model_path(BERT_MODEL_DIR),
        pool=args.get("pool", "mean"),
        num_hidden_layers=args.get("num_hidden_layers", 4),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ds = PairDataset(DATA / "validation.jsonl", tokenizer, max_length=args.get("max_length", 128), rows=rows)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    sims = []
    for batch in loader:
        a = {k: batch[f"{k}_a"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        b = {k: batch[f"{k}_b"].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        ea, eb = model(a, b)
        sims.extend(torch.nn.functional.cosine_similarity(ea, eb).cpu().tolist())
    thr = float(ckpt.get("threshold", 0.5))
    return sims, thr


@torch.no_grad()
def _scores_cross(ckpt_path, rows, tokenizer, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    model = build_crossencoder(
        resolve_model_path(BERT_MODEL_DIR),
        num_hidden_layers=args.get("num_hidden_layers", 4),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ds = CrossEncoderDataset(DATA / "validation.jsonl", tokenizer, max_length=args.get("max_length", 256), rows=rows)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    probs = []
    for batch in loader:
        inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids")}
        logits = model(**inputs)
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return probs, 0.5


def _subset_metrics(labels, scores, thr, indices):
    y = [labels[i] for i in indices]
    s = [scores[i] for i in indices]
    pred = [1 if x >= thr else 0 for x in s]
    return binary_metrics(y, pred)


def main():
    train = load_jsonl(DATA / "train.jsonl")
    val = load_jsonl(DATA / "validation.jsonl")
    test = load_jsonl(DATA / "test.jsonl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(str(resolve_model_path(BERT_MODEL_DIR)))

    # collect score arrays on val + test
    methods = {}

    # baselines: fit threshold on val
    edit_v, edit_t = _scores_edit(val), _scores_edit(test)
    yv = [r["label"] for r in val]
    for name in ("edit_distance", "char_jaccard"):
        thr = search_threshold(edit_v[name], yv, return_f1=False)
        methods[name] = {"thr": thr, "val": edit_v[name], "test": edit_t[name]}

    bm_v = _scores_bm25(train, val)["bm25"]
    bm_t = _scores_bm25(train, test)["bm25"]
    thr = search_threshold(bm_v, yv, return_f1=False)
    methods["bm25"] = {"thr": thr, "val": bm_v, "test": bm_t}

    tf_v = _scores_tfidf(train, val)["tfidf_svm"]
    tf_t = _scores_tfidf(train, test)["tfidf_svm"]
    thr = search_threshold(tf_v, yv, return_f1=False)
    methods["tfidf_svm"] = {"thr": thr, "val": tf_v, "test": tf_t}

    # neural
    bi_cos_v, thr_c = _scores_bi(CKPT / "biencoder_cosine_best.pt", val, tokenizer, device)
    bi_cos_t, _ = _scores_bi(CKPT / "biencoder_cosine_best.pt", test, tokenizer, device)
    methods["biencoder_cosine"] = {"thr": thr_c, "val": bi_cos_v, "test": bi_cos_t}

    bi_tr_v, thr_t = _scores_bi(CKPT / "biencoder_triplet_best.pt", val, tokenizer, device)
    bi_tr_t, _ = _scores_bi(CKPT / "biencoder_triplet_best.pt", test, tokenizer, device)
    methods["biencoder_triplet"] = {"thr": thr_t, "val": bi_tr_v, "test": bi_tr_t}

    cr_v, thr_x = _scores_cross(CKPT / "crossencoder_best.pt", val, tokenizer, device)
    cr_t, _ = _scores_cross(CKPT / "crossencoder_best.pt", test, tokenizer, device)
    methods["crossencoder"] = {"thr": thr_x, "val": cr_v, "test": cr_t}

    report = {"pos_rate": 0.3, "n_train": len(train), "n_val": len(val), "n_test": len(test), "methods": {}}
    order = [
        "edit_distance", "char_jaccard", "bm25", "tfidf_svm",
        "biencoder_cosine", "biencoder_triplet", "crossencoder",
    ]

    print(f"{'method':22} {'split':5} {'thr':>6} {'Acc':>7} {'F1w':>7} {'F1pos':>7} | dedup_F1p dep_F1p")
    print("-" * 88)
    for name in order:
        m = methods[name]
        thr = m["thr"]
        for split, rows, scores in [("val", val, m["val"]), ("test", test, m["test"])]:
            labels = [r["label"] for r in rows]
            pred = [1 if s >= thr else 0 for s in scores]
            overall = binary_metrics(labels, pred)
            dedup_idx = [i for i, r in enumerate(rows) if r["task"] == "dedup"]
            dep_idx = [i for i, r in enumerate(rows) if r["task"] == "dependency"]
            dedup_m = _subset_metrics(labels, scores, thr, dedup_idx)
            dep_m = _subset_metrics(labels, scores, thr, dep_idx)
            print(
                f"{name:22} {split:5} {thr:6.3f} {overall['accuracy']:7.4f} "
                f"{overall['f1']:7.4f} {overall['f1_pos']:7.4f} | "
                f"{dedup_m['f1_pos']:8.4f} {dep_m['f1_pos']:7.4f}"
            )
            report["methods"].setdefault(name, {})[split] = {
                "threshold": thr,
                "overall": overall,
                "dedup": dedup_m,
                "dependency": dep_m,
            }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "lineage_method_comparison.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # bar chart on test F1(pos)
    try:
        import matplotlib.pyplot as plt

        names = order
        vals = [report["methods"][n]["test"]["overall"]["f1_pos"] for n in names]
        FIG.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        bars = ax.bar(range(len(names)), vals, color="#2F6F8F")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("F1 (positive)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Credit Risk Lineage Match · Test F1(pos) · pos_rate=30%")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "lineage_method_comparison_bar.png", dpi=140)
        plt.close(fig)
        print(f"\nfigure -> {FIG / 'lineage_method_comparison_bar.png'}")
    except Exception as e:
        print("plot skipped:", e)

    print(f"\njson -> {path}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.1f}s")
