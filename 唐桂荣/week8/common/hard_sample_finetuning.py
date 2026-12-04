"""已有难负例的采样准备；保留原标签和固定类别数量。"""

import json
import random
from collections import Counter
from pathlib import Path

from common.vector_index import file_sha256


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def pair_key(row):
    return tuple(sorted((row["sentence1"], row["sentence2"])))


def load_training_pool(data_dir, mining_dir, initial_checkpoint):
    data_dir, mining_dir = Path(data_dir), Path(mining_dir)
    summary = json.loads((mining_dir / "summary.json").read_text(encoding="utf-8"))
    verification = json.loads((mining_dir / "verification.json").read_text(encoding="utf-8"))
    if (summary["source_split"] != "train"
            or file_sha256(data_dir / "train.jsonl") != summary["source_sha256"]
            or file_sha256(initial_checkpoint) != summary["encoder"]["checkpoint_sha256"]):
        raise ValueError("训练数据或初始 checkpoint 与难样本挖掘版本不一致")
    for name in ("summary.json", "hard_negatives.jsonl", "label_issues.jsonl"):
        if file_sha256(mining_dir / name) != verification["artifact_sha256_at_mining"][name]:
            raise ValueError(f"挖掘产物 {name} 校验不一致")
    unique = {}
    original = read_jsonl(data_dir / "train.jsonl")
    for line, row in enumerate(original, 1):
        if type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError("训练标签必须为原始整数 0/1")
        key = pair_key(row)
        if key in unique and unique[key]["label"] != row["label"]:
            raise ValueError("训练集存在原标签冲突，应先明确如何隔离")
        unique.setdefault(key, {"sentence1": row["sentence1"], "sentence2": row["sentence2"],
                                "label": row["label"], "source_line": line})
    issues = {pair_key(r) for r in read_jsonl(mining_dir / "label_issues.jsonl")}
    if not issues <= set(unique):
        raise ValueError("隔离记录不属于训练集")
    clean = [row for key, row in unique.items() if key not in issues]
    pool = {pair_key(r): r for r in clean}
    hard_rows = read_jsonl(mining_dir / "hard_negatives.jsonl")
    hard_keys = {pair_key(row) for row in hard_rows}
    if len(hard_rows) != len(hard_keys) or not hard_keys <= set(pool):
        raise ValueError("难负例重复，或不属于清洗后的训练集")
    if any(r["label"] != 0 or pool[pair_key(r)]["label"] != 0 for r in hard_rows):
        raise ValueError("难负例必须保留原始负标签")
    info = {"original_rows": len(original), "unique_pairs": len(unique), "clean_pool_size": len(clean),
            "duplicate_rows_removed": len(original) - len(unique), "quarantined_pairs": len(issues),
            "hard_negative_pool": len(hard_keys), "label_review_skipped_by_user": True,
            "labels": "original AFQMC labels; no assisted relabeling used"}
    return clean, hard_keys, info, summary


def sample_training_rows(pool, hard_keys, hard_fraction=0.1, seed=42):
    if not 0 <= hard_fraction <= 1:
        raise ValueError("难负例比例必须在 [0,1] 内")
    rng = random.Random(seed)
    positives = [r for r in pool if r["label"] == 1]
    negatives = [r for r in pool if r["label"] == 0]
    hard = [r for r in negatives if pair_key(r) in hard_keys]
    regular = [r for r in negatives if pair_key(r) not in hard_keys]
    if not positives or not negatives or (hard_fraction and not hard):
        raise ValueError("采样需要正负两类，启用难负例时需要非空难负例池")
    n_hard = round(len(negatives) * hard_fraction)
    n_regular = len(negatives) - n_hard
    if hard_fraction == 0:
        picked_negatives = list(negatives)  # 对照模式：全体负例各一次
    else:
        if n_regular and not regular:
            raise ValueError("混合采样缺少普通负例")
        # 难例有放回采样提高频率；普通负例足够时不放回，保持更多覆盖。
        picked_negatives = rng.choices(hard, k=n_hard)
        picked_negatives += (rng.sample(regular, n_regular) if n_regular <= len(regular)
                             else rng.choices(regular, k=n_regular))
    rows = [dict(r) for r in positives + picked_negatives]
    rng.shuffle(rows)
    frequencies = Counter(pair_key(r) for r in rows)
    hard_draws = sum(pair_key(r) in hard_keys for r in picked_negatives)
    info = {"seed": seed, "requested_hard_negative_fraction": hard_fraction,
            "n_samples": len(rows), "class_counts": {"0": len(negatives), "1": len(positives)},
            "hard_negative_draws": hard_draws, "actual_hard_negative_fraction": hard_draws / len(negatives),
            "unique_pairs_sampled": len(frequencies), "max_pair_multiplicity": max(frequencies.values()),
            "positives_unchanged": True, "hard_positives_oversampled": False}
    return rows, info
