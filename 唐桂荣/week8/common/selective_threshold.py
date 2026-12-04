"""Top-1 分数阈值的接受/拒答统计；未知标注不当作负例。"""

import math


def wilson_interval(successes, total):
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def acceptance_metrics(rows, threshold):
    if not rows or not 0 <= threshold <= 1:
        raise ValueError("需要非空样本和 [0,1] 内的阈值")
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "accepted_pending": 0, "rejected_pending": 0}
    for row in rows:
        label, score = row["label"], row["cross_score"]
        if (label is not None and (type(label) is not int or label not in (0, 1))) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("标注必须为 0/1/null，分数必须为 [0,1] 内有限值")
        accept = score >= threshold
        if label is None:
            counts["accepted_pending" if accept else "rejected_pending"] += 1
        else:
            counts[("tp" if label else "fp") if accept else ("fn" if label else "tn")] += 1
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    judged_accepted = tp + fp
    accepted = judged_accepted + counts["accepted_pending"]
    judged = tp + fp + fn + tn
    precision = tp / judged_accepted if judged_accepted else None
    return {
        "threshold": threshold, "n": len(rows), "n_judged": judged, **counts,
        "accepted": accepted, "judged_accepted": judged_accepted,
        "coverage": accepted / len(rows),
        "judged_precision": precision,
        "judged_precision_wilson95": wilson_interval(tp, judged_accepted),
        "precision_pending_bounds": [tp / accepted, (tp + counts["accepted_pending"]) / accepted] if accepted else None,
        "correct_return_rate_bounds": [tp / len(rows), (tp + counts["accepted_pending"]) / len(rows)],
        "judged_positive_retention": tp / (tp + fn) if tp + fn else None,
        "judged_acceptance_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def select_threshold(calibration_rows, target_precision=0.8, min_judged_accepted=20):
    """仅校准集选点；以待确认样本的保守下界筛选，再最大化返回覆盖。"""
    if not 0 < target_precision <= 1 or min_judged_accepted < 1:
        raise ValueError("目标相关率必须在 (0,1] 内，最少接受数必须为正整数")
    sweep = [acceptance_metrics(calibration_rows, i / 100) for i in range(101)]
    eligible = [row for row in sweep if row["judged_accepted"] >= min_judged_accepted
                and row["precision_pending_bounds"][0] >= target_precision]
    # 同覆盖时优先下界更高、阈值更低的点；规则不查看留出组。
    chosen = max(eligible, key=lambda row: (row["coverage"], row["precision_pending_bounds"][0], -row["threshold"])) if eligible else None
    return chosen, sweep
