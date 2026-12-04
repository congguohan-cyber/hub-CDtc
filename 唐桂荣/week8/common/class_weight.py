"""训练集类别加权。权重下标固定对应 label=0、label=1。"""

from collections import Counter

import torch


def build_class_weighting(rows, mode="none", device=None):
    """从实际参与训练的 rows 统计权重；不读取验证集或测试集。

    balanced: w_c = N / (2 * n_c)。none 返回 None，保留原始损失函数。
    如使用 balance_train，调用方应传入采样后的 dataset.rows。
    """
    if mode not in ("none", "balanced"):
        raise ValueError(f"不支持的类别加权模式: {mode}")
    counts = Counter(row["label"] for row in rows)
    info = {
        "mode": mode,
        "source": "train_loader.dataset.rows",
        "n_samples": len(rows),
        "class_counts": {"0": counts[0], "1": counts[1]},
        "weights": None,
        "reduction": "mean" if mode == "none" else "sum(weight * loss) / sum(weight)",
    }
    if mode == "none":
        return None, info
    if any(type(row["label"]) is not int or row["label"] not in (0, 1) for row in rows):
        raise ValueError("类别加权要求训练标签为整数 0/1，不能使用未公开的 -1 标签")
    if not counts[0] or not counts[1]:
        raise ValueError("balanced 类别加权要求训练集同时包含 0 和 1 两类样本")
    values = [len(rows) / (2 * counts[label]) for label in (0, 1)]
    info["weights"] = values
    return torch.tensor(values, dtype=torch.float32, device=device), info


def class_weighted_mean(losses, labels, class_weights):
    """对逐样本损失求加权均值，与 CrossEntropyLoss(weight=...) 归一化一致。"""
    weights = class_weights.to(device=losses.device, dtype=losses.dtype)[labels]
    return (losses * weights).sum() / weights.sum()
