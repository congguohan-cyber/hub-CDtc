"""只针对已标注正例的排序指标，不将未标注候选转换成负例标签。"""

import math


def known_positive_metrics(rankings, relevant_doc_ids, ks=(1, 5, 10, 50, 100)):
    if not rankings or len(rankings) != len(relevant_doc_ids):
        raise ValueError("排序结果与非空查询标注必须一一对应")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("指标截断 K 必须大于 0")
    totals = {str(k): {"recall": 0.0, "hit_rate": 0.0, "mrr": 0.0, "ndcg": 0.0} for k in ks}
    for ranking, positives in zip(rankings, relevant_doc_ids):
        relevant = set(positives)
        if not relevant or len(set(ranking)) != len(ranking):
            raise ValueError("每条查询需有已知正例，排序中不能有重复 ID")
        for k in ks:
            hit_ranks = [rank for rank, doc_id in enumerate(ranking[:k], 1) if doc_id in relevant]
            totals[str(k)]["recall"] += len(hit_ranks) / len(relevant)
            totals[str(k)]["hit_rate"] += bool(hit_ranks)
            totals[str(k)]["mrr"] += 1 / hit_ranks[0] if hit_ranks else 0
            dcg = sum(1 / math.log2(rank + 1) for rank in hit_ranks)
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
            totals[str(k)]["ndcg"] += dcg / ideal
    return {k: {name: value / len(rankings) for name, value in values.items()} for k, values in totals.items()}
