import pathlib
import argparse
import json
from collections import Counter
from math import ceil
from statistics import mean, median

ROOT_DIR = pathlib.Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
DATASETS = ["afqmc", "bq_corpus", "lcqmc"]

def percentile(values, percentile_value):
    """使用 nearest-rank 方法计算分位数。"""
    if not values:
        return 0
    ordered = sorted(values)
    index = max(0, ceil(len(ordered) * percentile_value) - 1)
    return ordered[index]


def summarize_lengths(values):
    if not values:
        return None
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "p98": percentile(values, 0.98),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def analyze_dataset(file_path):
    """逐行读取 jsonl，统计标签分布和两句字符长度。"""
    label_counts = Counter()
    sentence1_lengths = []
    sentence2_lengths = []
    combined_lengths = []

    with open(file_path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_number} 不是有效的 JSON") from exc

            sentence1 = record["sentence1"]
            sentence2 = record["sentence2"]
            label_counts[record["label"]] += 1

            length1 = len(sentence1)
            length2 = len(sentence2)
            sentence1_lengths.append(length1)
            sentence2_lengths.append(length2)
            combined_lengths.append(length1 + length2)

    return {
        "label_counts": label_counts,
        "sentence1": summarize_lengths(sentence1_lengths),
        "sentence2": summarize_lengths(sentence2_lengths),
        "combined": summarize_lengths(combined_lengths),
        "sample_count": sum(label_counts.values()),
    }


def print_length_summary(name, summary):
    if summary is None:
        print(f"  {name}: 无数据")
        return
    print(
        f"  {name}: count={summary['count']}, mean={summary['mean']:.2f}, "
        f"median={summary['median']}, p98={summary['p98']}, "
        f"p99={summary['p99']}, max={summary['max']}"
    )

if __name__ == "__main__":
    argparser = argparse.ArgumentParser(description="分析数据集的标签分布和字符长度分布")
    argparser.add_argument("--single_sentence_length", type=int, default=32, help="模型单句长度阈值")
    argparser.add_argument("--combined_sentences_length", type=int, default=64, help="模型两句长度之和阈值")
    args = argparser.parse_args()

    for dataset in DATASETS:
        file_path = DATA_DIR / dataset / "train.jsonl"
        if not file_path.is_file():
            print(f"[{dataset}] 找不到训练文件: {file_path}")
            continue

        result = analyze_dataset(file_path)
        label_counts = result["label_counts"]
        total = result["sample_count"]

        print(f"\n[{dataset}] 样本数: {total}")
        for label in sorted(label_counts, key=str):
            label_name = {0: "负样本", 1: "正样本"}.get(label, "其他标签")
            count = label_counts[label]
            ratio = count / total * 100 if total else 0
            print(f"  {label_name} (label={label}): {count} ({ratio:.2f}%)")

        print("字符长度分布:")
        print_length_summary("sentence1", result["sentence1"])
        print_length_summary("sentence2", result["sentence2"])
        print_length_summary("两句长度之和", result["combined"])