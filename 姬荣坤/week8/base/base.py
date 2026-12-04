#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
base.py —— 文本匹配的三个「词面基线」：编辑距离 / TF-IDF / BM25
====================================================================

任务：给两句话，判断是不是同一个意思（相关 label=1，不相关 label=0）。
本脚本不训练 BERT，先用最传统的方法把「地板」量出来，给后面的
BiEncoder / CrossEncoder 当参照系。

三个方法（都输出「相似度分数」，再用验证集选出的阈值切成 0/1）：

  1. 编辑距离  ：归一化 Levenshtein 相似度   sim = 1 - dist / max(len1, len2)
                 0 训练、纯字面；对同义改写完全无能，是最低的地板。
  2. TF-IDF    ：字符 1~3 gram 的 TF-IDF 向量余弦相似度
                 用训练语料学 idf，本质上还是「字面重合度」，但稀有字权重更高。
  3. BM25      ：Okapi BM25（单字 + 相邻双字 token，k1=1.5, b=0.75）
                 相比 TF-IDF 多了「词频饱和」和「文档长度归一化」，
                 是搜索引擎几十年的事实标准，也是 RAG 里向量召回最强的对照组。

为什么中文不分词、用「单字 + 双字」：
  词典分词在「花呗 / 借呗」「微粒贷」这类领域词上常切错，而 BM25 对切错很敏感
  （词对不上 → df 变小 → IDF 失真）。单字 + bigram 不依赖词典、离线确定，
  对十几字的短句已经够用；TF-IDF 同理用 char n-gram。

训练 / 验证 / 测试口径（重要）：
  - 「训练」= 在 **训练集 + 验证集** 的句子上拟合统计量：
      * TF-IDF 的词表与 idf
      * BM25 的 df / IDF / 平均句长
    编辑距离没有可拟合的参数。
  - 阈值在 **验证集** 上按正例 F1 精确搜索（遍历所有可能的切点，不只 101 个点），
    选中后原样用于测试集。
  - **测试集只做最终评测**，不参与任何拟合或调参；下面表里的「测试集」一行
    才是最终结果。验证集既参与统计量拟合又用于选阈值，所以验证分数偏乐观。

用法（在 base/ 目录或任意目录下均可）：
  python base.py
  python base.py --data-dir ../data
  python base.py --limit 1000              # 快速冒烟
  python base.py --corpus train            # 只用训练集拟合统计量
  python base.py --save-json base_eval.json

输出指标：准确率（Accuracy）与 F1（正例 / 相关类），并附精确率、召回率、
混淆矩阵和加权 F1 供参考。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# ── 默认路径：base.py 在 homework/base/ 下，数据在同级 homework/data/ 下 ──
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DEFAULT_FILES = {
    "train": "train_sample_10k.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}


# ============================================================================
# 1. 数据读取与文本规范化
# ============================================================================

def load_pairs(path: Path, limit: int = 0) -> list[tuple[str, str, int]]:
    """读取 jsonl（字段：sentence1 / sentence2 / label），返回 (s1, s2, label) 列表。"""
    pairs: list[tuple[str, str, int]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                pairs.append((str(row["sentence1"]), str(row["sentence2"]), int(row["label"])))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} 第 {line_no} 行格式不合法：{exc}") from exc
    if limit > 0:
        pairs = pairs[:limit]
    if not pairs:
        raise ValueError(f"{path} 没有读到任何样本")
    return pairs


def normalize_text(text: str) -> str:
    """NFKC 规范化（全角转半角）+ 转小写 + 合并空白，保证字面比较稳定。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(text.split())


def char_ngram_tokens(text: str) -> list[str]:
    """
    中文 token：单字 + 相邻双字（char bigram）。

    例：'还款卡' -> ['还','款','卡','还款','款卡']
    不用 jieba 的原因见文件头注释：领域词切错会让 BM25 的 IDF 失真。
    """
    compact = normalize_text(text).replace(" ", "")
    tokens = list(compact)
    tokens.extend(compact[i:i + 2] for i in range(len(compact) - 1))
    return tokens


# ============================================================================
# 2. 方法一：编辑距离（归一化 Levenshtein）
# ============================================================================

def levenshtein_distance(a: str, b: str) -> int:
    """经典动态规划编辑距离（插入 / 删除 / 替换代价均为 1），滚动数组省内存。"""
    if a == b:
        return 0
    if len(a) < len(b):          # 让 b 始终是较短的那个，行数更少
        a, b = b, a
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        current = [i]
        for j, ch_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,                          # 删除 a[i-1]
                current[j - 1] + 1,                       # 插入 b[j-1]
                previous[j - 1] + (ch_a != ch_b),         # 替换 / 相同
            ))
        previous = current
    return previous[-1]


def edit_similarity(sentence1: str, sentence2: str) -> float:
    """
    归一化编辑距离相似度：1 - dist / max(len1, len2)，取值 [0, 1]。

    除以 max 长度而不是平均长度：两句长度差很大时，短句被完全包含也应拿到
    较高的分数（用平均长度会把「完整包含」压到 0.6 左右，不合理）。
    """
    a, b = normalize_text(sentence1), normalize_text(sentence2)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest


class EditDistanceMatcher:
    """编辑距离基线：没有需要拟合的参数，fit() 只是接口占位。"""

    name = "编辑距离"

    def fit(self, corpus: list[str]) -> "EditDistanceMatcher":
        return self

    def scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.asarray([edit_similarity(a, b) for a, b in pairs], dtype=np.float64)

    def extra_info(self) -> dict:
        return {"相似度": "1 - 编辑距离 / max(句长)"}


# ============================================================================
# 3. 方法二：字符 n-gram TF-IDF + 余弦相似度
# ============================================================================

class TfidfMatcher:
    """
    TF-IDF 基线：把每句话表示成字符 n-gram 的 TF-IDF 稀疏向量，取余弦相似度。

    - analyzer='char'：中文没有空格，直接按字符切 n-gram；1~3 gram 兼顾单字与短语。
    - sublinear_tf=True：tf 用 1+log(tf)，避免长句里某个字反复出现刷分。
    - norm='l2'：行向量已归一化，两向量点积即余弦相似度。
    """

    def __init__(self, ngram_range: tuple[int, int] = (1, 3), min_df: int = 1):
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

    @property
    def name(self) -> str:
        return f"TF-IDF(char {self.ngram_range[0]}-{self.ngram_range[1]})"

    def fit(self, corpus: list[str]) -> "TfidfMatcher":
        self.vectorizer.fit(corpus)
        return self

    def scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        left = self.vectorizer.transform([normalize_text(a) for a, _ in pairs])
        right = self.vectorizer.transform([normalize_text(b) for _, b in pairs])
        sims = left.multiply(right).sum(axis=1)
        return np.asarray(sims).ravel().astype(np.float64)

    def extra_info(self) -> dict:
        return {"特征数": len(self.vectorizer.vocabulary_)}


# ============================================================================
# 4. 方法三：Okapi BM25
# ============================================================================

class BM25Matcher:
    """
    手写 Okapi BM25：
        score(q, d) = Σ_{t∈q} IDF(t) · f(t,d)·(k1+1) / ( f(t,d) + k1·(1-b+b·|d|/avgdl) )
        IDF(t)      = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )

    k1 控制词频饱和（一个词出现 5 次不该是 1 次的 5 倍分），
    b  控制长度归一化（b=0 不归一化，b=1 完全按长度归一化）。

    为什么自己写而不是 rank_bm25.BM25Okapi：
      BM25Okapi.get_scores(q) 只能对整个语料库打分，没法直接给「某一对句子」打分，
      而我们要的是 pair 级分数；手写公式反而更短、更清楚。

    分数归一化：
      原始 BM25 分数无上界、随 query 长度漂移，直接跨句比较不稳定。
      这里用「对称自归一化」：
        sim(a,b) = 0.5 · [ s(b→a)/s(a→a) + s(a→b)/s(b→b) ]
      分母 s(d→d) 是同一句话自己检索自己的分数，相当于把量纲消掉，
      结果大致落在 [0, 1.5]，阈值也好解释。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    @property
    def name(self) -> str:
        return f"BM25(k1={self.k1:g}, b={self.b:g})"

    def fit(self, corpus: list[str]) -> "BM25Matcher":
        n_docs = len(corpus)
        df: Counter[str] = Counter()
        total_len = 0
        for sentence in corpus:
            tokens = char_ngram_tokens(sentence)
            total_len += len(tokens)
            df.update(set(tokens))          # 文档频率：同一句内重复只算 1 次

        self.n_docs = n_docs
        self.avgdl = total_len / n_docs if n_docs else 0.0
        # 加 1 平滑的 IDF，永远为正；高频词的权重会被自然压低。
        self.idf = {term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
                    for term, freq in df.items()}
        # 训练语料没见过的词：给「最稀有词」的 IDF 上界，而不是 0，
        # 否则测试集里的新词信息会被直接丢掉。
        self.unseen_idf = math.log(1 + (n_docs + 0.5) / 0.5)
        return self

    def score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        """单侧 BM25：query 对 doc 打分（query 内部去重，doc 内按 tf 计）。"""
        if not query_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        length_norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        total = 0.0
        for term in set(query_tokens):
            freq = tf.get(term)
            if freq:
                idf = self.idf.get(term, self.unseen_idf)
                total += idf * freq * (self.k1 + 1) / (freq + length_norm)
        return total

    def similarity(self, sentence1: str, sentence2: str) -> float:
        """对称归一化的 pair 相似度，取值大致在 [0, 1.5]。"""
        tokens1 = char_ngram_tokens(sentence1)
        tokens2 = char_ngram_tokens(sentence2)
        self1 = self.score(tokens1, tokens1)
        self2 = self.score(tokens2, tokens2)
        if self1 <= 0.0 or self2 <= 0.0:
            return 0.0
        return 0.5 * (self.score(tokens2, tokens1) / self1
                      + self.score(tokens1, tokens2) / self2)

    def scores(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.asarray([self.similarity(a, b) for a, b in pairs], dtype=np.float64)

    def extra_info(self) -> dict:
        return {"语料句数": self.n_docs, "平均token数": round(self.avgdl, 2)}


# ============================================================================
# 5. 指标与阈值搜索
# ============================================================================

@dataclass
class BinaryMetrics:
    """二分类指标；F1 / P / R 均按正例（label=1，相关）计算。"""
    n: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    f1_weighted: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return asdict(self)


def binary_metrics(labels: np.ndarray, preds: np.ndarray) -> BinaryMetrics:
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    tp = int(np.sum((preds == 1) & (labels == 1)))
    fp = int(np.sum((preds == 1) & (labels == 0)))
    tn = int(np.sum((preds == 0) & (labels == 0)))
    fn = int(np.sum((preds == 0) & (labels == 1)))
    total = tp + fp + tn + fn

    def _prf(tp_: int, fp_: int, fn_: int) -> tuple[float, float, float]:
        precision = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        recall = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1

    precision, recall, f1 = _prf(tp, fp, fn)
    # 负例（label=0）的 F1，用来算 weighted F1，仅作参考
    _, _, neg_f1 = _prf(tn, fn, fp)
    n_pos, n_neg = tp + fn, tn + fp
    f1_weighted = (f1 * n_pos + neg_f1 * n_neg) / total if total else 0.0

    return BinaryMetrics(
        n=total,
        accuracy=(tp + tn) / total if total else 0.0,
        precision=precision,
        recall=recall,
        f1=f1,
        f1_weighted=f1_weighted,
        tp=tp, fp=fp, tn=tn, fn=fn,
    )


def find_best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """
    在验证集上精确搜索使**正例 F1** 最大的阈值（不是 101 点网格）。

    做法：按分数降序排列后，任意切点等价于「取前 k 个判正例」，
    用前缀和一次算出所有 k 的 TP/FP/FN，再取 F1 最大者，复杂度 O(n log n)。
    并列时依次比较：F1 → 准确率 → 阈值更大（更保守）。

    返回 (threshold, 该阈值下的验证 F1, 该阈值下的验证准确率)。
    预测规则：score >= threshold 判为正例。
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    n = len(sorted_scores)
    if n == 0:
        raise ValueError("没有分数，无法搜索阈值")
    n_pos = int(sorted_labels.sum())

    tp = np.cumsum(sorted_labels)                 # 前 k+1 个里有多少正例
    fp = np.arange(1, n + 1) - tp
    fn = n_pos - tp
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    accuracy = (tp + (n - np.arange(1, n + 1) - fn)) / n

    # 只在「同分块的最后一项」处切：否则会把同分样本切开，阈值没有意义
    if n > 1:
        candidates = np.flatnonzero(sorted_scores[:-1] > sorted_scores[1:])
        candidates = np.append(candidates, n - 1)
    else:
        candidates = np.array([0])

    # lexsort 的最后一个 key 是主键：先比 F1，再比 Acc，最后比阈值（大者优先）
    best = candidates[np.lexsort((sorted_scores[candidates],
                                  accuracy[candidates],
                                  f1[candidates]))[-1]]
    return float(sorted_scores[best]), float(f1[best]), float(accuracy[best])


# ============================================================================
# 6. 评测流程
# ============================================================================

@dataclass
class MethodResult:
    method: str
    threshold: float
    val_f1_at_threshold: float
    val: BinaryMetrics
    test: BinaryMetrics | None
    score_min: float
    score_max: float
    runtime_s: float
    extra: dict


def evaluate_matcher(
    matcher,
    corpus: list[str],
    val_pairs: list[tuple[str, str]],
    val_labels: np.ndarray,
    test_pairs: list[tuple[str, str]],
    test_labels: np.ndarray | None,
) -> MethodResult:
    t0 = time.time()

    matcher.fit(corpus)
    val_scores = matcher.scores(val_pairs)
    threshold, val_f1, _ = find_best_threshold(val_scores, val_labels)
    val_metrics = binary_metrics(val_labels, (val_scores >= threshold).astype(np.int64))

    test_metrics = None
    if test_labels is not None:
        test_scores = matcher.scores(test_pairs)
        test_metrics = binary_metrics(test_labels, (test_scores >= threshold).astype(np.int64))

    return MethodResult(
        method=matcher.name,
        threshold=threshold,
        val_f1_at_threshold=val_f1,
        val=val_metrics,
        test=test_metrics,
        score_min=float(np.min(val_scores)),
        score_max=float(np.max(val_scores)),
        runtime_s=time.time() - t0,
        extra=matcher.extra_info(),
    )


# ============================================================================
# 7. 输出
# ============================================================================

def _display_width(text: str) -> int:
    """估算终端显示宽度（中文/全角字符占 2 列），用于对齐表格。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad(text: str, width: int, align: str = "left") -> str:
    gap = max(width - _display_width(text), 0)
    return (" " * gap + text) if align == "right" else (text + " " * gap)


def print_table(results: list[MethodResult]) -> None:
    headers = ["方法", "阈值", "验证Acc", "验证F1", "测试Acc", "测试F1"]
    aligns = ["left", "right", "right", "right", "right", "right"]
    rows = []
    for r in results:
        rows.append([
            r.method,
            f"{r.threshold:.4f}",
            f"{r.val.accuracy:.4f}",
            f"{r.val.f1:.4f}",
            f"{r.test.accuracy:.4f}" if r.test else "-",
            f"{r.test.f1:.4f}" if r.test else "-",
        ])
    widths = [max(_display_width(h), *(_display_width(row[i]) for row in rows))
              for i, h in enumerate(headers)]

    line = "  ".join(_pad(h, widths[i]) for i, h in enumerate(headers))
    print(line)
    print("-" * _display_width(line))
    for row in rows:
        print("  ".join(_pad(row[i], widths[i], aligns[i]) for i in range(len(headers))))


def print_detail(results: list[MethodResult]) -> None:
    for i, r in enumerate(results, 1):
        print(f"\n[{i}/{len(results)}] {r.method}   (耗时 {r.runtime_s:.1f}s)")
        for key, value in r.extra.items():
            print(f"   {key:<10}: {value}")
        print(f"   分数区间  : {r.score_min:.4f} ~ {r.score_max:.4f}（验证集）")
        print(f"   选定阈值  : {r.threshold:.4f}（按验证集正例 F1 精确搜索）")
        for split, m in (("验证集", r.val), ("测试集", r.test)):
            if m is None:
                continue
            print(f"   {split}    : Acc={m.accuracy:.4f}  P={m.precision:.4f}  "
                  f"R={m.recall:.4f}  F1={m.f1:.4f}  F1w={m.f1_weighted:.4f}")
            print(f"   混淆矩阵  : TP={m.tp}  FP={m.fp}  FN={m.fn}  TN={m.tn}")


def print_summary(results: list[MethodResult], val_labels: np.ndarray,
                  test_labels: np.ndarray | None, corpus_desc: str) -> None:
    n_val = len(val_labels)
    print("\n" + "=" * 78)
    print("最终结果（阈值在验证集上选定，测试集只做最终评测）")
    print("=" * 78)
    print(f"训练语料：{corpus_desc}")
    if test_labels is not None:
        print(f"验证集：{n_val:,} 条   |   测试集：{len(test_labels):,} 条")
        n_pos = int(np.sum(test_labels == 1))
        all_pos_acc = n_pos / len(test_labels)
        all_pos_f1 = 2 * all_pos_acc / (1 + all_pos_acc)
        print(f"参考线：测试集全判「相关」 Acc={all_pos_acc:.4f}  F1={all_pos_f1:.4f}"
              f"（测试集正例占比 {all_pos_acc:.2%}）")
    else:
        print(f"验证集：{n_val:,} 条")

    print()
    print_table(results)
    print("\n注：F1 为相关类（label=1）的 F1；Acc=准确率，F1w=加权 F1（仅参考）。")
    print("    阈值搜索目标是验证集正例 F1；验证集同时参与了 TF-IDF/BM25 的统计量拟合，")
    print("    因此验证分数偏乐观，**测试集一行才是最终结果**。")


# ============================================================================
# 8. 主流程
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="文本匹配三个词面基线：编辑距离 / TF-IDF / BM25",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), type=str,
                        help="数据目录")
    parser.add_argument("--train-file", default=DEFAULT_FILES["train"], type=str)
    parser.add_argument("--val-file", default=DEFAULT_FILES["validation"], type=str)
    parser.add_argument("--test-file", default=DEFAULT_FILES["test"], type=str)
    parser.add_argument("--corpus", default="train+val", choices=["train", "train+val"],
                        help="用哪些句子拟合 TF-IDF/BM25 的统计量")
    parser.add_argument("--ngram-max", default=3, type=int, choices=[2, 3],
                        help="TF-IDF 字符 n-gram 的最大阶数（1~ngram-max）")
    parser.add_argument("--k1", default=1.5, type=float, help="BM25 词频饱和参数")
    parser.add_argument("--b", default=0.75, type=float, help="BM25 长度归一化参数")
    parser.add_argument("--methods", default="edit,tfidf,bm25", type=str,
                        help="要运行的方法，逗号分隔：edit,tfidf,bm25")
    parser.add_argument("--limit", default=0, type=int,
                        help="每个 split 只用前 N 条（0=全量，用于快速冒烟）")
    parser.add_argument("--save-json", default="", type=str,
                        help="把结果另存为 json 的路径（默认不保存）")
    return parser.parse_args(argv)


def build_corpus(rows: list[tuple[str, str, int]]) -> list[str]:
    """从 (s1, s2, label) 里收集句子，去重并保持首次出现顺序。"""
    seen: set[str] = set()
    corpus: list[str] = []
    for sentence1, sentence2, _ in rows:
        for sentence in (normalize_text(sentence1), normalize_text(sentence2)):
            if sentence and sentence not in seen:
                seen.add(sentence)
                corpus.append(sentence)
    return corpus


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data_dir).resolve()

    print("=" * 78)
    print("文本匹配 · 词面基线（编辑距离 / TF-IDF / BM25）")
    print("=" * 78)

    train = load_pairs(data_dir / args.train_file, args.limit)
    val = load_pairs(data_dir / args.val_file, args.limit)
    test = load_pairs(data_dir / args.test_file, args.limit)
    print(f"数据目录：{data_dir}")
    print(f"训练集 {len(train):,} 条 | 验证集 {len(val):,} 条 | 测试集 {len(test):,} 条")

    val_pairs = [(a, b) for a, b, _ in val]
    test_pairs = [(a, b) for a, b, _ in test]
    val_labels = np.asarray([y for _, _, y in val], dtype=np.int64)
    test_labels = np.asarray([y for _, _, y in test], dtype=np.int64)

    # 标签合法性检查：AFQMC 官方 test 的 label 可能是 -1，此时指标没有意义
    if not np.all(np.isin(test_labels, (0, 1))):
        print("警告：测试集 label 不是 0/1（可能为 -1），将跳过测试集指标。")
        test_labels_eval = None
    else:
        test_labels_eval = test_labels

    corpus_rows = train + val if args.corpus == "train+val" else train
    corpus = build_corpus(corpus_rows)
    corpus_desc = (f"{'训练集 + 验证集' if args.corpus == 'train+val' else '训练集'}，"
                   f"去重后 {len(corpus):,} 句")

    requested = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
    unknown = requested - {"edit", "tfidf", "bm25"}
    if unknown:
        print(f"未知方法：{sorted(unknown)}，可选 edit,tfidf,bm25")
        return 2

    results: list[MethodResult] = []
    if "edit" in requested:
        results.append(evaluate_matcher(
            EditDistanceMatcher(), corpus, val_pairs, val_labels, test_pairs, test_labels_eval))
    if "tfidf" in requested:
        results.append(evaluate_matcher(
            TfidfMatcher(ngram_range=(1, args.ngram_max)), corpus,
            val_pairs, val_labels, test_pairs, test_labels_eval))
    if "bm25" in requested:
        results.append(evaluate_matcher(
            BM25Matcher(k1=args.k1, b=args.b), corpus,
            val_pairs, val_labels, test_pairs, test_labels_eval))

    print_summary(results, val_labels, test_labels_eval, corpus_desc)
    print_detail(results)

    if args.save_json:
        payload = {
            "data_dir": str(data_dir),
            "corpus": args.corpus,
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "ngram_max": args.ngram_max,
            "results": [asdict(r) for r in results],
        }
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已保存：{out_path.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
