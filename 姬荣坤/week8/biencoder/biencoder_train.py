#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
biencoder_train.py —— BiEncoder（Sentence-BERT 式双塔）文本匹配：训练 + 评测
==============================================================================

支持两种训练目标（--loss）：
  1. cosine（默认）：CosineEmbeddingLoss
       - 直接用 (s1, s2, label) 监督：正例拉向 +1，负例压到 margin 以下；
       - 输出文件名：biencoder_best.pt / biencoder_results.json ...
  2. triplet：TripletMarginLoss（(anchor, positive, negative) 三元组）
       - 从训练集的正例对里取 (anchor=s1, positive=s2)；
       - 负例用 **BM25** 在训练语料里检索：先取前 topk 个候选，再用初始 BiEncoder
         的余弦相似度过滤「假负例」（与 anchor 相似度 >= --neg-max-sim 的候选
         多半是未标注的重复/同义句，跳过），最后取过滤后 BM25 最高的 hard negative；
         也可以用 --neg-method random 做随机负例对照；
       - 可通过 --init-from 从已有 checkpoint **继续训练**（默认自动找
         outputs/biencoder/biencoder_best.pt，即 cosine 阶段的模型）。
       - 输出文件名：biencoder_triplet_best.pt / biencoder_triplet_results.json ...
         这样不会覆盖已有 cosine 产物，便于对比两种 loss。

模型结构（Siamese 双塔，两句共享同一个 BERT）：
    s1 ──► BERT ──► mean pooling ──► Dropout ──► L2 归一化 ──┐
                                                             ├──► cos(s1, s2)
    s2 ──► BERT ──► mean pooling ──► Dropout ──► L2 归一化 ──┘

为什么叫「双塔 / 表示型」：
  两句话分别编码成向量，相似度只是向量点积（L2 归一化后余弦=点积）；
  好处是文档向量可离线预计算、上 ANN 检索（百万级），代价是两句编码阶段无交互。

数据口径（与 base.py / crossencoder 一致）：
  - 训练 = train_sample_10k.jsonl + validation.jsonl（共 18,620 对）；
  - 从训练池里按标签分层留出 `--calib-ratio`（默认 10%）作为**校准集**，
    不参与梯度更新，只用于「每个 epoch 选 checkpoint + 选判别阈值」；
  - 测试集 test.jsonl 只在训练全部结束后评一次。
  说明：作业要求验证集也参与训练；若它参与了训练，再在上面选阈值/选模型会偏乐观，
  所以留出 10% 校准集。若只想用 train 训练、validation 做验证：`--train-splits train`。

三元组负例挖掘（--loss triplet && --neg-method bm25）：
  - 构建 BM25 索引的语料 = 训练对（不含校准集）里出现过的去重句子；
  - 对每个正例对 (s1, s2)：用 s1 当 query 检索，排除 s1、s2 以及训练集中已知与 s1
    构成正例的句子，取 BM25 分数最高的一条作为负例；
  - 硬负例比随机负例更有信息量，但也更可能有标注噪声（本题数据本身有噪声）。

产物（默认在 homework/outputs/biencoder/）：
  cosine：
    biencoder_best.pt / biencoder_results.json / biencoder_train_log.jsonl
    biencoder_test_predictions.jsonl / biencoder_console.log
  triplet：
    biencoder_triplet_best.pt / biencoder_triplet_results.json / biencoder_triplet_train_log.jsonl
    biencoder_triplet_test_predictions.jsonl / biencoder_triplet_console.log

用法（任意目录执行均可，路径默认相对本文件位置）：
  # 1) cosine（原有行为）
  python biencoder_train.py

  # 2) 三元组继续训练（从已有 cosine checkpoint 初始化，BM25 挖 hard negative）
  python biencoder_train.py --loss triplet --epochs 2 --lr 1e-5

  # 3) 指定初始化 checkpoint / 随机负例对照
  python biencoder_train.py --loss triplet --init-from ../outputs/biencoder/biencoder_best.pt
  python biencoder_train.py --loss triplet --neg-method random

  # 4) 冒烟
  python biencoder_train.py --loss triplet --limit 500 --epochs 1

依赖：torch, transformers, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    BertConfig,
    BertModel,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)

# ── 默认路径：biencoder_train.py 在 homework/biencoder/ 下 ───────────────────
HOMEWORK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = HOMEWORK_DIR / "data"
DEFAULT_BERT_DIR = HOMEWORK_DIR / "bert-base-chinese"
DEFAULT_OUTPUT_DIR = HOMEWORK_DIR / "outputs" / "biencoder"

SPLIT_FILES = {
    "train": "train_sample_10k.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}


# ============================================================================
# 1. 数据与文本
# ============================================================================

def load_pairs(path: Path, limit: int = 0) -> list[tuple[str, str, int]]:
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
    """NFKC + 小写 + 合并空白，用于 BM25 语料去重与负例排除。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(text.split())


def char_ngram_tokens(text: str) -> list[str]:
    """中文 token：单字 + 相邻双字（不依赖分词，避免领域词切错）。"""
    compact = normalize_text(text).replace(" ", "")
    tokens = list(compact)
    tokens.extend(compact[i:i + 2] for i in range(len(compact) - 1))
    return tokens


def stratified_split(pairs: list[tuple[str, str, int]], ratio: float,
                     seed: int) -> tuple[list, list]:
    """按 label 分层留出校准集，其余作训练集（固定 seed，可复现）。"""
    if not 0.0 < ratio < 0.5:
        raise ValueError(f"--calib-ratio 需在 (0, 0.5) 内，收到 {ratio}")
    rng = np.random.default_rng(seed)
    calib_indices: list[int] = []
    for label in (0, 1):
        indices = np.array([i for i, (_, _, y) in enumerate(pairs) if y == label], dtype=np.int64)
        rng.shuffle(indices)
        n_take = int(round(len(indices) * ratio))
        calib_indices.extend(indices[:n_take].tolist())
    calib_set = set(calib_indices)
    train_pairs = [p for i, p in enumerate(pairs) if i not in calib_set]
    calib_pairs = [pairs[i] for i in sorted(calib_indices)]
    return train_pairs, calib_pairs


# ============================================================================
# 2. BM25 负例挖掘
# ============================================================================

class BM25Index:
    """
    轻量 Okapi BM25 倒排索引，用于给「anchor → 语料句」批量打分。

        score(q, d) = Σ_{t∈q} IDF(t)·f(t,d)·(k1+1) / (f(t,d) + k1·(1-b+b·|d|/avgdl))
        IDF(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

    与 base.py 的区别：这里只需要「一条 query 对全语料打分」，
    所以把每个 term 的贡献预先算成权重数组，打分时直接按倒排表累加。
    语料规模约 1.5 万句，单条 query 只需十几到几十次 numpy 累加。
    """

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(corpus_tokens)
        df: Counter[str] = Counter()
        for tokens in corpus_tokens:
            df.update(set(tokens))
        self.idf = {term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
                    for term, freq in df.items()}
        self.doc_len = np.asarray([len(tokens) for tokens in corpus_tokens], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 0.0

        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, tokens in enumerate(corpus_tokens):
            for term, freq in Counter(tokens).items():
                ids, freqs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                freqs.append(freq)

        # 预计算每个 (term, doc) 的贡献：idf · tf·(k1+1) / (tf + K)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, (ids, freqs) in postings.items():
            ids_arr = np.asarray(ids, dtype=np.int64)
            tf = np.asarray(freqs, dtype=np.float64)
            dl = self.doc_len[ids_arr]
            norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
            weights = self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            self.postings[term] = (ids_arr, weights.astype(np.float32))

    def score_batch(self, queries: list[list[str]]) -> np.ndarray:
        """对一批 query 打分，返回 [B, N] 的分数矩阵。"""
        scores = np.zeros((len(queries), self.n), dtype=np.float32)
        for row, tokens in enumerate(queries):
            for term in set(tokens):
                posting = self.postings.get(term)
                if posting is not None:
                    ids, weights = posting
                    scores[row, ids] += weights
        return scores


@torch.no_grad()
def encode_texts(model: BiEncoder, tokenizer: BertTokenizer, texts: list[str],
                 device: torch.device, max_length: int,
                 batch_size: int = 256) -> torch.Tensor:
    """用当前 BiEncoder 批量编码句子，返回 L2 归一化后的 [N, H] CPU 张量。"""
    model.eval()
    embeddings: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt")
        emb = model.encode(enc["input_ids"].to(device),
                           enc["attention_mask"].to(device))
        embeddings.append(emb.float().cpu())
    return torch.cat(embeddings, dim=0)


def mine_negatives(train_pairs: list[tuple[str, str, int]], method: str = "bm25",
                   seed: int = 42, chunk_size: int = 64,
                   model: BiEncoder | None = None, tokenizer: BertTokenizer | None = None,
                   device: torch.device | None = None, max_length: int = 64,
                   max_sim: float = 0.8, topk: int = 50
                   ) -> tuple[list[tuple[str, str, str]], dict]:
    """
    为每个正例对 (s1, s2) 挖一条负例，返回三元组 (anchor, positive, negative)。

    - BM25 语料：训练对里去重后的句子；
    - 排除：anchor 本身、positive、训练集中与 anchor 构成正例的句子；
    - BM25 先取前 topk 个候选；若提供了 model（继续训练时的初始 BiEncoder），
      再用它的余弦相似度过滤「假负例」：anchor 与候选相似度 >= max_sim 的跳过
      （这类句子多半是未标注的重复/同义句，当负例会伤害训练）；
    - 过滤后取 BM25 分数最高的候选；全部不合格时取 topk 里最不相似的一条兜底。
    """
    corpus: list[str] = []
    corpus_index: dict[str, int] = {}
    for sentence1, sentence2, _ in train_pairs:
        for text in (normalize_text(sentence1), normalize_text(sentence2)):
            if text and text not in corpus_index:
                corpus_index[text] = len(corpus)
                corpus.append(text)

    positives = [(s1, s2) for s1, s2, label in train_pairs if label == 1]
    if not positives:
        raise ValueError("训练集里没有正例对，无法构造三元组")

    # 已知正例关系（双向），用于避免把「其实是正例」的句子当负例
    positive_map: dict[str, set[str]] = defaultdict(set)
    for sentence1, sentence2, label in train_pairs:
        if label == 1:
            anchor, positive = normalize_text(sentence1), normalize_text(sentence2)
            positive_map[anchor].add(positive)
            positive_map[positive].add(anchor)

    n_corpus = len(corpus)
    rng = np.random.default_rng(seed)
    triplets: list[tuple[str, str, str]] = []

    def excluded_indices(anchor_norm: str, positive_norm: str) -> set[int]:
        excluded = {corpus_index[anchor_norm], corpus_index[positive_norm]}
        for text in positive_map.get(anchor_norm, ()):    # 已知正例不算负例
            idx = corpus_index.get(text)
            if idx is not None:
                excluded.add(idx)
        return excluded

    if method == "random":
        for sentence1, sentence2 in positives:
            anchor_norm = normalize_text(sentence1)
            excluded = excluded_indices(anchor_norm, normalize_text(sentence2))
            candidates = np.asarray([i for i in range(n_corpus) if i not in excluded], dtype=np.int64)
            if len(candidates) == 0:
                continue
            idx = int(candidates[rng.integers(0, len(candidates))])
            triplets.append((sentence1, sentence2, corpus[idx]))
        return triplets, {"method": "random", "corpus": n_corpus, "positives": len(positives)}

    if method != "bm25":
        raise ValueError(f"未知负例策略：{method}（支持 bm25 / random）")

    print(f"  构建 BM25 索引：{n_corpus:,} 句 ...")
    index = BM25Index([char_ngram_tokens(sentence) for sentence in corpus])

    # 用初始模型编码整个候选语料，后面按余弦相似度过滤「看起来就是正例」的候选
    corpus_emb: torch.Tensor | None = None
    if model is not None:
        if tokenizer is None or device is None:
            raise ValueError("使用假负例过滤时必须传入 tokenizer 和 device")
        print(f"  用当前模型编码 {n_corpus:,} 句，用于过滤假负例 ...")
        corpus_emb = encode_texts(model, tokenizer, corpus, device, max_length)

    print(f"  开始挖掘 {len(positives):,} 条负例 ...")
    kth = min(max(int(topk), 1), n_corpus)
    n_filtered = 0
    n_no_safe = 0
    for start in range(0, len(positives), chunk_size):
        batch = positives[start:start + chunk_size]
        queries = [char_ngram_tokens(anchor) for anchor, _ in batch]
        scores = index.score_batch(queries)

        for row, (sentence1, sentence2) in enumerate(batch):
            anchor_norm = normalize_text(sentence1)
            excluded = excluded_indices(anchor_norm, normalize_text(sentence2))
            if excluded:
                scores[row, list(excluded)] = -np.inf

            # BM25 前 kth 个候选，按分数降序
            top = np.argpartition(-scores[row], kth - 1)[:kth]
            top = top[np.argsort(-scores[row][top])]
            top = top[np.isfinite(scores[row][top])]

            if len(top) == 0:                          # 全被排除：随机兜底
                candidates = np.asarray([i for i in range(n_corpus) if i not in excluded],
                                        dtype=np.int64)
                if len(candidates) == 0:
                    continue
                best = int(candidates[rng.integers(0, len(candidates))])
            elif corpus_emb is not None:
                anchor_emb = corpus_emb[corpus_index[anchor_norm]]
                sims = torch.mv(corpus_emb[top], anchor_emb).numpy()
                safe = sims < max_sim
                n_filtered += int((~safe).sum())
                if safe.any():
                    best = int(top[int(np.argmax(safe))])      # 最相似的「安全」候选
                else:
                    n_no_safe += 1
                    best = int(top[int(np.argmin(sims))])      # 全不安全：取最不相似的一条
            else:
                best = int(top[0])

            if not np.isfinite(scores[row, best]):     # 兜底再检查一次
                candidates = np.asarray([i for i in range(n_corpus) if i not in excluded],
                                        dtype=np.int64)
                if len(candidates) == 0:
                    continue
                best = int(candidates[rng.integers(0, len(candidates))])
            triplets.append((sentence1, sentence2, corpus[best]))

        if (start // chunk_size + 1) % 20 == 0:
            print(f"    已处理 {min(start + chunk_size, len(positives)):,}/{len(positives):,} 个正例")

    return triplets, {
        "method": "bm25",
        "corpus": n_corpus,
        "positives": len(positives),
        "topk": kth,
        "max_sim": max_sim,
        "filtered_high_sim": n_filtered,
        "no_safe_fallback": n_no_safe,
    }


# ============================================================================
# 3. Dataset
# ============================================================================

class PairDataset(Dataset):
    """cosine / 评估用：把 (s1, s2, label) 预先 tokenize 成 id 序列。"""

    def __init__(self, pairs: list[tuple[str, str, int]], tokenizer: BertTokenizer,
                 max_length: int):
        enc1 = tokenizer([p[0] for p in pairs], truncation=True, max_length=max_length,
                         add_special_tokens=True)
        enc2 = tokenizer([p[1] for p in pairs], truncation=True, max_length=max_length,
                         add_special_tokens=True)
        self.ids1 = [torch.tensor(ids, dtype=torch.long) for ids in enc1["input_ids"]]
        self.ids2 = [torch.tensor(ids, dtype=torch.long) for ids in enc2["input_ids"]]
        self.labels = torch.tensor([p[2] for p in pairs], dtype=torch.float)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {
            "a_ids": self.ids1[index],
            "b_ids": self.ids2[index],
            "label": self.labels[index],
        }


class TripletDataset(Dataset):
    """triplet 用：把 (anchor, positive, negative) 三句话预先 tokenize。"""

    def __init__(self, triplets: list[tuple[str, str, str]], tokenizer: BertTokenizer,
                 max_length: int):
        def encode(texts: list[str]) -> list[torch.Tensor]:
            enc = tokenizer(texts, truncation=True, max_length=max_length,
                            add_special_tokens=True)
            return [torch.tensor(ids, dtype=torch.long) for ids in enc["input_ids"]]

        self.anchor_ids = encode([t[0] for t in triplets])
        self.positive_ids = encode([t[1] for t in triplets])
        self.negative_ids = encode([t[2] for t in triplets])

    def __len__(self) -> int:
        return len(self.anchor_ids)

    def __getitem__(self, index: int) -> dict:
        return {
            "a_ids": self.anchor_ids[index],
            "p_ids": self.positive_ids[index],
            "n_ids": self.negative_ids[index],
        }


def make_collate_fn(pad_token_id: int):
    """cosine 用：两边动态 padding 到同一长度。"""

    def _pad(sequences: list[torch.Tensor], max_len: int) -> torch.Tensor:
        out = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long)
        for row, seq in enumerate(sequences):
            out[row, :seq.numel()] = seq
        return out

    def collate(batch: list[dict]) -> dict:
        seqs_a = [item["a_ids"] for item in batch]
        seqs_b = [item["b_ids"] for item in batch]
        max_len = max(max(s.numel() for s in seqs_a), max(s.numel() for s in seqs_b))
        a_ids = _pad(seqs_a, max_len)
        b_ids = _pad(seqs_b, max_len)
        return {
            "a_ids": a_ids,
            "a_mask": (a_ids != pad_token_id).long(),
            "b_ids": b_ids,
            "b_mask": (b_ids != pad_token_id).long(),
            "label": torch.stack([item["label"] for item in batch]),
        }
    return collate


def make_triplet_collate_fn(pad_token_id: int):
    """triplet 用：anchor / positive / negative 一起 padding 到同一长度。"""

    def _pad(sequences: list[torch.Tensor], max_len: int) -> torch.Tensor:
        out = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long)
        for row, seq in enumerate(sequences):
            out[row, :seq.numel()] = seq
        return out

    def collate(batch: list[dict]) -> dict:
        seqs_a = [item["a_ids"] for item in batch]
        seqs_p = [item["p_ids"] for item in batch]
        seqs_n = [item["n_ids"] for item in batch]
        max_len = max(max(s.numel() for s in seqs_a),
                      max(s.numel() for s in seqs_p),
                      max(s.numel() for s in seqs_n))
        a_ids = _pad(seqs_a, max_len)
        p_ids = _pad(seqs_p, max_len)
        n_ids = _pad(seqs_n, max_len)
        return {
            "a_ids": a_ids,
            "a_mask": (a_ids != pad_token_id).long(),
            "p_ids": p_ids,
            "p_mask": (p_ids != pad_token_id).long(),
            "n_ids": n_ids,
            "n_mask": (n_ids != pad_token_id).long(),
        }
    return collate


# ============================================================================
# 4. 模型
# ============================================================================

class BiEncoder(nn.Module):
    """
    Siamese 双塔：共享 BERT 骨干，mean pooling 得到句向量，L2 归一化。

    mean pooling 用 attention_mask 加权，只平均真实 token；
    L2 归一化后余弦相似度 == 点积。
    """

    def __init__(self, bert_path: str | Path, pool: str = "mean",
                 dropout: float = 0.1, num_hidden_layers: int = 0):
        super().__init__()
        if pool not in ("mean", "cls"):
            raise ValueError(f"pool 只支持 mean/cls，收到 {pool}")
        config = BertConfig.from_pretrained(str(bert_path))
        if num_hidden_layers and num_hidden_layers > 0:
            config.num_hidden_layers = num_hidden_layers
        self.bert = BertModel.from_pretrained(str(bert_path), config=config)
        self.pool = pool
        self.dropout = nn.Dropout(dropout)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        hidden = out.last_hidden_state                       # [B, L, H]
        if self.pool == "cls":
            vec = hidden[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).float()      # [B, L, 1]
            vec = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(self.dropout(vec), p=2, dim=-1)   # [B, H]

    def forward(self, a_ids, a_mask, b_ids, b_mask):
        """cosine/评估用：两句拼成一个 batch 过一次 BERT。"""
        batch_size = a_ids.size(0)
        ids = torch.cat([a_ids, b_ids], dim=0)
        mask = torch.cat([a_mask, b_mask], dim=0)
        emb = self.encode(ids, mask)
        return emb[:batch_size], emb[batch_size:]


# ============================================================================
# 5. 指标与阈值
# ============================================================================

@dataclass
class BinaryMetrics:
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
    在校准集上精确搜索使正例 F1 最大的阈值（O(n log n)，不是 101 点网格）。

    按分数降序排列后，任一阈值等价于「取前 k 个判正例」，用前缀和一次算出
    所有 k 的 TP/FP/FN；只在「同分块的最后一项」切；F1 并列时比准确率、再比阈值。
    返回 (threshold, 该阈值下的 F1, 该阈值下的准确率)，预测规则 score >= threshold。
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

    tp = np.cumsum(sorted_labels)
    fp = np.arange(1, n + 1) - tp
    fn = n_pos - tp
    f1 = 2.0 * tp / np.maximum(2.0 * tp + fp + fn, 1.0)
    accuracy = (tp + (n - np.arange(1, n + 1) - fn)) / n

    if n > 1:
        candidates = np.flatnonzero(sorted_scores[:-1] > sorted_scores[1:])
        candidates = np.append(candidates, n - 1)
    else:
        candidates = np.array([0])

    best = candidates[np.lexsort((sorted_scores[candidates],
                                  accuracy[candidates],
                                  f1[candidates]))[-1]]
    return float(sorted_scores[best]), float(f1[best]), float(accuracy[best])


# ============================================================================
# 6. 训练 / 推理
# ============================================================================

def train_one_epoch(model: BiEncoder, loader: DataLoader, optimizer, scheduler,
                    device: torch.device, margin: float, epoch: int, epochs: int,
                    log_every: int, log_handle=None) -> float:
    """cosine 训练循环（CosineEmbeddingLoss）。"""
    model.train()
    total_loss = 0.0
    total_samples = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, 1):
        a_ids = batch["a_ids"].to(device, non_blocking=True)
        a_mask = batch["a_mask"].to(device, non_blocking=True)
        b_ids = batch["b_ids"].to(device, non_blocking=True)
        b_mask = batch["b_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        emb_a, emb_b = model(a_ids, a_mask, b_ids, b_mask)
        target = labels * 2.0 - 1.0          # 0/1 → -1/+1
        loss = F.cosine_embedding_loss(emb_a, emb_b, target, margin=margin)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * labels.size(0)
        total_samples += labels.size(0)

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            avg = total_loss / max(total_samples, 1)
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - started
            print(f"  epoch {epoch}/{epochs}  step {step}/{len(loader)}  "
                  f"loss={avg:.4f}  lr={lr:.2e}  {elapsed:.0f}s", flush=True)
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "loss": round(float(loss.item()), 6),
                    "avg_loss": round(avg, 6),
                    "lr": lr,
                    "elapsed_s": round(elapsed, 2),
                }, ensure_ascii=False) + "\n")
                log_handle.flush()

    return total_loss / max(total_samples, 1)


def train_one_epoch_triplet(model: BiEncoder, loader: DataLoader, optimizer, scheduler,
                            device: torch.device, margin: float, epoch: int, epochs: int,
                            log_every: int, log_handle=None) -> float:
    """
    triplet 训练循环（TripletMarginLoss）。

    encode() 输出已 L2 归一化，向量在单位球上，欧氏距离与余弦距离单调相关；
    直接对 (anchor, positive, negative) 用 triplet_margin_loss 即可：
        d(anchor, positive) + margin < d(anchor, negative)
    """
    model.train()
    total_loss = 0.0
    total_samples = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, 1):
        a_ids = batch["a_ids"].to(device, non_blocking=True)
        a_mask = batch["a_mask"].to(device, non_blocking=True)
        p_ids = batch["p_ids"].to(device, non_blocking=True)
        p_mask = batch["p_mask"].to(device, non_blocking=True)
        n_ids = batch["n_ids"].to(device, non_blocking=True)
        n_mask = batch["n_mask"].to(device, non_blocking=True)

        batch_size = a_ids.size(0)
        ids = torch.cat([a_ids, p_ids, n_ids], dim=0)
        mask = torch.cat([a_mask, p_mask, n_mask], dim=0)
        emb = model.encode(ids, mask)
        emb_a = emb[:batch_size]
        emb_p = emb[batch_size:2 * batch_size]
        emb_n = emb[2 * batch_size:]

        loss = F.triplet_margin_loss(emb_a, emb_p, emb_n, margin=margin)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            avg = total_loss / max(total_samples, 1)
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - started
            print(f"  epoch {epoch}/{epochs}  step {step}/{len(loader)}  "
                  f"loss={avg:.4f}  lr={lr:.2e}  {elapsed:.0f}s", flush=True)
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "loss": round(float(loss.item()), 6),
                    "avg_loss": round(avg, 6),
                    "lr": lr,
                    "elapsed_s": round(elapsed, 2),
                }, ensure_ascii=False) + "\n")
                log_handle.flush()

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def predict_scores(model: BiEncoder, loader: DataLoader, device: torch.device
                   ) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_sims: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch in loader:
        a_ids = batch["a_ids"].to(device, non_blocking=True)
        a_mask = batch["a_mask"].to(device, non_blocking=True)
        b_ids = batch["b_ids"].to(device, non_blocking=True)
        b_mask = batch["b_mask"].to(device, non_blocking=True)
        emb_a, emb_b = model(a_ids, a_mask, b_ids, b_mask)
        all_sims.append(F.cosine_similarity(emb_a, emb_b, dim=-1).float().cpu())
        all_labels.append(batch["label"].long().cpu())
    return torch.cat(all_sims).numpy(), torch.cat(all_labels).numpy()


@torch.no_grad()
def evaluate(model: BiEncoder, dataset: PairDataset, device: torch.device,
             batch_size: int, collate_fn, threshold: float | None = None) -> dict:
    """跑一遍数据：收集相似度；threshold=None 时在当前数据上搜阈值。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)
    sims, labels = predict_scores(model, loader, device)
    if threshold is None:
        threshold, _, _ = find_best_threshold(sims, labels)
    metrics = binary_metrics(labels, (sims >= threshold).astype(np.int64))
    try:
        auc = float(roc_auc_score(labels, sims))
    except ValueError:
        auc = float("nan")
    return {
        "threshold": float(threshold),
        "metrics": metrics,
        "auc": auc,
        "scores": sims,
        "labels": labels,
    }


# ============================================================================
# 7. 输出
# ============================================================================

class Tee:
    """把 stdout 同时写到控制台和文件。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def print_metrics_block(name: str, metrics: BinaryMetrics, auc: float) -> None:
    print(f"  {name:<8}: Acc={metrics.accuracy:.4f}  P={metrics.precision:.4f}  "
          f"R={metrics.recall:.4f}  F1={metrics.f1:.4f}  F1w={metrics.f1_weighted:.4f}  "
          f"AUC={auc:.4f}")
    print(f"            混淆矩阵: TP={metrics.tp}  FP={metrics.fp}  "
          f"FN={metrics.fn}  TN={metrics.tn}")


# ============================================================================
# 8. 主流程
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BiEncoder（双塔）文本匹配训练与评测：cosine / triplet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), type=str)
    parser.add_argument("--bert-path", default=str(DEFAULT_BERT_DIR), type=str,
                        help="本地 bert-base-chinese 目录")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), type=str)
    parser.add_argument("--train-splits", default="train,validation", type=str,
                        help="参与训练的 split，逗号分隔（train,validation / train）")
    parser.add_argument("--calib-ratio", default=0.1, type=float,
                        help="从训练池分层留出的校准集比例（只用于选阈值/选 epoch）")
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--eval-batch-size", default=64, type=int)
    parser.add_argument("--lr", default=None, type=float,
                        help="学习率；不填时 cosine 用 2e-5、triplet 用 1e-5")
    parser.add_argument("--weight-decay", default=0.01, type=float)
    parser.add_argument("--warmup-ratio", default=0.1, type=float)
    parser.add_argument("--max-length", default=64, type=int)
    parser.add_argument("--margin", default=0.3, type=float,
                        help="cosine_embedding_loss / triplet_margin_loss 的 margin")
    parser.add_argument("--pool", default="mean", choices=["mean", "cls"])
    parser.add_argument("--num-hidden-layers", default=0, type=int,
                        help="只用前 N 层 BERT（0=全部 12 层）")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--log-every", default=50, type=int)
    parser.add_argument("--limit", default=0, type=int,
                        help="每个 split 只取前 N 条（0=全量，冒烟测试用）")

    # ── 新增：loss 选择与三元组继续训练 ────────────────────────────────
    parser.add_argument("--loss", default="cosine", choices=["cosine", "triplet"],
                        help="训练目标：cosine=CosineEmbeddingLoss，triplet=TripletMarginLoss")
    parser.add_argument("--init-from", default="", type=str,
                        help="从已有 checkpoint 初始化权重继续训练；"
                             "triplet 模式不填时自动找 <output-dir>/biencoder_best.pt")
    parser.add_argument("--neg-method", default="bm25", choices=["bm25", "random"],
                        help="triplet 负例来源：bm25=训练语料里检索 hard negative，random=随机")
    parser.add_argument("--neg-topk", default=50, type=int,
                        help="BM25 每条 anchor 取的候选数（再用模型余弦过滤假负例）")
    parser.add_argument("--neg-max-sim", default=0.85, type=float,
                        help="假负例过滤阈值：候选与 anchor 的当前模型余弦 >= 该值则跳过")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)

    # 不显式指定 lr 时：cosine 沿用 2e-5；triplet 是继续训练，默认更小的 1e-5
    if args.lr is None:
        args.lr = 1e-5 if args.loss == "triplet" else 2e-5
    prefix = "biencoder_triplet" if args.loss == "triplet" else "biencoder"

    data_dir = Path(args.data_dir).resolve()
    bert_path = Path(args.bert_path).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    console_path = out_dir / f"{prefix}_console.log"
    log_file = console_path.open("w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not bert_path.exists():
            raise FileNotFoundError(f"找不到 BERT 目录：{bert_path}")

        print("=" * 80)
        print(f"BiEncoder（双塔）文本匹配 · 训练与评测  [loss={args.loss}]")
        print("=" * 80)
        print(f"设备        : {device}"
              + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
        print(f"BERT 路径   : {bert_path}")
        print(f"输出目录    : {out_dir}")

        split_names = [s.strip() for s in args.train_splits.split(",") if s.strip()]
        unknown = [s for s in split_names if s not in SPLIT_FILES]
        if unknown:
            raise ValueError(f"未知 split：{unknown}，可选 {list(SPLIT_FILES)}")
        if "test" in split_names:
            raise ValueError("test 不能参与训练")

        pool_pairs: list[tuple[str, str, int]] = []
        for name in split_names:
            rows = load_pairs(data_dir / SPLIT_FILES[name], args.limit)
            pool_pairs.extend(rows)
            print(f"  载入 {name:<10}: {len(rows):,} 对  ({data_dir / SPLIT_FILES[name]})")

        test_pairs = load_pairs(data_dir / SPLIT_FILES["test"], args.limit)
        print(f"  载入 test      : {len(test_pairs):,} 对")

        if "validation" in split_names:
            train_pairs, calib_pairs = stratified_split(pool_pairs, args.calib_ratio, args.seed)
        else:
            train_pairs = pool_pairs
            calib_pairs = load_pairs(data_dir / SPLIT_FILES["validation"], args.limit)

        print(f"\n训练对 {len(train_pairs):,} | 校准对（未参与训练）{len(calib_pairs):,} "
              f"| 测试对 {len(test_pairs):,}")

        tokenizer = BertTokenizer.from_pretrained(str(bert_path))
        collate_fn = make_collate_fn(tokenizer.pad_token_id)
        triplet_collate_fn = make_triplet_collate_fn(tokenizer.pad_token_id)

        print("\nTokenize 中...")
        t0 = time.time()
        calib_ds = PairDataset(calib_pairs, tokenizer, args.max_length)
        test_ds = PairDataset(test_pairs, tokenizer, args.max_length)
        print(f"  校准/测试集 Tokenize 完成，耗时 {time.time() - t0:.1f}s")

        model = BiEncoder(bert_path, pool=args.pool, dropout=0.1,
                          num_hidden_layers=args.num_hidden_layers).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n模型参数量：{n_params / 1e6:.1f}M  "
              f"(层数={model.bert.config.num_hidden_layers}, pool={args.pool})")

        # ── 从已有 checkpoint 继续训练（triplet 默认自动找 cosine 阶段模型）──
        init_path: Path | None = None
        if args.init_from:
            init_path = Path(args.init_from).resolve()
        elif args.loss == "triplet":
            candidate = out_dir / "biencoder_best.pt"
            if candidate.exists():
                init_path = candidate

        init_info = None
        if init_path is not None:
            if not init_path.exists():
                raise FileNotFoundError(f"找不到初始化 checkpoint：{init_path}")
            ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
            state = ckpt.get("model_state_dict", ckpt.get("state_dict"))
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                print(f"[警告] state_dict 不完全匹配：missing={len(missing)} "
                      f"unexpected={len(unexpected)}")
            ckpt_layers = ckpt.get("num_hidden_layers")
            if ckpt_layers and int(ckpt_layers) != model.bert.config.num_hidden_layers:
                print(f"[警告] checkpoint 层数 {ckpt_layers} 与当前 "
                      f"{model.bert.config.num_hidden_layers} 不一致，按当前配置加载。")
            init_info = {
                "path": str(init_path),
                "best_epoch": ckpt.get("best_epoch"),
                "threshold": ckpt.get("threshold"),
                "loss": ckpt.get("loss", "cosine"),
            }
            print(f"初始化权重  : {init_path}"
                  f"（epoch={ckpt.get('best_epoch', '?')}, 阈值={ckpt.get('threshold', float('nan')):.4f}）")
        else:
            print("初始化权重  : 无（从预训练 BERT 开始训练）")

        # ── 构造训练集：cosine 用成对数据；triplet 先用 BM25 挖负例 ──────────
        mining_info = None
        if args.loss == "cosine":
            train_ds = PairDataset(train_pairs, tokenizer, args.max_length)
            train_collate = collate_fn
        else:
            print("\n构造三元组 ...")
            t_mine = time.time()
            triplets, mining_info = mine_negatives(
                train_pairs, method=args.neg_method, seed=args.seed,
                model=model if init_path is not None else None,
                tokenizer=tokenizer, device=device,
                max_length=args.max_length,
                max_sim=args.neg_max_sim, topk=args.neg_topk,
            )
            print(f"  正例对 {mining_info['positives']:,} → 三元组 {len(triplets):,}，"
                  f"负例候选语料 {mining_info['corpus']:,} 句，"
                  f"耗时 {time.time() - t_mine:.1f}s")
            train_ds = TripletDataset(triplets, tokenizer, args.max_length)
            train_collate = triplet_collate_fn

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=train_collate, num_workers=0,
                                  pin_memory=device.type == "cuda", drop_last=False)
        print(f"  训练集构造完成，总耗时 {time.time() - t0:.1f}s")

        # BERT 微调惯例：bias / LayerNorm 不做 weight decay
        no_decay = ("bias", "LayerNorm.weight")
        grouped_params = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(k in n for k in no_decay)],
             "weight_decay": args.weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if any(k in n for k in no_decay)],
             "weight_decay": 0.0},
        ]
        optimizer = AdamW(grouped_params, lr=args.lr)
        total_steps = len(train_loader) * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
        print(f"总训练步数 {total_steps} | warmup {warmup_steps} | batch {args.batch_size} "
              f"| lr {args.lr:g} | epochs {args.epochs} | margin {args.margin:g}")

        # ── 初始模型也参与「最优 checkpoint」比较，保证继续训练不会变差 ────
        best_f1 = -1.0
        best_state: dict | None = None
        best_threshold = 0.5
        best_epoch = 0
        init_eval = None
        if init_path is not None:
            init_eval = evaluate(model, calib_ds, device, args.eval_batch_size, collate_fn)
            best_f1 = init_eval["metrics"].f1
            best_threshold = init_eval["threshold"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            print("\n初始模型（继续训练前）在 calibration 上的表现：")
            print_metrics_block("校准集", init_eval["metrics"], init_eval["auc"])
            print(f"  阈值={best_threshold:.4f}（作为继续训练的基线）")

        # ── 训练 ─────────────────────────────────────────────────────────
        step_log = (out_dir / f"{prefix}_train_log.jsonl").open("w", encoding="utf-8")
        history: list[dict] = []
        train_start = time.time()

        try:
            for epoch in range(1, args.epochs + 1):
                epoch_start = time.time()
                if args.loss == "cosine":
                    train_loss = train_one_epoch(
                        model, train_loader, optimizer, scheduler, device,
                        margin=args.margin, epoch=epoch, epochs=args.epochs,
                        log_every=args.log_every, log_handle=step_log,
                    )
                else:
                    train_loss = train_one_epoch_triplet(
                        model, train_loader, optimizer, scheduler, device,
                        margin=args.margin, epoch=epoch, epochs=args.epochs,
                        log_every=args.log_every, log_handle=step_log,
                    )

                calib = evaluate(model, calib_ds, device, args.eval_batch_size, collate_fn)
                calib_metrics = calib["metrics"]
                improved = calib_metrics.f1 > best_f1
                if improved:
                    best_f1 = calib_metrics.f1
                    best_threshold = calib["threshold"]
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}

                epoch_seconds = time.time() - epoch_start
                record = {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "calib": calib_metrics.to_dict(),
                    "calib_auc": calib["auc"],
                    "threshold": calib["threshold"],
                    "seconds": round(epoch_seconds, 1),
                    "is_best": improved,
                }
                history.append(record)
                print(f"\n[epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f}  "
                      f"耗时 {epoch_seconds:.0f}s")
                print_metrics_block("校准集", calib_metrics, calib["auc"])
                print(f"  阈值={calib['threshold']:.4f}  "
                      f"{'★ 刷新最优，保存 checkpoint' if improved else '未超过历史最优'}")
        finally:
            step_log.close()

        if best_state is None:
            raise RuntimeError("训练没有产生任何 checkpoint")
        model.load_state_dict(best_state)

        calib_final = evaluate(model, calib_ds, device, args.eval_batch_size,
                               collate_fn, threshold=best_threshold)
        test_final = evaluate(model, test_ds, device, args.eval_batch_size,
                              collate_fn, threshold=best_threshold)

        total_seconds = time.time() - train_start
        print("\n" + "=" * 80)
        print("训练完成 · 最终结果")
        print("=" * 80)
        if best_epoch == 0:
            print(f"最佳模型   : 初始 checkpoint（继续训练未带来提升，保留原模型）")
        else:
            print(f"最佳 epoch : {best_epoch}/{args.epochs}"
                  f"（校准集 F1={best_f1:.4f}）")
        print(f"判别阈值   : {best_threshold:.4f}（余弦相似度 >= 阈值 → 判相关）")
        if init_eval is not None:
            print(f"初始模型校准 F1={init_eval['metrics'].f1:.4f} → "
                  f"最终校准 F1={calib_final['metrics'].f1:.4f}")
        print_metrics_block("校准集", calib_final["metrics"], calib_final["auc"])
        print_metrics_block("测试集", test_final["metrics"], test_final["auc"])
        print(f"\n训练总耗时 : {total_seconds:.1f}s")

        test_labels = test_final["labels"]
        pos_ratio = float(np.mean(test_labels == 1))
        print(f"参考线     : 测试集全判相关 Acc={pos_ratio:.4f}  "
              f"F1={2 * pos_ratio / (1 + pos_ratio):.4f}（正例占比 {pos_ratio:.2%}）")

        # ── 保存权重与结果 ───────────────────────────────────────────────
        ckpt_path = out_dir / f"{prefix}_best.pt"
        torch.save({
            "model_state_dict": best_state,
            "threshold": best_threshold,
            "best_epoch": best_epoch,
            "loss": args.loss,
            "margin": args.margin,
            "pool": args.pool,
            "num_hidden_layers": model.bert.config.num_hidden_layers,
            "max_length": args.max_length,
            "bert_path": str(bert_path),
            "init_from": str(init_path) if init_path is not None else None,
            "args": vars(args),
            "calib_metrics": calib_final["metrics"].to_dict(),
            "test_metrics": test_final["metrics"].to_dict(),
        }, ckpt_path)

        results = {
            "method": f"BiEncoder({args.loss})",
            "loss": args.loss,
            "init_from": str(init_path) if init_path is not None else None,
            "bert_path": str(bert_path),
            "data": {
                "data_dir": str(data_dir),
                "train_splits": split_names,
                "n_train_pairs": len(train_pairs),
                "n_calib": len(calib_pairs),
                "n_test": len(test_pairs),
                "test_file": str(data_dir / SPLIT_FILES["test"]),
            },
            "triplet": ({
                "neg_method": args.neg_method,
                "neg_topk": args.neg_topk,
                "neg_max_sim": args.neg_max_sim,
                "n_triplets": len(train_ds),
                "mining": mining_info,
            } if args.loss == "triplet" else None),
            "config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "max_length": args.max_length,
                "margin": args.margin,
                "pool": args.pool,
                "num_hidden_layers": model.bert.config.num_hidden_layers,
                "calib_ratio": args.calib_ratio,
                "seed": args.seed,
                "n_params": n_params,
            },
            "history": history,
            "init": ({
                "path": init_info["path"] if init_info else None,
                "calib": init_eval["metrics"].to_dict(),
                "threshold": init_eval["threshold"],
                "auc": init_eval["auc"],
            } if init_eval is not None else None),
            "best_epoch": best_epoch,
            "threshold": best_threshold,
            "calib": {
                "n": calib_final["metrics"].n,
                "accuracy": calib_final["metrics"].accuracy,
                "precision": calib_final["metrics"].precision,
                "recall": calib_final["metrics"].recall,
                "f1": calib_final["metrics"].f1,
                "f1_weighted": calib_final["metrics"].f1_weighted,
                "auc": calib_final["auc"],
                "confusion_matrix": {
                    "tp": calib_final["metrics"].tp,
                    "fp": calib_final["metrics"].fp,
                    "fn": calib_final["metrics"].fn,
                    "tn": calib_final["metrics"].tn,
                },
            },
            "test": {
                "n": test_final["metrics"].n,
                "accuracy": test_final["metrics"].accuracy,
                "precision": test_final["metrics"].precision,
                "recall": test_final["metrics"].recall,
                "f1": test_final["metrics"].f1,
                "f1_weighted": test_final["metrics"].f1_weighted,
                "auc": test_final["auc"],
                "confusion_matrix": {
                    "tp": test_final["metrics"].tp,
                    "fp": test_final["metrics"].fp,
                    "fn": test_final["metrics"].fn,
                    "tn": test_final["metrics"].tn,
                },
            },
            "train_seconds": round(total_seconds, 1),
            "checkpoint": str(ckpt_path),
        }
        results_path = out_dir / f"{prefix}_results.json"
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                encoding="utf-8")

        preds_path = out_dir / f"{prefix}_test_predictions.jsonl"
        with preds_path.open("w", encoding="utf-8") as f:
            for (s1, s2, label), score, pred in zip(
                    test_pairs, test_final["scores"],
                    (test_final["scores"] >= best_threshold).astype(int)):
                f.write(json.dumps({
                    "sentence1": s1,
                    "sentence2": s2,
                    "label": int(label),
                    "score": round(float(score), 6),
                    "pred": int(pred),
                }, ensure_ascii=False) + "\n")

        print(f"\n权重   → {ckpt_path}")
        print(f"结果   → {results_path}")
        print(f"预测   → {preds_path}")
        print(f"日志   → {console_path}")
        return 0

    finally:
        sys.stdout = original_stdout
        log_file.close()


if __name__ == "__main__":
    sys.exit(main())
