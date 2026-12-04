#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
crossencoder_train.py —— CrossEncoder（交互型）文本匹配：训练 + 评测
==========================================================================

任务：给两句话，判断是不是同一个意思（相关 label=1，不相关 label=0）。

模型结构（交互型 / Cross-Encoder）：
    [CLS] sentence1 [SEP] sentence2 [SEP]
        └──────────────► BERT（12 层，两句在每一层都做 cross-attention）
                            └──► [CLS] 向量 ──► Dropout ──► Linear(768, 2) ──► logits
    损失：CrossEntropyLoss（标准二分类），label 0/1 直接监督。

与 BiEncoder 的关键差异：
  - 优点：两句在每一层都交互，表达能力强，精度通常更高；
  - 缺点：每对句子都要完整过一次 BERT，无法预计算向量，不能做大规模召回；
  - 定位：Reranker（对召回 Top-K 精排），对应「Bi 召回 + Cross 精排 + 阈值」的生产形态。
  - 评估：输出 2 维 logits，softmax 后 argmax 即预测，不需要像 BiEncoder 那样搜阈值。

数据口径（与 base.py / biencoder 一致）：
  - 训练 = train_sample_10k.jsonl + validation.jsonl（共 18,620 对）；
  - 从训练池里按标签分层留出 `--calib-ratio`（默认 10%）作为**校准集**，
    不参与梯度更新，只用于「每个 epoch 选 checkpoint」；
  - 测试集 test.jsonl 只在训练全部结束后评一次。
  说明：作业要求验证集也参与训练，若再拿它选 checkpoint 会偏乐观，所以留出 10% 校准集。
  若只想用 train 训练、validation 做验证：`--train-splits train`。

判决策略：
  softmax(logits)[1] >= 0.5（即 argmax）判为相关，阈值可用 --threshold 调整。

产物（默认在 homework/outputs/crossencoder/）：
  crossencoder_best.pt                最优 checkpoint（state_dict + 配置 + 指标）
  crossencoder_results.json           每 epoch 曲线、校准集/测试集指标、混淆矩阵
  crossencoder_train_log.jsonl        每 --log-every 步 loss/lr（画 loss 曲线用）
  crossencoder_test_predictions.jsonl 测试集逐对概率/预测（badcase 分析用）
  crossencoder_console.log            本次运行的完整屏幕输出

用法（任意目录执行均可，路径默认相对本文件位置）：
  python crossencoder_train.py
  python crossencoder_train.py --epochs 3 --batch-size 32 --lr 2e-5
  python crossencoder_train.py --limit 500 --epochs 1      # 冒烟测试
  python crossencoder_train.py --train-splits train        # validation 全量当校准集

依赖：torch, transformers, numpy, scikit-learn
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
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

# ── 默认路径：crossencoder_train.py 在 homework/crossencoder/ 下 ─────────────
HOMEWORK_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = HOMEWORK_DIR / "data"
DEFAULT_BERT_DIR = HOMEWORK_DIR / "bert-base-chinese"
DEFAULT_OUTPUT_DIR = HOMEWORK_DIR / "outputs" / "crossencoder"

SPLIT_FILES = {
    "train": "train_sample_10k.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}


# ============================================================================
# 1. 数据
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


class PairDataset(Dataset):
    """
    把 (s1, s2, label) 编码成 [CLS] s1 [SEP] s2 [SEP] 的 id 序列。

    tokenizer(s1, s2) 会自动生成 token_type_ids：s1 段为 0、s2 段为 1，
    这正是 BERT 原始 NSP 预训练用的两段格式。
    """

    def __init__(self, pairs: list[tuple[str, str, int]], tokenizer: BertTokenizer,
                 max_length: int):
        enc = tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )
        self.input_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc["input_ids"]]
        self.token_type_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc["token_type_ids"]]
        self.labels = torch.tensor([p[2] for p in pairs], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        return {
            "input_ids": self.input_ids[index],
            "token_type_ids": self.token_type_ids[index],
            "label": self.labels[index],
        }


def make_collate_fn(pad_token_id: int):
    """动态 padding：只补到 batch 内最长，attention_mask 由非 pad 位置得到。"""

    def _pad(sequences: list[torch.Tensor], max_len: int) -> torch.Tensor:
        out = torch.full((len(sequences), max_len), pad_token_id, dtype=torch.long)
        for row, seq in enumerate(sequences):
            out[row, :seq.numel()] = seq
        return out

    def collate(batch: list[dict]) -> dict:
        input_ids = _pad([item["input_ids"] for item in batch],
                         max(item["input_ids"].numel() for item in batch))
        token_type_ids = _pad([item["token_type_ids"] for item in batch], input_ids.size(1))
        attention_mask = (input_ids != pad_token_id).long()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "label": torch.stack([item["label"] for item in batch]),
        }
    return collate


# ============================================================================
# 2. 模型
# ============================================================================

class CrossEncoder(nn.Module):
    """
    [CLS] s1 [SEP] s2 [SEP] → BERT → [CLS] 向量 → Dropout → Linear(2)。

    与普通文本分类完全一致，区别只在输入是「两句话拼起来」，
    所以模型能利用句间交互（cross-attention）判断是否同义。
    """

    def __init__(self, bert_path: str | Path, dropout: float = 0.1,
                 num_hidden_layers: int = 0):
        super().__init__()
        config = BertConfig.from_pretrained(str(bert_path))
        if num_hidden_layers and num_hidden_layers > 0:
            config.num_hidden_layers = num_hidden_layers
        self.bert = BertModel.from_pretrained(str(bert_path), config=config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(config.hidden_size, 2)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids, return_dict=True)
        cls_vec = out.last_hidden_state[:, 0, :]     # [B, H]
        return self.classifier(self.dropout(cls_vec))  # [B, 2]


# ============================================================================
# 3. 指标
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


# ============================================================================
# 4. 训练 / 推理
# ============================================================================

def train_one_epoch(model: CrossEncoder, loader: DataLoader, optimizer, scheduler,
                    criterion, device: torch.device, epoch: int, epochs: int,
                    log_every: int, log_handle=None) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, 1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, labels)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * labels.size(0)
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_samples += labels.size(0)

        if log_every > 0 and (step % log_every == 0 or step == len(loader)):
            avg_loss = total_loss / max(total_samples, 1)
            avg_acc = total_correct / max(total_samples, 1)
            lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - started
            print(f"  epoch {epoch}/{epochs}  step {step}/{len(loader)}  "
                  f"loss={avg_loss:.4f}  acc={avg_acc:.4f}  lr={lr:.2e}  {elapsed:.0f}s",
                  flush=True)
            if log_handle is not None:
                log_handle.write(json.dumps({
                    "epoch": epoch,
                    "step": step,
                    "loss": round(float(loss.item()), 6),
                    "avg_loss": round(avg_loss, 6),
                    "avg_acc": round(avg_acc, 6),
                    "lr": lr,
                    "elapsed_s": round(elapsed, 2),
                }, ensure_ascii=False) + "\n")
                log_handle.flush()

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def predict_proba(model: CrossEncoder, loader: DataLoader,
                  device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """返回 (相关类概率, 真实标签)。"""
    model.eval()
    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        token_type_ids = batch["token_type_ids"].to(device, non_blocking=True)
        logits = model(input_ids, attention_mask, token_type_ids)
        probs = F.softmax(logits.float(), dim=-1)[:, 1]
        all_probs.append(probs.cpu())
        all_labels.append(batch["label"].cpu())
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


@torch.no_grad()
def evaluate(model: CrossEncoder, dataset: PairDataset, device: torch.device,
             batch_size: int, collate_fn, threshold: float = 0.5) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collate_fn, num_workers=0)
    probs, labels = predict_proba(model, loader, device)
    metrics = binary_metrics(labels, (probs >= threshold).astype(np.int64))
    try:
        auc = float(roc_auc_score(labels, probs))
    except ValueError:
        auc = float("nan")
    return {
        "threshold": float(threshold),
        "metrics": metrics,
        "auc": auc,
        "probs": probs,
        "labels": labels,
    }


# ============================================================================
# 5. 输出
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
# 6. 主流程
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CrossEncoder（交互型）文本匹配训练与评测",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), type=str)
    parser.add_argument("--bert-path", default=str(DEFAULT_BERT_DIR), type=str,
                        help="本地 bert-base-chinese 目录")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), type=str)
    parser.add_argument("--train-splits", default="train,validation", type=str,
                        help="参与训练的 split，逗号分隔（train,validation / train）")
    parser.add_argument("--calib-ratio", default=0.1, type=float,
                        help="从训练池分层留出的校准集比例（只用于选 epoch）")
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--eval-batch-size", default=64, type=int)
    parser.add_argument("--lr", default=2e-5, type=float)
    parser.add_argument("--weight-decay", default=0.01, type=float)
    parser.add_argument("--warmup-ratio", default=0.1, type=float)
    parser.add_argument("--max-length", default=128, type=int)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--num-hidden-layers", default=0, type=int,
                        help="只用前 N 层 BERT（0=全部 12 层）")
    parser.add_argument("--threshold", default=0.5, type=float,
                        help="相关类概率的判定阈值（0.5 即 argmax）")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--log-every", default=50, type=int)
    parser.add_argument("--limit", default=0, type=int,
                        help="每个 split 只取前 N 条（0=全量，冒烟测试用）")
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

    data_dir = Path(args.data_dir).resolve()
    bert_path = Path(args.bert_path).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    console_path = out_dir / "crossencoder_console.log"
    log_file = console_path.open("w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not bert_path.exists():
            raise FileNotFoundError(f"找不到 BERT 目录：{bert_path}")

        print("=" * 80)
        print("CrossEncoder（交互型）文本匹配 · 训练与评测")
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

        print("\nTokenize 中...")
        t0 = time.time()
        train_ds = PairDataset(train_pairs, tokenizer, args.max_length)
        calib_ds = PairDataset(calib_pairs, tokenizer, args.max_length)
        test_ds = PairDataset(test_pairs, tokenizer, args.max_length)
        print(f"  Tokenize 完成，耗时 {time.time() - t0:.1f}s")

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate_fn, num_workers=0,
                                  pin_memory=device.type == "cuda", drop_last=False)

        model = CrossEncoder(bert_path, dropout=args.dropout,
                             num_hidden_layers=args.num_hidden_layers).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n模型参数量：{n_params / 1e6:.1f}M  "
              f"(层数={model.bert.config.num_hidden_layers}, max_length={args.max_length})")

        # bias / LayerNorm 不做 weight decay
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
        criterion = nn.CrossEntropyLoss()
        print(f"总训练步数 {total_steps} | warmup {warmup_steps} | batch {args.batch_size} "
              f"| lr {args.lr:g} | epochs {args.epochs} | 判定阈值 {args.threshold:g}")

        # ── 训练 ─────────────────────────────────────────────────────────
        step_log = (out_dir / "crossencoder_train_log.jsonl").open("w", encoding="utf-8")
        history: list[dict] = []
        best_state: dict | None = None
        best_f1 = -1.0
        best_epoch = 0
        train_start = time.time()

        try:
            for epoch in range(1, args.epochs + 1):
                epoch_start = time.time()
                train_loss, train_acc = train_one_epoch(
                    model, train_loader, optimizer, scheduler, criterion, device,
                    epoch=epoch, epochs=args.epochs,
                    log_every=args.log_every, log_handle=step_log,
                )

                calib = evaluate(model, calib_ds, device, args.eval_batch_size,
                                 collate_fn, threshold=args.threshold)
                calib_metrics = calib["metrics"]
                improved = calib_metrics.f1 > best_f1
                if improved:
                    best_f1 = calib_metrics.f1
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}

                epoch_seconds = time.time() - epoch_start
                history.append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "train_acc": round(train_acc, 6),
                    "calib": calib_metrics.to_dict(),
                    "calib_auc": calib["auc"],
                    "seconds": round(epoch_seconds, 1),
                    "is_best": improved,
                })
                print(f"\n[epoch {epoch}/{args.epochs}] train_loss={train_loss:.4f}  "
                      f"train_acc={train_acc:.4f}  耗时 {epoch_seconds:.0f}s")
                print_metrics_block("校准集", calib_metrics, calib["auc"])
                print(f"  {'★ 刷新最优，保存 checkpoint' if improved else '未超过历史最优'}")
        finally:
            step_log.close()

        if best_state is None:
            raise RuntimeError("训练没有产生任何 checkpoint")
        model.load_state_dict(best_state)

        calib_final = evaluate(model, calib_ds, device, args.eval_batch_size,
                               collate_fn, threshold=args.threshold)
        test_final = evaluate(model, test_ds, device, args.eval_batch_size,
                              collate_fn, threshold=args.threshold)

        total_seconds = time.time() - train_start
        print("\n" + "=" * 80)
        print("训练完成 · 最终结果")
        print("=" * 80)
        print(f"最佳 epoch : {best_epoch}/{args.epochs}（校准集 F1={best_f1:.4f}）")
        print(f"判定规则   : softmax(相关类概率) >= {args.threshold:g}")
        print_metrics_block("校准集", calib_final["metrics"], calib_final["auc"])
        print_metrics_block("测试集", test_final["metrics"], test_final["auc"])
        print(f"\n训练总耗时 : {total_seconds:.1f}s")

        test_labels = test_final["labels"]
        pos_ratio = float(np.mean(test_labels == 1))
        print(f"参考线     : 测试集全判相关 Acc={pos_ratio:.4f}  "
              f"F1={2 * pos_ratio / (1 + pos_ratio):.4f}（正例占比 {pos_ratio:.2%}）")

        # ── 保存权重与结果 ───────────────────────────────────────────────
        ckpt_path = out_dir / "crossencoder_best.pt"
        torch.save({
            "model_state_dict": best_state,
            "threshold": args.threshold,
            "best_epoch": best_epoch,
            "dropout": args.dropout,
            "num_hidden_layers": model.bert.config.num_hidden_layers,
            "max_length": args.max_length,
            "bert_path": str(bert_path),
            "args": vars(args),
            "calib_metrics": calib_final["metrics"].to_dict(),
            "test_metrics": test_final["metrics"].to_dict(),
        }, ckpt_path)

        results = {
            "method": "CrossEncoder",
            "bert_path": str(bert_path),
            "data": {
                "data_dir": str(data_dir),
                "train_splits": split_names,
                "n_train": len(train_pairs),
                "n_calib": len(calib_pairs),
                "n_test": len(test_pairs),
                "test_file": str(data_dir / SPLIT_FILES["test"]),
            },
            "config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "warmup_ratio": args.warmup_ratio,
                "max_length": args.max_length,
                "dropout": args.dropout,
                "num_hidden_layers": model.bert.config.num_hidden_layers,
                "calib_ratio": args.calib_ratio,
                "threshold": args.threshold,
                "seed": args.seed,
                "n_params": n_params,
            },
            "history": history,
            "best_epoch": best_epoch,
            "threshold": args.threshold,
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
        results_path = out_dir / "crossencoder_results.json"
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                encoding="utf-8")

        preds_path = out_dir / "crossencoder_test_predictions.jsonl"
        with preds_path.open("w", encoding="utf-8") as f:
            for (s1, s2, label), prob, pred in zip(
                    test_pairs, test_final["probs"],
                    (test_final["probs"] >= args.threshold).astype(int)):
                f.write(json.dumps({
                    "sentence1": s1,
                    "sentence2": s2,
                    "label": int(label),
                    "score": round(float(prob), 6),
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
