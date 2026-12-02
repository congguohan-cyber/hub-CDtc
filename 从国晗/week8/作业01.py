"""第 8 周：用 LCQMC 训练 BiEncoder 和 CrossEncoder，再做跨域评测。"""

import argparse
import hashlib
import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
LOCAL_BERT = ROOT.parent / "第六周_分类方法对比" / "models" / "bert-base-chinese"
METHODS = ("biencoder", "crossencoder")


def normalized_text(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_key(row):
    # 匹配标签与句子顺序无关，反过来的同一句对也算重复。
    return tuple(sorted(normalized_text(row[field]) for field in ("sentence1", "sentence2")))


def prepare_data(data_dir):
    files = {
        "test": "test.jsonl",
        "afqmc": "afqmc_validation.jsonl",
        "validation": "validation.jsonl",
        "train": "train.jsonl",
    }
    splits, report = {}, {}
    seen = set()
    for split, filename in files.items():
        path = data_dir / filename
        if split == "afqmc" and not path.exists():
            continue
        raw = path.read_bytes()
        raw_count = 0
        by_pair, conflicting = {}, set()
        for line_number, line in enumerate(raw.decode("utf-8-sig").split("\n"), 1):
            if not line.strip():
                continue
            raw_count += 1
            row = json.loads(line)
            if str(row["label"]) not in {"0", "1"}:
                raise ValueError(f"{path}:{line_number} 标签必须是 0 或 1")
            row["label"] = int(row["label"])
            row["line"] = line_number
            key = pair_key(row)
            if not all(key):
                raise ValueError(f"{path}:{line_number} 句子不能为空")
            first = by_pair.setdefault(key, row)
            if first["label"] != row["label"]:
                conflicting.add(key)

        overlap = seen.intersection(by_pair)
        rows = [row for key, row in by_pair.items() if key not in overlap and key not in conflicting]
        seen.update(by_pair)
        counts = Counter(row["label"] for row in rows)
        if set(counts) != {0, 1}:
            raise ValueError(f"{path} 清理后必须同时包含两个类别")
        splits[split] = rows
        report[split] = {
            "file": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "raw": raw_count,
            "within_split_duplicate_rows": raw_count - len(by_pair),
            "overlap_with_higher_priority_pairs": len(overlap),
            "conflicting_pairs_without_overlap": len(conflicting - overlap),
            "retained": len(rows),
            "negative": counts[0],
            "positive": counts[1],
        }
    return splits, report


def best_threshold(scores, labels):
    # 从高分往低分放行，每遇到一个新分值才产生一种新预测。
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    true_positives = np.cumsum(labels[order])[ends]
    f1_values = 2 * true_positives / (ends + 1 + labels.sum())
    # 同分时取更高的阈值，预测为正例的句对更少。
    return float(sorted_scores[ends[np.argmax(f1_values)]])


def binary_metrics(labels, predictions):
    tp = int(((labels == 1) & (predictions == 1)).sum())
    tn = int(((labels == 0) & (predictions == 0)).sum())
    fp = int(((labels == 0) & (predictions == 1)).sum())
    fn = int(((labels == 1) & (predictions == 0)).sum())
    f1_positive = 2 * tp / (2 * tp + fp + fn)
    f1_negative = 2 * tn / (2 * tn + fp + fn)
    return {
        "n": len(labels),
        "accuracy": (tp + tn) / len(labels),
        "f1_weighted": (f1_positive * (tp + fn) + f1_negative * (tn + fp)) / len(labels),
        "f1_positive": f1_positive,
        "precision_positive": tp / (tp + fp) if tp + fp else 0.0,
        "recall_positive": tp / (tp + fn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


class BiEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def encode(self, inputs):
        hidden = self.backbone(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1, dtype=torch.float32) / mask.sum(dim=1)
        return F.normalize(pooled, dim=-1)

    def forward(self, inputs):
        # 输入顺序是 [一批 A 句, 同批 B 句]，每一句各自做注意力。
        return self.encode(inputs).chunk(2, dim=0)


class CrossEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(backbone.config.hidden_size, 2))

    def forward(self, inputs):
        # A 和 B 由 tokenizer 拼进同一条序列，首 token 表示接二分类头。
        cls = self.backbone(**inputs).last_hidden_state[:, 0]
        return self.classifier(cls)


ARCHITECTURES = {"biencoder": BiEncoder, "crossencoder": CrossEncoder}


def collate_pairs(rows, tokenizer, method, max_length):
    first = [row["sentence1"] for row in rows]
    second = [row["sentence2"] for row in rows]
    token_options = dict(padding=True, pad_to_multiple_of=8, truncation=True, max_length=max_length,
                         return_tensors="pt")
    if method == "biencoder":
        inputs = tokenizer(first + second, **token_options)
    else:
        inputs = tokenizer(first, second, **token_options)
    return inputs, torch.tensor([row["label"] for row in rows], dtype=torch.long)


def make_loader(rows, tokenizer, method, max_length, batch_size, device, shuffle=False):
    return DataLoader(
        rows, batch_size=batch_size, shuffle=shuffle, pin_memory=device.type == "cuda",
        collate_fn=lambda batch: collate_pairs(batch, tokenizer, method, max_length),
    )


@torch.inference_mode()
def score_pairs(model, loader, method, device):
    model.eval()
    results = []
    for inputs, _ in loader:
        inputs = inputs.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            scores = model(inputs)
        if method == "biencoder":
            left, right = scores
            scores = (left * right).sum(dim=1)
        else:
            scores = scores.float().softmax(dim=1)[:, 1]
        results.append(scores.cpu().numpy())
    scores = np.concatenate(results)
    if not np.isfinite(scores).all():
        raise RuntimeError(f"{method} 产生了非有限分数")
    return scores


def labels_for(rows):
    return np.array([row["label"] for row in rows], dtype=np.int64)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, model, method, threshold, max_length, epoch, base):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "weights": model.state_dict(),
        "config": model.backbone.config.to_dict(),
        "method": method,
        "threshold": threshold,
        "max_length": max_length,
        "epoch": epoch,
        "base": base,
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    backbone = AutoModel.from_config(AutoConfig.for_model(config.pop("model_type"), **config))
    model = ARCHITECTURES[saved["method"]](backbone)
    model.load_state_dict(saved["weights"])
    return model.to(device), {key: value for key, value in saved.items() if key not in {"config", "weights"}}


def evaluate_and_save(folder, split, rows, scores, threshold):
    predictions = scores >= threshold
    with (folder / f"pred_{split}.jsonl").open("w", encoding="utf-8") as handle:
        for row, score, prediction in zip(rows, scores, predictions, strict=True):
            result = {**row, "score": float(score), "prediction": int(prediction)}
            handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return binary_metrics(labels_for(rows), predictions)


def train_method(args, method, base, splits, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    folder = args.output / method
    folder.mkdir()
    config = AutoConfig.from_pretrained(base)
    if not 1 <= args.layers <= config.num_hidden_layers:
        raise ValueError(f"{base} 支持 1 到 {config.num_hidden_layers} 层")
    config.num_hidden_layers = args.layers
    tokenizer = AutoTokenizer.from_pretrained(base)
    tokenizer.padding_side = "right"
    tokenizer.save_pretrained(folder)
    max_length = 64 if method == "biencoder" else 128
    backbone = AutoModel.from_pretrained(base, config=config)
    model = ARCHITECTURES[method](backbone).to(device)
    groups = [{"params": model.backbone.parameters(), "lr": args.lr}]
    if method == "crossencoder":
        groups.append({"params": model.classifier.parameters(), "lr": 5 * args.lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    train_loader = make_loader(splits["train"], tokenizer, method, max_length, args.batch_size, device, shuffle=True)
    val_loader = make_loader(splits["validation"], tokenizer, method, max_length, args.batch_size, device)
    val_labels = labels_for(splits["validation"])
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    checkpoint = folder / "best.pt"
    best_f1, history, attempts, updates = -1.0, [], 0, 0
    start = perf_counter()
    print(f"{method}: {base}, {args.layers} layers, {len(train_loader)} steps/epoch", flush=True)

    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        model.train()
        total_loss = torch.zeros((), device=device)
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(inputs)
                if method == "biencoder":
                    loss = F.cosine_embedding_loss(*outputs, labels * 2 - 1, margin=0.3)
                else:
                    loss = F.cross_entropy(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            attempts += 1
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                updates += 1
            total_loss += loss.detach() * labels.numel()
            if attempts % 100 == 0:
                print(f"{method} step {attempts}/{total_steps} loss={loss.item():.4f}", flush=True)

        epoch_loss = total_loss.item() / len(splits["train"])
        if not math.isfinite(epoch_loss):
            raise RuntimeError(f"{method} 第 {epoch} 轮损失异常")
        val_scores = score_pairs(model, val_loader, method, device)
        threshold = best_threshold(val_scores, val_labels) if method == "biencoder" else 0.5
        validation = binary_metrics(val_labels, val_scores >= threshold)
        if validation["f1_positive"] > best_f1:
            best_f1 = validation["f1_positive"]
            save_checkpoint(checkpoint, model, method, threshold, max_length, epoch, base)
        record = {"epoch": epoch, "loss": epoch_loss, "threshold": threshold, "validation": validation,
                  "optimizer_updates": updates, "seconds": perf_counter() - epoch_start}
        history.append(record)
        write_json(folder / "history.json", history)
        print(f"{method} epoch {epoch}: loss={epoch_loss:.4f}, "
              f"val_f1={best_f1:.4f} (best), threshold={threshold:.5f}, {record['seconds']:.1f}s", flush=True)

    train_seconds = perf_counter() - start
    del optimizer, scheduler, backbone, model
    model, saved = load_checkpoint(checkpoint, device)
    metrics = {}
    for split in ("validation", "test", "afqmc"):
        if split in splits:
            rows = splits[split]
            loader = make_loader(rows, tokenizer, method, max_length, args.batch_size, device)
            scores = score_pairs(model, loader, method, device)
            metrics[split] = evaluate_and_save(folder, split, rows, scores, saved["threshold"])
            print(f"{method} {split}: {metrics[split]}", flush=True)
    summary = {**saved, "layers": args.layers, "attempted_steps": attempts, "optimizer_updates": updates,
               "train_and_validation_seconds": train_seconds, "metrics": metrics}
    write_json(folder / "metrics.json", summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--base-model", default=str(LOCAL_BERT) if LOCAL_BERT.is_dir()
                        else "google-bert/bert-base-chinese")
    parser.add_argument("--bi-model", help="覆盖 BiEncoder 的基模，接受 Hugging Face ID 或本地目录")
    parser.add_argument("--cross-model", help="覆盖 CrossEncoder 的基模")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pair", nargs=2, metavar=("A", "B"), help="加载 outputs 权重预测两句话")
    args = parser.parse_args()
    if min(args.layers, args.epochs, args.batch_size) < 1 or not 0 < args.lr < math.inf:
        parser.error("层数、轮数、批大小和学习率必须为正")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if args.pair:
        row = {"sentence1": args.pair[0], "sentence2": args.pair[1], "label": 0}
        if not all(pair_key(row)):
            raise ValueError("句子不能为空")
        for method in dict.fromkeys(args.methods):
            folder = args.output / method
            model, saved = load_checkpoint(folder / "best.pt", device)
            tokenizer = AutoTokenizer.from_pretrained(folder)
            loader = make_loader([row], tokenizer, method, saved["max_length"], 1, device)
            score = float(score_pairs(model, loader, method, device)[0])
            print(json.dumps({"method": method, "score": score, "threshold": saved["threshold"],
                              "prediction": int(score >= saved["threshold"])}, ensure_ascii=False))
        return

    splits, report = prepare_data(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "data_report.json", report)
    run = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
           "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
           "models": {}}
    print(json.dumps({"data": report, "device": run["device"]}, ensure_ascii=False), flush=True)
    bases = {"biencoder": args.bi_model or args.base_model, "crossencoder": args.cross_model or args.base_model}
    for method in dict.fromkeys(args.methods):
        run["models"][method] = train_method(args, method, bases[method], splits, device)
        write_json(args.output / "results.json", run)


if __name__ == "__main__":
    main()
