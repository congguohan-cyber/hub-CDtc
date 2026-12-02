import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parent


def read_jsonl(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


class PairDataset(Dataset):
    def __init__(self, rows, tokenizer, mode, max_length):
        self.rows = rows
        self.tokenizer = tokenizer
        self.mode = mode
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.mode == "bi":
            a = self.tokenizer(row["sentence1"], max_length=self.max_length,
                               truncation=True, padding="max_length", return_tensors="pt")
            b = self.tokenizer(row["sentence2"], max_length=self.max_length,
                               truncation=True, padding="max_length", return_tensors="pt")
            return {"a_ids": a["input_ids"][0], "a_mask": a["attention_mask"][0],
                    "b_ids": b["input_ids"][0], "b_mask": b["attention_mask"][0],
                    "label": torch.tensor(row["label"])}

        pair = self.tokenizer(row["sentence1"], row["sentence2"],
                              max_length=self.max_length, truncation=True,
                              padding="max_length", return_tensors="pt")
        return {"ids": pair["input_ids"][0], "mask": pair["attention_mask"][0],
                "label": torch.tensor(row["label"])}


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class BiEncoder(nn.Module):
    def __init__(self, model_path, layers):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path, num_hidden_layers=layers)

    def encode(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask, return_dict=False)[0]
        return F.normalize(mean_pool(hidden, mask), dim=-1)

    def forward(self, batch):
        return self.encode(batch["a_ids"], batch["a_mask"]), self.encode(batch["b_ids"], batch["b_mask"])


class CrossEncoder(nn.Module):
    def __init__(self, model_path, layers):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path, num_hidden_layers=layers)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, batch):
        hidden = self.encoder(input_ids=batch["ids"], attention_mask=batch["mask"], return_dict=False)[0]
        return self.classifier(hidden[:, 0])


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def evaluate_bi(model, loader, device):
    model.eval()
    scores, labels = [], []
    for batch in loader:
        batch = move(batch, device)
        a, b = model(batch)
        scores.extend(F.cosine_similarity(a, b).cpu().tolist())
        labels.extend(batch["label"].cpu().tolist())
    best = {"f1": -1.0}
    for threshold in np.linspace(-1, 1, 201):
        pred = [int(score >= threshold) for score in scores]
        f1 = f1_score(labels, pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(threshold), "accuracy": accuracy_score(labels, pred), "f1": f1}
    return best


@torch.no_grad()
def evaluate_cross(model, loader, device):
    model.eval()
    pred, labels = [], []
    for batch in loader:
        batch = move(batch, device)
        pred.extend(model(batch).argmax(-1).cpu().tolist())
        labels.extend(batch["label"].cpu().tolist())
    return {"accuracy": accuracy_score(labels, pred), "f1": f1_score(labels, pred, zero_division=0)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bi", "cross"], required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_limit", type=int, default=2000)
    parser.add_argument("--val_limit", type=int, default=500)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=64)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, mode={args.mode}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    train_rows = read_jsonl(ROOT / "data" / "train.jsonl", args.train_limit)
    val_rows = read_jsonl(ROOT / "data" / "validation.jsonl", args.val_limit)
    train_set = PairDataset(train_rows, tokenizer, args.mode, args.max_length)
    val_set = PairDataset(val_rows, tokenizer, args.mode, args.max_length)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model = (BiEncoder(args.model_path, args.layers) if args.mode == "bi"
             else CrossEncoder(args.model_path, args.layers)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    start = time.time()
    losses = []

    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            batch = move(batch, device)
            optimizer.zero_grad()
            if args.mode == "bi":
                a, b = model(batch)
                target = batch["label"].float() * 2 - 1
                loss = F.cosine_embedding_loss(a, b, target, margin=0.3)
            else:
                loss = F.cross_entropy(model(batch), batch["label"])
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        losses.append(float(np.mean(epoch_losses)))
        print(f"epoch={epoch + 1}, loss={losses[-1]:.4f}")

    metrics = (evaluate_bi(model, val_loader, device) if args.mode == "bi"
               else evaluate_cross(model, val_loader, device))
    result = {"mode": args.mode, "dataset": "LCQMC", "base_model": "bert-base-chinese",
              "device": str(device), "train_samples": len(train_rows),
              "val_samples": len(val_rows), "epochs": args.epochs,
              "layers": args.layers, "loss": losses, "metrics": metrics,
              "elapsed_seconds": round(time.time() - start, 2)}
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / f"{args.mode}_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    torch.save(model.state_dict(), output_dir / f"{args.mode}_model.pt")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
