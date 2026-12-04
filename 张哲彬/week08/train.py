import torch
import torch.nn as nn
import torch.nn.functional as F
import pathlib
from transformers import BertTokenizerFast, get_cosine_schedule_with_warmup
from tqdm import tqdm
import argparse

from model import build_model
from dataset import build_dataloaders
from evaluate import evaluate_accuracy_biencoder, evaluate_accuracy_crossencoder

ROOT_DIR = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT_DIR / "data"
BERT_PATH = ROOT_DIR.parent / "pretrain_models" / "bert-base-chinese"
CKPT_PATH = ROOT_DIR / "checkpoints"

def parse_args():
    parser = argparse.ArgumentParser(description="BERT文本匹配训练")
    parser.add_argument("--modeltype",      default="CrossEncoder",type=str,
                            choices=["BiEncoder", "CrossEncoder"])
    parser.add_argument("--dataset",        default="afqmc",type=str,
                        choices=["afqmc", "bq_corpus", "lcqmc"])
    parser.add_argument("--balance",        action='store_true', 
                        help="开启平衡采样")
    parser.add_argument("--biencoder_loss", default="cosine", type=str,
                        choices=["cosine", "infonce"],
                        help="BiEncoder 损失函数；infonce 使用 batch 内负样本")
    parser.add_argument("--infonce_temperature", default=0.05, type=float,
                        help="InfoNCE 温度参数")
    parser.add_argument("--epochs",         default=10,   type=int)
    parser.add_argument("--batch_size",     default=128,  type=int)
    parser.add_argument("--max_length",     default=80, type=int)
    parser.add_argument("--lr",             default=2e-5, type=float,
                        help="BERT 层学习率")
    parser.add_argument("--dropout",        default=0.1,  type=float)
    parser.add_argument("--warmup_ratio",   default=0.1,  type=float,
                        help="warmup 步数占总步数的比例")
    return parser.parse_args()


class InBatchInfoNCELoss(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        if temperature <= 0:
            raise ValueError("InfoNCE temperature 必须大于 0")
        self.temperature = temperature

    def forward(self, embeddings1, embeddings2, labels):
        positive_indices = torch.nonzero(labels > 0, as_tuple=True)[0]
        if positive_indices.numel() == 0 or embeddings1.size(0) < 2:
            return (embeddings1.sum() + embeddings2.sum()) * 0.0

        logits_1_to_2 = (
            embeddings1[positive_indices] @ embeddings2.T
        ) / self.temperature
        logits_2_to_1 = (
            embeddings2[positive_indices] @ embeddings1.T
        ) / self.temperature
        targets = positive_indices

        return (
            F.cross_entropy(logits_1_to_2, targets)
            + F.cross_entropy(logits_2_to_1, targets)
        ) / 2


def train_one_epoch_biencoder(model, train_loader, optimizer, scheduler, criterion,
                              device, epoch, epochs):
    model.train()
    progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}",
                    unit="batch", dynamic_ncols=True)
    correct = 0
    total = 0
    total_loss = 0.0
    loss_weight_total = 0
    positive_loss_sum = 0.0
    positive_count = 0
    negative_loss_sum = 0.0
    negative_count = 0

    for batch in progress:
        input_ids1 = batch["input_ids1"].to(device)
        attention_mask1 = batch["attention_mask1"].to(device)
        token_type_ids1 = batch["token_type_ids1"].to(device)
        input_ids2 = batch["input_ids2"].to(device)
        attention_mask2 = batch["attention_mask2"].to(device)
        token_type_ids2 = batch["token_type_ids2"].to(device)
        label = batch["label"].to(device)

        optimizer.zero_grad()
        logits1 = model(input_ids1, attention_mask1, token_type_ids1)
        logits2 = model(input_ids2, attention_mask2, token_type_ids2)

        similarity = nn.functional.cosine_similarity(logits1, logits2, dim=1)
        pred = torch.where(similarity > 0, 1.0, -1.0)

        correct += (pred == label).sum().item()
        total += label.size(0)

        # 正负样本分别统计损失
        positive = label > 0
        negative = label < 0
        batch_positive_count = int(positive.sum().item())
        positive_loss_sum += (1 - similarity[positive]).sum().item()
        positive_count += batch_positive_count
        negative_loss_sum += similarity[negative].clamp_min(0).sum().item()
        negative_count += negative.sum().item()

        loss = criterion(logits1, logits2, label)
        loss.backward()
        loss_weight = (
            batch_positive_count
            if isinstance(criterion, InBatchInfoNCELoss)
            else label.size(0)
        )
        if loss_weight > 0 and (
            not isinstance(criterion, InBatchInfoNCELoss)
            or label.size(0) > 1
        ):
            optimizer.step()
        scheduler.step()

        total_loss += loss.item() * loss_weight
        loss_weight_total += loss_weight
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100 * correct / total:.2f}%",
        )

    return {
        "loss": total_loss / max(loss_weight_total, 1),
        "acc": correct / total,
        "pos_loss": positive_loss_sum / max(positive_count, 1),
        "neg_loss": negative_loss_sum / max(negative_count, 1),
    }


def train_one_epoch_crossencoder(model, train_loader, optimizer, scheduler, criterion,
                                 device, epoch, epochs):
    model.train()
    progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}",
                    unit="batch", dynamic_ncols=True)
    correct = 0
    total = 0
    total_loss = 0.0
    positive_loss_sum = 0.0
    positive_count = 0
    negative_loss_sum = 0.0
    negative_count = 0

    for batch in progress:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        label = batch["label"].to(device)          # 0/1 float

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask, token_type_ids)
        loss = criterion(logits, label)            # BCEWithLogitsLoss

        with torch.no_grad():
            pred = (logits > 0).float()
            correct += (pred == label).sum().item()
            total += label.numel()

            positive = label > 0.5
            negative = ~positive
            if positive.any():
                positive_loss_sum += nn.functional.binary_cross_entropy_with_logits(
                    logits[positive], label[positive], reduction="sum").item()
                positive_count += int(positive.sum())
            if negative.any():
                negative_loss_sum += nn.functional.binary_cross_entropy_with_logits(
                    logits[negative], label[negative], reduction="sum").item()
                negative_count += int(negative.sum())

        loss.backward()
        optimizer.step()
        scheduler.step()

        total_loss += loss.item() * label.size(0)
        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100 * correct / total:.2f}%",
        )

    return {
        "loss": total_loss / total,
        "acc": correct / total,
        "pos_loss": positive_loss_sum / max(positive_count, 1),
        "neg_loss": negative_loss_sum / max(negative_count, 1),
    }


def main():
    args = parse_args()

    if args.modeltype != "BiEncoder" and args.biencoder_loss != "cosine":
        raise ValueError("--biencoder_loss infonce 仅支持 BiEncoder")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    tokenizer = BertTokenizerFast.from_pretrained(str(BERT_PATH))

    train_loader, val_loader = build_dataloaders(
        DATA_PATH,
        args.dataset,
        tokenizer,
        model_type=args.modeltype,
        batch_size=args.batch_size,
        max_length=args.max_length,
        balance=args.balance
    )

    model = build_model(
        bert_path=str(BERT_PATH),
        modeltype=args.modeltype,
        dropout=args.dropout,        
    ).to(device)

    if args.modeltype == "BiEncoder":
        if args.biencoder_loss == "infonce":
            criterion = InBatchInfoNCELoss(args.infonce_temperature)
            ckpt_loss_suffix = (
                f"_infonce_t{args.infonce_temperature:g}"
            )
        else:
            criterion = nn.CosineEmbeddingLoss()
            ckpt_loss_suffix = ""
        train_one_epoch = train_one_epoch_biencoder
        evaluate = evaluate_accuracy_biencoder
        ckpt_path = CKPT_PATH / (
            f"best_BERT_be{ckpt_loss_suffix}_{args.dataset}.pt"
        )
    elif args.modeltype == "CrossEncoder":
        criterion = nn.BCEWithLogitsLoss()
        train_one_epoch = train_one_epoch_crossencoder
        evaluate = evaluate_accuracy_crossencoder
        ckpt_path = CKPT_PATH / f"best_BERT_ce_{args.dataset}.pt"
    else:
        raise ValueError(f"未知的 modeltype: {args.modeltype}")

    if args.modeltype == "BiEncoder":
        print(f"BiEncoder loss: {args.biencoder_loss}")
        if args.biencoder_loss == "infonce":
            print(f"InfoNCE temperature: {args.infonce_temperature}")

    bert_params, head_params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (bert_params if "bert." in name else head_params).append(p)
    optimizer = torch.optim.AdamW([
        {"params": bert_params, "lr": args.lr},          # 2e-5
        {"params": head_params, "lr": args.lr * 20},     # 4e-4（proj + 其他新层）
    ], weight_decay=0.01)
    
    # warmup
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        stats = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion,
            device, epoch, args.epochs,
        )
        val_acc = evaluate(model, val_loader, device)

        print(f"Epoch {epoch}/{args.epochs} | "
            f"pos_loss={stats['pos_loss']:.4f} neg_loss={stats['neg_loss']:.4f} | "
            f"train_loss={stats['loss']:.4f} train_acc={stats['acc']:.4f} | "
            f"val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            pathlib.Path(CKPT_PATH).mkdir(parents=True, exist_ok=True)
            torch.save({
                "epoch":           epoch,
                "state_dict":      model.state_dict(),
                "val_acc":          val_acc,
                "args":            vars(args),
            }, ckpt_path)
            print(f"  ✓ 新最优模型已保存 → {ckpt_path}  (val_acc={val_acc:.4f})")


if __name__ == "__main__":
    main()