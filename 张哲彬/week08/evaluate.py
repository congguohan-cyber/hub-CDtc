import argparse
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from dataset import CosineEmbeddingDataset, CrossEncoderDataset
from model import build_model

ROOT_DIR = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT_DIR / "data"
BERT_PATH = ROOT_DIR.parent / "pretrain_models" / "bert-base-chinese"
CKPT_PATH = ROOT_DIR / "checkpoints"

@torch.no_grad()
def find_best_threshold(model, data_loader, device):
    model.eval()
    all_scores = []
    all_labels = []

    for batch in data_loader:
        input_ids1 = batch["input_ids1"].to(device)
        attention_mask1 = batch["attention_mask1"].to(device)
        token_type_ids1 = batch["token_type_ids1"].to(device)

        input_ids2 = batch["input_ids2"].to(device)
        attention_mask2 = batch["attention_mask2"].to(device)
        token_type_ids2 = batch["token_type_ids2"].to(device)

        label = batch["label"].to(device)

        embedding1 = model(input_ids1, attention_mask1, token_type_ids1)
        embedding2 = model(input_ids2, attention_mask2, token_type_ids2)
        similarity = F.cosine_similarity(embedding1, embedding2, dim=1)

        all_scores.append(similarity.cpu().numpy())
        all_labels.append(label.cpu().numpy())

    if not all_scores:
        return 0.0, 0.0

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_labels = labels[order] == 1

    # 阈值低于最小相似度时，所有样本都预测为相似。
    correct = int(sorted_labels.sum())
    best_correct = correct
    best_threshold = float(sorted_scores[0]) - 1e-6

    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1

        group_size = end - start
        positive_count = int(sorted_labels[start:end].sum())
        negative_count = group_size - positive_count

        # 阈值设为该组相似度后，该组样本会被预测为不相似。
        correct += negative_count - positive_count
        if correct > best_correct:
            best_correct = correct
            best_threshold = float(sorted_scores[start])

        start = end

    return best_threshold, best_correct / len(sorted_scores)

@torch.no_grad()
def evaluate_accuracy_biencoder(model, data_loader, device):
    """在给定数据集上按固定阈值计算准确率。

    判定规则与训练阶段一致：
        similarity > 0  ->  1  (相似)
        否则                    -> -1  (不相似)

    返回:
        float: 准确率, 范围 [0, 1]
    """
    model.eval()
    correct = 0
    total = 0

    for batch in data_loader:
        input_ids1 = batch["input_ids1"].to(device)
        attention_mask1 = batch["attention_mask1"].to(device)
        token_type_ids1 = batch["token_type_ids1"].to(device)

        input_ids2 = batch["input_ids2"].to(device)
        attention_mask2 = batch["attention_mask2"].to(device)
        token_type_ids2 = batch["token_type_ids2"].to(device)

        label = batch["label"].to(device)

        embedding1 = model(input_ids1, attention_mask1, token_type_ids1)
        embedding2 = model(input_ids2, attention_mask2, token_type_ids2)
        similarity = F.cosine_similarity(embedding1, embedding2, dim=1)

        pred = torch.where(similarity > 0, 1.0, -1.0)
        correct += (pred == label).sum().item()
        total += label.numel()

    if total == 0:
        return 0.0

    return correct / total


@torch.no_grad()
def evaluate_accuracy_crossencoder(model, data_loader, device):
    """CrossEncoder 准确率：logit > 0（等价于 sigmoid > 0.5）判为相似。

    标签为 0/1 的 float，与 BCEWithLogitsLoss 的训练口径一致。
    """
    model.eval()
    correct = 0
    total = 0

    for batch in data_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        label = batch["label"].to(device)

        logits = model(input_ids, attention_mask, token_type_ids)
        pred = (logits > 0).float()
        correct += (pred == label).sum().item()
        total += label.numel()

    if total == 0:
        return 0.0

    return correct / total


def main():
    parser = argparse.ArgumentParser(description="评估 BiEncoder 或 CrossEncoder")
    parser.add_argument(
        "--modeltype",
        default="CrossEncoder",
        choices=["BiEncoder", "CrossEncoder"],
        help="模型类型：BiEncoder 表示型，CrossEncoder 交互型",
    )
    parser.add_argument(
        "--dataset",
        default="afqmc",
        choices=["afqmc", "bq_corpus", "lcqmc"],
        help="验证集名称",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=80)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    tokenizer = BertTokenizerFast.from_pretrained(str(BERT_PATH))
    dataset_class = (
        CosineEmbeddingDataset
        if args.modeltype == "BiEncoder"
        else CrossEncoderDataset
    )
    validation_dataset = dataset_class(
        DATA_PATH / args.dataset / "validation.jsonl",
        tokenizer,
        max_length=args.max_length,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_model(
        bert_path=str(BERT_PATH),
        modeltype=args.modeltype,
    ).to(device)
    model_suffix = "be" if args.modeltype == "BiEncoder" else "ce"
    checkpoint_path = CKPT_PATH / f"best_BERT_{model_suffix}_{args.dataset}.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])

    evaluator = (
        evaluate_accuracy_biencoder
        if args.modeltype == "BiEncoder"
        else evaluate_accuracy_crossencoder
    )
    start_time = time.perf_counter()
    accuracy = evaluator(model, validation_loader, device)
    elapsed = time.perf_counter() - start_time

    print(
        f"模型类型：{args.modeltype} | "
        f"验证集：{args.dataset} | "
        f"样本数量：{len(validation_dataset)} | "
        f"准确率：{accuracy:.2%} | "
        f"耗时：{elapsed:.2f} 秒"
    )

if __name__ == "__main__":
    main()