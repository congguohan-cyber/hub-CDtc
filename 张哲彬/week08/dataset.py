import json
import pathlib

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

class CosineEmbeddingDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=40):
        """
        data_path: str，数据文件路径
        tokenizer: BertTokenizer，分词器
        max_length: int，最大序列长度
        """
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        record = self.data[idx]
        encoding1 = self.tokenizer(
            record["sentence1"],
            is_split_into_words=False,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        encoding2 = self.tokenizer(
            record["sentence2"],
            is_split_into_words=False,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        label = record["label"]
        if label not in (0, 1):
            raise ValueError(f"label 必须是 0 或 1，实际得到: {label!r}")
        label = 1.0 if label == 1 else -1.0

        token_type_ids1 = encoding1.get(
            "token_type_ids", torch.zeros_like(encoding1["input_ids"])
        )
        token_type_ids2 = encoding2.get(
            "token_type_ids", torch.zeros_like(encoding2["input_ids"])
        )

        return {
            "input_ids1": encoding1["input_ids"].squeeze(0),
            "attention_mask1": encoding1["attention_mask"].squeeze(0),
            "token_type_ids1": token_type_ids1.squeeze(0),
            "input_ids2": encoding2["input_ids"].squeeze(0),
            "attention_mask2": encoding2["attention_mask"].squeeze(0),
            "token_type_ids2": token_type_ids2.squeeze(0),
            "label": torch.tensor(label, dtype=torch.float),
        }

class CrossEncoderDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=80):
        """
        data_path: str，数据文件路径
        tokenizer: BertTokenizerFast，分词器
        max_length: int，拼接后 [CLS] a [SEP] b [SEP] 的总长度上限
        """
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = [json.loads(line) for line in f]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        record = self.data[idx]
        # 成对编码：tokenizer(text_a, text_b) 自动生成 [CLS] a [SEP] b [SEP]
        # 以及 token_type_ids（第一段 0，第二段 1）
        encoding = self.tokenizer(
            record["sentence1"],
            record["sentence2"],
            is_split_into_words=False,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )

        label = record["label"]
        if label not in (0, 1):
            raise ValueError(f"label 必须是 0 或 1，实际得到: {label!r}")

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        else:
            token_type_ids = token_type_ids.squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "label": torch.tensor(float(label), dtype=torch.float),
        }


_TEXT_MATCH_DATASETS = {
    "BiEncoder": CosineEmbeddingDataset,
    "CrossEncoder": CrossEncoderDataset,
}


def build_dataloaders(data_dir, dataset_name, tokenizer, model_type,
                      batch_size, max_length, num_workers=0, balance=True):
    """按模型类型构造 train/val DataLoader；训练集可选类别平衡重采样。

    data_dir: 数据集根目录（其下有 <dataset_name>/train.jsonl 与 validation.jsonl）
    model_type: 与 train.py 的 --modeltype 一致的 key
    balance: True 时用 WeightedRandomSampler 使每个 batch 正负接近 1:1
    返回:
        (train_loader, val_loader)
    """
    if model_type not in _TEXT_MATCH_DATASETS:
        raise ValueError(
            f"未知的 model_type: {model_type!r}，可选: {list(_TEXT_MATCH_DATASETS)}"
        )
    dataset_cls = _TEXT_MATCH_DATASETS[model_type]
    data_dir = pathlib.Path(data_dir)

    train_data = dataset_cls(
        data_dir / dataset_name / "train.jsonl", tokenizer, max_length=max_length
    )
    val_data = dataset_cls(
        data_dir / dataset_name / "validation.jsonl", tokenizer, max_length=max_length
    )

    if balance:
        train_labels = np.array([r["label"] for r in train_data.data], dtype=np.int64)
        class_count = np.bincount(train_labels, minlength=2).astype(np.float64)  # [n_neg, n_pos]
        class_weight = 1.0 / np.maximum(class_count, 1)
        sample_weight = class_weight[train_labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weight, dtype=torch.double),
            num_samples=len(train_data),
            replacement=True,
        )
        # 传了 sampler 就不能再传 shuffle=True
        train_loader = DataLoader(
            train_data, batch_size=batch_size, sampler=sampler, num_workers=num_workers
        )
        print(f"类别分布: 负={int(class_count[0])} 正={int(class_count[1])} "
              f"→ 已启用平衡采样")
    else:
        train_loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )

    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader