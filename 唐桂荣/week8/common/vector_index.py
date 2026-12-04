"""可持久化的精确余弦索引及 BiEncoder 批量编码器。"""

import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_documents(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("问题库不能为空")
    if any(not isinstance(r.get("id"), str) or not r["id"]
           or not isinstance(r.get("text"), str) or not r["text"].strip() for r in rows):
        raise ValueError("每条问题必须具有非空字符串 id、text")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("问题库存在重复 ID")
    return rows


def unit_vectors(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("向量必须是有限数值的二维矩阵")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("不能索引或查询零向量")
    return np.ascontiguousarray(values / norms, dtype=np.float32)


class BiEncoderTextEncoder:
    """读取 checkpoint 的结构与长度参数，使用同一模型编码问题和查询。"""

    def __init__(self, ckpt_path, bert_path=None, device="auto"):
        import torch
        from transformers import BertTokenizer
        from common.device import select_device
        from common.model import build_biencoder
        from common.model_paths import resolve_model_path

        self.torch = torch
        self.device = select_device(device)
        self.ckpt_path = Path(ckpt_path).resolve()
        checkpoint_hash = file_sha256(self.ckpt_path)
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        saved = ckpt.get("args", {})
        saved_path = Path(saved.get("bert_path", ""))
        directory = Path(bert_path) if bert_path else (
            saved_path if saved_path.is_dir() and (saved_path / "config.json").exists()
            else resolve_model_path()
        )
        directory = directory.resolve()
        self.max_length = int(saved.get("max_length", 64))
        self.tokenizer = BertTokenizer.from_pretrained(str(directory), local_files_only=True)
        self.model = build_biencoder(
            str(directory), pool=saved.get("pool", "mean"),
            num_hidden_layers=saved.get("num_hidden_layers"),
        )
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.dimension = self.model.bert.config.hidden_size
        self.metadata = {
            "checkpoint_path": str(self.ckpt_path), "checkpoint_sha256": checkpoint_hash,
            "epoch": ckpt.get("epoch"), "class_weighting": ckpt.get("class_weighting"),
            "bert_path": str(directory), "pool": self.model.pool,
            "num_hidden_layers": self.model.bert.config.num_hidden_layers,
            "max_length": self.max_length, "dimension": self.dimension,
            "config_sha256": file_sha256(directory / "config.json"),
            "tokenizer_files": {name: file_sha256(directory / name)
                                for name in ("vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
                                if (directory / name).is_file()},
        }

    def encode(self, texts, batch_size=32, show_progress=False):
        if batch_size < 1:
            raise ValueError("batch_size 必须大于 0")
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        chunks = []
        self.model.eval()
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    list(texts[start:start + batch_size]), max_length=self.max_length,
                    truncation=True, padding=True, return_tensors="pt",
                )
                batch = {key: value.to(self.device) for key, value in batch.items()
                         if key in ("input_ids", "attention_mask", "token_type_ids")}
                vectors = self.model.encode(**batch).to(device="cpu", dtype=self.torch.float32).numpy()
                chunks.append(unit_vectors(vectors))
                done = min(start + batch_size, len(texts))
                if show_progress and ((start // batch_size + 1) % 20 == 0 or done == len(texts)):
                    print(f"已编码 {done:,}/{len(texts):,} 条问题", flush=True)
        return np.concatenate(chunks, axis=0)

    def check_matches(self, expected):
        for key in ("checkpoint_sha256", "pool", "num_hidden_layers", "max_length", "dimension",
                    "config_sha256", "tokenizer_files"):
            if self.metadata[key] != expected.get(key):
                raise ValueError(f"查询编码器与索引的 {key} 不一致，需要使用原模型或重建索引")


class CosineVectorIndex:
    """单位向量内积的精确检索；保存向量矩阵、文本映射和版本元数据。"""

    def __init__(self, vectors, documents, metadata=None):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.documents = documents
        self.metadata = metadata or {}
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(documents) or not len(documents):
            raise ValueError("向量行数与非空问题库不匹配")
        if self.vectors.shape[1] < 1 or not np.isfinite(self.vectors).all():
            raise ValueError("向量维度或数值无效")
        if not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-4):
            raise ValueError("余弦索引要求每条文档向量已 L2 归一化")
        self.id_to_row = {row["id"]: i for i, row in enumerate(documents)}
        if len(self.id_to_row) != len(documents):
            raise ValueError("问题 ID 重复")

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors, allow_pickle=False)
        with (directory / "documents.jsonl").open("w", encoding="utf-8") as fh:
            for row in self.documents:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.metadata.update({
            "schema_version": 1, "backend": "numpy_exact_inner_product", "metric": "cosine",
            "dtype": "float32", "normalized": True, "n_documents": len(self.documents),
            "dimension": self.vectors.shape[1],
            "vectors_sha256": file_sha256(directory / "vectors.npy"),
            "documents_sha256": file_sha256(directory / "documents.jsonl"),
        })
        (directory / "metadata.json").write_text(json.dumps(self.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema_version") != 1 or metadata.get("metric") != "cosine":
            raise ValueError("不支持的索引版本或度量")
        for filename, key in (("vectors.npy", "vectors_sha256"), ("documents.jsonl", "documents_sha256")):
            if file_sha256(directory / filename) != metadata.get(key):
                raise ValueError(f"索引文件 {filename} 校验失败，不能混用不同版本产物")
        vectors = np.load(directory / "vectors.npy", allow_pickle=False)
        documents = read_documents(directory / "documents.jsonl")
        if vectors.shape != (metadata["n_documents"], metadata["dimension"]) or vectors.dtype != np.float32:
            raise ValueError("向量文件与索引元数据不一致")
        return cls(vectors, documents, metadata)

    def search(self, query_vector, k=100, exclude_doc_ids=()):
        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.shape != (self.vectors.shape[1],):
            raise ValueError("查询向量维度与索引不一致")
        if k < 1:
            raise ValueError("k 必须大于 0")
        query = unit_vectors(vector[None, :])[0]
        keep = np.ones(len(self.documents), dtype=bool)
        for doc_id in exclude_doc_ids:
            if doc_id not in self.id_to_row:
                raise ValueError(f"待排除 ID 不在索引中：{doc_id}")
            keep[self.id_to_row[doc_id]] = False
        rows = np.flatnonzero(keep)
        scores = self.vectors[rows] @ query
        selected = np.argsort(-scores, kind="stable")[:k]
        return [{"id": self.documents[int(rows[i])]["id"],
                 "text": self.documents[int(rows[i])]["text"],
                 "score": float(np.clip(scores[i], -1, 1)), "rank": rank}
                for rank, i in enumerate(selected, 1)]
