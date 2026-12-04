"""CrossEncoder 批量精排；只重排候选，不改变召回集合。"""

from pathlib import Path

import numpy as np

from common.vector_index import file_sha256


def rerank_hits(hits, cross_scores, threshold=None):
    scores = np.asarray(cross_scores, dtype=np.float32)
    if scores.shape != (len(hits),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Cross 分数必须与候选一一对应，且为 0 到 1 的有限数值")
    if len({hit["id"] for hit in hits}) != len(hits):
        raise ValueError("候选文档 ID 重复")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("Cross 阈值必须在 0 到 1 之间")
    order = np.argsort(-scores, kind="stable")  # 同分时保留 Bi 顺序
    result = []
    for i in order:
        if threshold is not None and scores[i] < threshold:
            continue
        hit = hits[int(i)]
        result.append({"id": hit["id"], "text": hit["text"],
                       "bi_rank": hit["rank"], "bi_score": hit["score"],
                       "cross_score": float(scores[i]), "rank": len(result) + 1})
    return result


class CrossEncoderReranker:
    def __init__(self, checkpoint, bert_path=None, device="auto"):
        import torch
        from transformers import BertTokenizer
        from common.device import select_device
        from common.model import build_crossencoder
        from common.model_paths import resolve_model_path

        self.torch = torch
        self.device = select_device(device)
        path = Path(checkpoint).resolve()
        checkpoint_hash = file_sha256(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        saved = ckpt.get("args", {})
        stored_path = Path(saved.get("bert_path", ""))
        directory = Path(bert_path) if bert_path else (
            stored_path if (stored_path / "config.json").is_file() else resolve_model_path())
        directory = directory.resolve()
        self.max_length = int(saved.get("max_length", 128))
        self.tokenizer = BertTokenizer.from_pretrained(str(directory), local_files_only=True)
        self.model = build_crossencoder(str(directory), num_hidden_layers=saved.get("num_hidden_layers"))
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.metadata = {
            "checkpoint_path": str(path), "checkpoint_sha256": checkpoint_hash,
            "bert_path": str(directory), "epoch": ckpt.get("epoch"),
            "num_hidden_layers": self.model.bert.config.num_hidden_layers,
            "max_length": self.max_length, "class_weighting": ckpt.get("class_weighting"),
            "score": "softmax(logits)[1]; similarity-class score, not calibrated relevance probability",
            "config_sha256": file_sha256(directory / "config.json"),
            "tokenizer_files": {name: file_sha256(directory / name)
                                for name in ("vocab.txt", "tokenizer_config.json", "special_tokens_map.json")
                                if (directory / name).is_file()},
        }

    def score_pairs(self, pairs, batch_size=64, show_progress=False):
        if batch_size < 1:
            raise ValueError("batch_size 必须大于 0")
        if not pairs:
            return np.empty(0, dtype=np.float32)
        chunks = []
        self.model.eval()
        with self.torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                texts_a, texts_b = zip(*pairs[start:start + batch_size])
                tokens = self.tokenizer(list(texts_a), list(texts_b), max_length=self.max_length,
                                        truncation=True, padding=True, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in tokens.items()
                          if key in ("input_ids", "attention_mask", "token_type_ids")}
                scores = self.torch.softmax(self.model(**inputs), dim=-1)[:, 1]
                chunks.append(scores.to(device="cpu", dtype=self.torch.float32).numpy())
                done = min(start + batch_size, len(pairs))
                if show_progress and ((start // batch_size + 1) % 100 == 0 or done == len(pairs)):
                    print(f"Cross 已评分 {done:,}/{len(pairs):,} 个句对", flush=True)
        result = np.concatenate(chunks)
        if not np.isfinite(result).all():
            raise ValueError("Cross 输出包含非有限数值")
        return result
