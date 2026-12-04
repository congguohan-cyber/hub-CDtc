import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
import transformers

class BiEncoderBERT(nn.Module):
    def __init__(self, bert_path, dropout=0.1, out_dim = 256):
        super().__init__()
        previous_verbosity = transformers.logging.get_verbosity()
        try:
            transformers.logging.set_verbosity_error()
            self.bert = BertModel.from_pretrained(bert_path)
        finally:
            transformers.logging.set_verbosity(previous_verbosity)
        hidden_size = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden_size, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        pooled = self.mean_pooling(outputs.last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        pooled = self.proj(pooled)
        return F.normalize(pooled, dim=-1)

    @staticmethod
    def mean_pooling(hidden_states, attention_mask):
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        summed = (hidden_states * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts

class CrossEncoderBERT(nn.Module):
    def __init__(self, bert_path, dropout=0.1):
        super().__init__()
        previous_verbosity = transformers.logging.get_verbosity()
        try:
            transformers.logging.set_verbosity_error()
            self.bert = BertModel.from_pretrained(bert_path)
        finally:
            transformers.logging.set_verbosity(previous_verbosity)
        hidden_size = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        cls_output = self.dropout(outputs.last_hidden_state[:, 0, :])
        logit = self.proj(cls_output).squeeze(-1)
        return logit

def build_model(bert_path, modeltype, dropout=0.1):
    if modeltype == "CrossEncoder":
        model = CrossEncoderBERT(bert_path, dropout=dropout)
    elif modeltype == "BiEncoder":
        model = BiEncoderBERT(bert_path, dropout=dropout)
    else:
        raise ValueError(f"未知的 model_type: {modeltype}")
    n_params = sum(p.numel() for p in model.parameters())
    info = f"模型参数总数: {n_params/1e6:.2f}M"
    print(info)
    return model