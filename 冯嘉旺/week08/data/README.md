# 文本匹配数据

各数据集使用 JSONL，每行字段为 `sentence1`、`sentence2`、`label`，其中 1 表示相似，0 表示不相似。

| LCQMC 文件 | 句对数 | 用途 |
|---|---:|---|
| `lcqmc/train_sample_30k.jsonl` | 30,000 | 默认训练集，正例 17,525 对 |
| `lcqmc/validation.jsonl` | 8,802 | 验证、选 checkpoint 和校准 BiEncoder 阈值 |
| `lcqmc/test.jsonl` | 12,500 | 带标签的独立测试集 |

LCQMC 来源为 [C-MTEB/LCQMC](https://huggingface.co/datasets/C-MTEB/LCQMC)。
