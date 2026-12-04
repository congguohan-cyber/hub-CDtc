# 数据来源与划分

这里的 JSONL 是 Week08 课程数据中对应文件的本地副本。字段为 `sentence1`、`sentence2`、`label`。标签 1 表示相似，0 表示不相似。

| 文件 | 原始条数 | 作业用途 |
|---|---:|---|
| `lcqmc/train_sample_30k.jsonl` | 30,000 | 训练池，默认分层取 2,048 条 |
| `lcqmc/validation.jsonl` | 8,802 | 默认分层取 800 条，用于选 checkpoint 和标定 BiEncoder 阈值 |
| `lcqmc/test.jsonl` | 12,500 | 默认分层取 2,000 条，域内测试 |
| `afqmc/validation.jsonl` | 4,316 | AFQMC 官方 test 无标签，用有标签的 validation 做跨域测试 |

先把两句的顺序忽略，并将连续空白归一。按 LCQMC test、AFQMC validation、LCQMC validation、LCQMC train 的顺序保留句对，避免相同的无序句对出现在多套数据中。每个 split 内只保留同标签重复组的首条，有标签冲突时移除整组。检查覆盖精确句对，单句重复、语义近重复仍可能存在。
