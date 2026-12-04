# 文本匹配模型对比总结（BiEncoder vs CrossEncoder）

> Week8 作业补充实验：更换数据集，练习训练 BiEncoder 与 CrossEncoder，并做多域对比。
> 生成时间：2026-12-03

---

## 1. 实验目标

在原有 AFQMC（金融域）基础上，新增两个数据集练手，验证「表示型（BiEncoder）」与「交互型（CrossEncoder）」两类文本匹配模型的差异：

- **BiEncoder（Sentence-BERT 架构）**：两句话独立编码为句向量，用余弦相似度判断相似度，需在验证集上搜索分类阈值；句向量可预计算，适合大规模检索（如 RAG Recall）。
- **CrossEncoder**：`[CLS] s1 [SEP] s2 [SEP]` 拼接后让两句话在 BERT 每一层充分交互，`[CLS]` 接分类头；表达能力强但不能预计算，适合精排 / 重排序。

## 2. 实验设置

| 项目 | 配置 |
|---|---|
| 基模 | `chinese-roberta-wwm-ext`（12 层 / hidden 768），训练时限制 `num_hidden_layers=4` 加速 |
| 数据集 | **LCQMC**（通用口语域，训练采样 30k）、**BQ Corpus**（银行金融域，训练采样 10k） |
| 训练环境 | `c:\workplace\python_test\deepLeaning\.venv`（Python 3.12.10，torch 2.12.1+cu130，transformers 5.15.1） |
| 硬件 | NVIDIA GeForce RTX 4060 Laptop GPU（8GB） |
| 通用超参 | epochs=3，batch_size=32，lr=2e-5（BERT 层）/ head_lr_mult=5.0，warmup_ratio=0.1，seed=42 |
| 词元长度 | BiEncoder `max_length=64`，CrossEncoder `max_length=128` |
| 损失函数 | BiEncoder：CosineEmbeddingLoss（margin=0.3）/ TripletLoss；CrossEncoder：CrossEntropyLoss |
| 评估 | 验证集 Acc / F1(weighted) / F1(正例) / AUC（BiEncoder 阈值在 val 上按 weighted F1 搜优） |

## 3. 结果对比

### LCQMC（通用口语域，验证集 n=8802）

| 方法 | Acc | F1(weighted) | F1(正例) | AUC | 阈值 |
|---|---|---|---|---|---|
| BiEncoder-cosine | 0.7614 | 0.7613 | 0.7660 | 0.8364 | 0.89 |
| BiEncoder-triplet | 0.7196 | 0.7196 | 0.7179 | 0.8047 | 0.90 |
| **CrossEncoder** | **0.8055** | **0.8049** | **0.8161** | — | argmax |

### BQ Corpus（银行金融域，验证集 n=8620）

| 方法 | Acc | F1(weighted) | F1(正例) | AUC | 阈值 |
|---|---|---|---|---|---|
| **BiEncoder-cosine** | **0.7722** | **0.7717** | **0.7822** | 0.8452 | 0.66 |
| BiEncoder-triplet | 0.7519 | 0.7512 | 0.7646 | 0.8279 | 0.65 |
| CrossEncoder | 0.7658 | 0.7654 | 0.7750 | — | argmax |

### 训练耗时与显存（参考）

| 方法 | LCQMC 训练耗时 | BQ 训练耗时 | 峰值显存 |
|---|---|---|---|
| BiEncoder-cosine | 434.8s | 174.1s | ~1404 MB |
| BiEncoder-triplet | 365.9s | 135.9s | ~1815 MB |
| CrossEncoder | 486.0s | 167.7s | ~1448 MB |

## 4. 结论

1. **CrossEncoder 精度普遍优于 BiEncoder**，符合预期：两句话逐层交互（跨句 Self-Attention）表达能力更强。
   - LCQMC 上优势明显（0.8055 vs 0.7614，+4.4 个点）。
   - BQ 上差距很小甚至反超（0.7658 vs 0.7722）：BQ 句子更短、模板化更强，"银行金融"句式高度相似，独立编码已能较好区分。
2. **BiEncoder 内 cosine 稳定优于 triplet**：triplet 使用离线随机负样本，负样本质量不高，收敛水平偏低；cosine 直接对相似度建模更稳。
3. **相似度阈值随域漂移显著**：LCQMC 最优阈值 ≈ 0.89–0.90，BQ ≈ 0.65–0.66。说明 BiEncoder 输出的余弦分布依赖数据域，实际部署时**必须按域重新校准阈值**；而 CrossEncoder 用 argmax 无需阈值，是其工程上的便利之处。
4. **精度与效率的权衡**：BiEncoder 可预计算句向量、支持向量检索，适合海量召回；CrossEncoder 精度更高但需对每个句对前向一次，只适合候选集较小的精排。

## 5. 产物清单

- Checkpoint：`code/outputs/checkpoints/` 下 6 个 `*_best.pt`
  - `biencoder_cosine_lcqmc_roberta_best.pt`、`biencoder_triplet_lcqmc_roberta_best.pt`、`crossencoder_lcqmc_roberta_best.pt`
  - `biencoder_cosine_bq_roberta_best.pt`、`biencoder_triplet_bq_roberta_best.pt`、`crossencoder_bq_roberta_best.pt`
- 日志：`code/outputs/logs/` 下每个方法各 3 份
  - `<method>_train.json`（每 epoch 指标 + 总结）
  - `<method>_steps.jsonl`（每 50 步一行，画 loss 曲线）
  - `<method>_console.log`（屏幕输出）
  - `<method>_eval.json`（验证集评估结果）

## 6. 复现命令（在 `code/` 目录下）

```powershell
$py = "c:\workplace\python_test\deepLeaning\.venv\Scripts\python.exe"
$BERT = "C:\workplace\python_test\deepLeaning\week6作业\code\pretrain_models\chinese-roberta-wwm-ext"

# BiEncoder-cosine
& $py biencoder/train.py --loss cosine  --data_dir data/lcqmc    --train_file train_sample_30k.jsonl --bert_path $BERT --tag lcqmc_roberta --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50
# BiEncoder-triplet
& $py biencoder/train.py --loss triplet --data_dir data/lcqmc    --train_file train_sample_30k.jsonl --bert_path $BERT --tag lcqmc_roberta --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50
# CrossEncoder
& $py crossencoder/train.py           --data_dir data/lcqmc    --train_file train_sample_30k.jsonl --bert_path $BERT --tag lcqmc_roberta --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50

# BQ 同理，把 --data_dir 换成 data/bq_corpus、--train_file 换成 train_sample_10k.jsonl、--tag 换成 bq_roberta
```

## 7. 附：训练中途随机崩溃的修复

**现象**：训练进行到几百步后随机崩溃，Windows 上表现为 `0xC0000005`（访问冲突）或 `0xC000001D`（非法指令），`python.exe` 在 `python312.dll` 中异常退出。

**根因**：HuggingFace tokenizer 的 Rust 并行线程与 PyTorch/CUDA 冲突（用随机张量绕过 tokenizer 跑 1500 步完全正常，据此定位到数据管线）。

**修复**：在脚本导入阶段关闭 tokenizer 并行线程：

```python
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
```

已固化进 `biencoder/train.py`、`crossencoder/train.py`、`biencoder/evaluate.py`、`crossencoder/evaluate.py`。
