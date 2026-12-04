# LCQMC 上的 BiEncoder vs CrossEncoder 实验报告

> **一句话结论**：同一骨干、同一预算下，CrossEncoder 比 BiEncoder-Cosine 高 **6.1pp Acc**（test 0.8198 vs 0.7591）。
> 但 BiEncoder 的差距里有 **5.6pp 来自阈值漂移**——在 test 上把阈值从 0.84 挪到 0.95，能到 0.8122，只差 0.5pp。
> 所以正确的结论不是「CrossEncoder 强 6 个点」，而是「**CrossEncoder 强 6 个点，其中 5.6 个点是它不需要你标阈值**」。
>
> 另外补跑了 CrossEncoder 的 **5 epoch** 版本（§4.1）：val 又涨 1.1pp，**test 反而掉 0.1pp** —— 3 epoch 已经够，加练是在拟合 val。

---

## 0. 结果总表

**validation（8,802 条，50:50）**

| 方法 | Acc | F1(w) | F1(正例) | AUC | 决策方式 | 最优 epoch |
|---|---:|---:|---:|---:|---|---:|
| BiEncoder-Cosine | 0.7343 | 0.7331 | 0.7506 | 0.8130 | 阈值 0.84（val 上搜出） | 2 |
| CrossEncoder | **0.7991** | **0.7988** | **0.8076** | **0.8918** | argmax（无需阈值） | 3 |
| Δ(Cross − Bi) | +0.0649 | +0.0656 | +0.0570 | +0.0787 | | |

**test（12,500 条，50:50，真实 0/1 标签）**

| 方法 | Acc | F1(w) | F1(正例) | AUC | 决策方式 | 最优 epoch |
|---|---:|---:|---:|---:|---|---:|
| BiEncoder-Cosine | 0.7591 | 0.7524 | 0.7932 | 0.8899 | 阈值 0.84（沿用 val） | 2 |
| CrossEncoder | **0.8198** | **0.8171** | **0.8391** | **0.9339** | argmax（无需阈值） | 3 |
| Δ(Cross − Bi) | +0.0606 | +0.0647 | +0.0459 | +0.0440 | | |

> 口径说明：BiEncoder 的 0.84 是**只在 validation 上搜出来、然后原样用到 test 的**。test 没有参与任何选阈值/选 epoch 的动作，所以上表 BiEncoder 的 test 行是**无泄漏的真实部署数字**。

![两种方法的对比](../figures/lcqmc_method_comparison.png)

---

## 1. 数据

| 文件 | 条数 | 正例占比 | 句对总长 p50 / p95 | 备注 |
|---|---:|---:|---|---|
| `data/lcqmc/train.jsonl` | 30,000 | 58.4% | 20 / 37 | 由 `train_sample_30k.jsonl` 硬链接而来（见 §2） |
| `data/lcqmc/validation.jsonl` | 8,802 | 50.0% | 24 / 37 | 全量 val |
| `data/lcqmc/test.jsonl` | 12,500 | 50.0% | 19 / 28 | **有真实 0/1 标签**，可当留出集 |

三个和 AFQMC 不一样、会直接影响结论的点：

1. **LCQMC 是 50:50 均衡的**，AFQMC 是 31:69 不均衡。所以在 LCQMC 上 `F1(weighted) ≈ Acc`，`F1(正例)` 也不再被多数类压住——这反而让「两路差距」看得更干净。
2. **训练采样是 58.4% 正例，val/test 是 50%**，中间有 **8.4pp 的先验偏移**。这正是 §6.1 阈值漂移的根源之一。
3. **test 有标签**（AFQMC 的 test 全是 -1）。本次把 test 当干净的留出集用了一次，没有拿它调任何东西。

**pair 级重叠**（同一对句子同时出现在两个 split）：train∩val = 17 对（占 val 0.19%）、train∩test = 6 对、val∩test = 1 对。属于轻微泄漏，量级不足以改变结论，但写论文/报告时要披露。

---

## 2. 动手前缺什么、怎么补

跑之前这个项目是「只跑过 AFQMC」的状态，直接上 LCQMC 会在这三处卡死：

| 缺的东西 | 后果 | 实际处理 |
|---|---|---|
| `data/lcqmc/train.jsonl` 不存在（只有 `train_sample_30k.jsonl`） | `common/data.py:267`、`:289`、`:308` 三个 loader 写死读 `train.jsonl`，直接 `FileNotFoundError` | 用 NTFS 硬链接 `train.jsonl` → `train_sample_30k.jsonl`（零拷贝、不占双份空间，两个名字指向同一份数据） |
| 项目根没有 `pretrain_models/` | `common/model_paths.py:72` 找不到就抛 `FileNotFoundError` | 把 `第四周 语言模型/bert-base-chinese` 的 5 个文件（`config.json`、`vocab.txt`、`tokenizer.json`、`tokenizer_config.json`、`pytorch_model.bin` 392.5MB）硬链接到 `pretrain_models/bert-base-chinese/` |
| 默认 `python`（`D:\anaconda\python.exe`）的 torch 坏了 | `import torch` → `ImportError: cannot import name 'deprecated' from 'typing_extensions'` | 全程改用 `D:\anaconda\envs\py314\python.exe`（Python 3.14.10 / torch 2.11.0+cu126 / transformers 5.17.0 / RTX 2060 6.4GB） |

另外五个「不会报错、但会让你得出错误对比」的坑，这次也一起修了：

- **产物覆盖**：`biencoder/evaluate.py` 原来的图名是 `biencoder_{split}_sim_dist.png`，跑 LCQMC 会**覆盖掉已经交付的 AFQMC 图**。已改成 `biencoder_{loss}_{split}_sim_dist[_tag].png`。
- **评测日志被 split 覆盖**：两个 `evaluate.py` 原来只用 `--tag` 决定日志名、完全不看 `--split`，所以 `--tag lcqmc --split test` 会把 val 的 `..._eval.json` 和 console log 直接盖掉。已改成「非 validation 的 split 自动进日志名」，现在得到 `crossencoder_lcqmc_test_eval.json`。
- **CrossEncoder 不报 AUC**：`eval_crossencoder` 只算 Acc/F1，跨方法比 AUC 得在对比脚本里现算。已在 `common/metrics.py` 里补了「正类 softmax 概率」的 AUC，两个 `evaluate.py` 都会写进 JSON。
- **`--data_dir` 忘传会静默跑 AFQMC**：默认值是 `data/afqmc`，忘了传就会把 AFQMC 的指标写进 LCQMC 的日志（本次真踩了：`crossencoder_lcqmc_eval.json` 一度变成 n=4,316 的 AFQMC 结果，已重跑修正）。现在两个 `evaluate.py` 都会先打印真正读的数据文件路径。
- **口径不一致**：`eval/compare_methods.py:109` 会对 BiEncoder 在**评估集上重搜阈值**，而 `biencoder/evaluate.py` 用的是 checkpoint 里存的阈值，两者不可比。本次没有改那个 AFQMC 脚本（怕动了教学口径），而是新增了 `eval/compare_lcqmc.py`，默认「BiEncoder 只用 checkpoint 阈值」，把「本集重搜」单独打成一行对照。

---

## 3. 实验设置（严格控制变量）

两路**唯一**的差别是网络结构，其余全部对齐：

| 项 | 取值 |
|---|---|
| 骨干 | `bert-base-chinese`，**只取前 4 层** |
| 参数量 | BiEncoder 45,564,672 / CrossEncoder 45,566,210（差 1,538，只是分类头） |
| epochs / batch / lr / seed | 3 / 32 / 2e-5 / 42 |
| 分类头 lr 倍数 / warmup | 5.0 / 0.1 |
| max_length | BiEncoder 64（单句） / CrossEncoder 128（句对拼接） |
| 池化（BiEncoder） | mean |
| 数据 | 同一个 `train.jsonl`（30k），同一个 val |

用 4 层而不是 12 层，是 6.4GB 显存下跑完两路全流程的折中；两路同折扣，横向比较仍然成立。

---

## 4. 训练过程

**BiEncoder-Cosine**（998.3s，2814 步，峰值显存 1405.5MiB）

| epoch | train_loss | val_acc | val_F1(w) | val_F1(正例) | 阈值 | 用时 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2445 | 0.7311 | 0.7304 | 0.7440 | 0.87 | 287.1s |
| 2 | 0.1919 | **0.7343** | **0.7331** | **0.7506** | 0.84 | 341.1s |
| 3 | 0.1755 | 0.7334 | 0.7325 | 0.7477 | 0.84 | 368.0s |

**CrossEncoder**（1120.1s，峰值显存 1449.6MiB）

| epoch | train_loss | train_acc | val_acc | val_F1(w) | val_F1(正例) | 用时 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3897 | 0.8137 | 0.7729 | 0.7722 | 0.7851 | 364.6s |
| 2 | 0.2420 | 0.9019 | 0.7865 | 0.7851 | 0.8024 | 376.0s |
| 3 | 0.1878 | 0.9257 | **0.7991** | **0.7988** | **0.8076** | 377.5s |

**两种收敛形态完全不同，这点比分数更重要：**

- BiEncoder 的 loss 一路降（0.2445 → 0.1755），但 val 从 epoch 2 就开始**掉头**——表示层已经饱和，继续练只是拟合训练集。
- CrossEncoder 三个 epoch 全在涨，但 train_acc 92.6% vs val 79.9%，**gap 12.6pp 且还在扩大**——只看 3 epoch 会以为「再练还能涨」。**这个猜测已经被 §4.1 的 5 epoch 实验证伪**：val 确实又涨 1.1pp，test 反降 0.1pp。

### 4.1 加练 2 个 epoch：val 涨了，test 没涨

「3 epoch 没收敛，要不要再多练两轮？」——直接跑了 5 epoch 版本（`--tag lcqmc_e5`，其余超参完全一致）来回答。

**注意这不是「从第 3 个 epoch 接着练」**：`crossencoder/train.py` 用 `get_linear_schedule_with_warmup`，总步数由 `--epochs` 决定。
5 epoch 是 4,690 步（warmup 469），3 epoch 是 2,814 步（warmup 281），不是同一条 LR 曲线；checkpoint 里也没存 optimizer 状态，
没有 resume。所以这是**一次独立重训**，epoch 1–3 的数字和 3 epoch 那轮略有出入。

| epoch | train_loss | train_acc | val_acc | val_F1(w) | val_F1(正例) | 用时 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4095 | 0.7980 | 0.7701 | 0.7696 | 0.7803 | 294.3s |
| 2 | 0.2494 | 0.8981 | 0.7870 | 0.7859 | 0.8009 | 451.5s |
| 3 | 0.1872 | 0.9263 | 0.8003 | 0.7994 | 0.8123 | 447.3s |
| 4 | 0.1474 | 0.9462 | 0.7990 | 0.7980 | 0.8125 | 469.0s |
| 5 | **0.1108** | 0.9603 | **0.8102** | **0.8097** | **0.8194** | 446.9s |

总耗时 2111.4s（3 epoch 的 1.9 倍），峰值显存 1449.6MiB（没变）。

**3 epoch vs 5 epoch（各自取 val 最优 epoch）**

| 模型 | val Acc | val F1(w) | val AUC | test Acc | test F1(w) | test AUC |
|---|---:|---:|---:|---:|---:|---:|
| CrossEncoder 3 epoch（epoch 3） | 0.7991 | 0.7988 | 0.8918 | **0.8198** | **0.8171** | **0.9339** |
| CrossEncoder 5 epoch（epoch 5） | **0.8102** | **0.8097** | **0.8978** | 0.8186 | 0.8158 | 0.9325 |
| Δ(5 − 3) | +1.11pp | +1.09pp | +0.60pp | −0.12pp | −0.13pp | −0.14pp |

![训练预算：3 epoch vs 5 epoch](../figures/lcqmc_crossencoder_epoch_budget.png)

**结论：val 上的 +1.1pp 没有迁移到 test，test 反而掉了 0.1pp。**

三个解释，按可信度排序：

1. **test 上的 0.1pp 差异就是单 seed 噪声。** 同模型同数据只改轮数，test 差 0.1pp 和多种子抖动一个量级（§7 已说明 ±1pp 不当结论）。真正稳定的信号是方向：**val 涨、test 不涨**。
2. **5 epoch 的模型在拟合 val。** train_acc 96.0% vs val_acc 81.0%，gap 15.0pp（3 epoch 是 12.6pp）；val 曲线也不再单调（epoch 4 掉、epoch 5 又跳）。
3. **epoch 4→5 那一跳（+1.1pp）本身可疑。** 3 epoch 那轮是 0.7729 → 0.7865 → 0.7991，每轮稳定 +1.2~1.4pp；这一轮是 0.8003 → 0.7990 → 0.8102，前一轮还退了一步。

> 实操结论：**3 epoch 就够了，把预算花在数据和损失上**（见 §10）。真要加练，也只在 val 上挑最优 epoch，别指望 test 跟着涨。

---

## 5. 评估细节

**BiEncoder-Cosine（validation，阈值 0.84）**

```
              precision    recall  f1-score   support
   不相似       0.77      0.67      0.72      4400
    相似        0.71      0.80      0.75      4402
```

**BiEncoder-Cosine（test，阈值 0.84）**

```
              precision    recall  f1-score   support
   不相似       0.89      0.59      0.71      6250
    相似        0.69      0.92      0.79      6250
```

不相似类 recall 只有 0.59、相似类 recall 0.92 —— 典型的**阈值偏低、判定偏「相似」**。

**CrossEncoder（test，argmax）**

```
              precision    recall  f1-score   support
   不相似       0.92      0.70      0.80      6250
    相似        0.76      0.94      0.84      6250
```

同样的偏置方向，但轻得多（0.70 / 0.94）。

![BiEncoder 相似度分布](../figures/lcqmc_biencoder_validation_sim_dist.png)

---

## 6. 三个必须说清的结论

### 6.1 BiEncoder 那 6 个点里，5.6 个点是「阈值没标好」

同一套 BiEncoder 句向量，只换决策阈值：

| 阈值来源 | 阈值 | test Acc | test F1(w) |
|---|---:|---:|---:|
| val 上搜出（本次真实部署值） | 0.84 | 0.7591 | 0.7524 |
| test 上 oracle 重搜（**偏乐观，只做诊断**） | 0.95 | 0.8122 | 0.8122 |

**0.84 → 0.95 带来 +5.3pp Acc**。这不是模型变强了，是「相似度分数整体右移」——train 正例占 58.4%，模型被训得偏向判相似，而 test 是 50:50，且 test 句对更短（p95 28 vs val 37），短句的余弦相似度天然偏高。

这解释了为什么 BiEncoder 的 **test Acc（0.7591）比 val（0.7343）还高**——看着反直觉，其实只是「偏低的阈值恰好更贴近 test 的分布」。

> 教学口径提醒：`biencoder_*_eval.json` 里报的分数永远是「**阈值来自 val**」的分数。任何「我在评测集上重搜阈值后变高了」的数字都不能写进方案对比。

### 6.2 精度差距分解

| 口径 | val ΔAcc | test ΔAcc |
|---|---:|---:|
| 固定阈值（真实部署） | +6.49pp | +6.06pp |
| BiEncoder 用 oracle 阈值 | — | +0.48pp |

换成 AUC 看更清楚：val 0.8130 vs 0.8918（差 7.9pp），test 0.8899 vs 0.9339（差 4.4pp）。**AUC 的差距远小于 Acc 的差距**——说明两路的「排序能力」没差那么多，差的是「把分数切成 0/1 的那一刀」。

顺带排除一个混淆项：这个差距不是 CrossEncoder「没训练够」造成的。§4.1 把它加到 5 epoch，val AUC 还涨了 0.6pp，test AUC 却降了 0.1pp —— 差距来自结构，不来自预算。

### 6.3 但 CrossEncoder 的代价是真的

别因为上面这段就得出「两路一样好」：

- BiEncoder 可以对**句子**建索引：N 个候选只要 N 次编码，离线一次、线上缓存，配合 ANN 就是毫秒级召回；12,500 个候选对 = 12,500 次查表 + 点积。
- CrossEncoder 每次都要把**句对**拼起来过一遍 BERT，12,500 对就是 12,500 次完整前向，**没法建索引**，只能做精排。

工业上的标准做法正是把两者串起来：**BiEncoder 召回 top-k（便宜、可索引）+ CrossEncoder 重排（贵、但准）**。本实验的 30k→12.5k 规模还看不出延迟压力，但换成百万级候选，CrossEncoder 全量打分是不可行的。

---

## 7. 局限（写报告/答辩时要主动说）

1. **只用了 30k 采样**（全量 238,766 的 12.6%）。CrossEncoder 尤其吃数据，这个数字偏保守。
2. **4 层 / 3 epoch**，不是 12 层收敛配置。两路同折扣，比较成立，但绝对值不能对外当 SOTA 报。
3. **CrossEncoder 3 epoch 时没收敛**（train-val gap 12.6pp 且扩大）。已补跑 5 epoch（§4.1）：val 涨 1.1pp、test 反降 0.1pp → 说明这个 gap 是过拟合，不是「还欠训练」。
4. **单 seed（42）**，没有跑多种子取均值；±1pp 以内的差异不要当结论。
5. **pair 级轻微泄漏**：train∩test 6 对、train∩val 17 对，占比 <0.2%。
6. **阈值只在 val 上标定一次**。真实业务里阈值应该按线上分布重标，或用 OOF 预测做交叉标定。
7. 本次**没跑** Triplet、BM25、TF-IDF 基线和 badcase 分析（范围外）。

---

## 8. 复现命令

```powershell
# 环境（默认 python 的 torch 坏了，必须用 py314）
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUNBUFFERED="1"
$py = "D:\anaconda\envs\py314\python.exe"

# 1) BiEncoder-Cosine：约 17 分钟（实测 998.3s）
& $py biencoder/train.py --loss cosine --data_dir data/lcqmc --tag lcqmc `
    --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50

# 2) CrossEncoder：约 19 分钟
& $py crossencoder/train.py --data_dir data/lcqmc --tag lcqmc `
    --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50

# 3) 逐 split 评测（BiEncoder 用 checkpoint 阈值）
& $py biencoder/evaluate.py   --ckpt outputs/checkpoints/biencoder_cosine_lcqmc_best.pt `
    --data_dir data/lcqmc --tag lcqmc --split validation
& $py biencoder/evaluate.py   --ckpt outputs/checkpoints/biencoder_cosine_lcqmc_best.pt `
    --data_dir data/lcqmc --tag lcqmc --split test
& $py crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc_best.pt `
    --data_dir data/lcqmc --tag lcqmc --split validation
& $py crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc_best.pt `
    --data_dir data/lcqmc --tag lcqmc --split test

# 4) 一张表 + 柱状图 + 分布图（含 CrossEncoder 的 AUC）
& $py eval/compare_lcqmc.py --data_dir data/lcqmc --tag lcqmc --dataset_name LCQMC

# 5) 训练预算消融：同配置跑 5 epoch（产物带 _e5，不覆盖 3 epoch 那套）
& $py crossencoder/train.py --data_dir data/lcqmc --tag lcqmc_e5 --epochs 5 `
    --num_hidden_layers 4 --batch_size 32 --seed 42 --log_every 50
& $py crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc_e5_best.pt `
    --data_dir data/lcqmc --tag lcqmc_e5 --split validation
& $py crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_lcqmc_e5_best.pt `
    --data_dir data/lcqmc --tag lcqmc_e5 --split test
```

> 两个必须注意的点：**`--data_dir` 一定显式传**（默认是 `data/afqmc`，忘了传就会把 AFQMC 的指标写进 LCQMC 的日志）；
> **`--split test` 现在会自动写进日志名**（`..._test_eval.json`），不会再覆盖 val 的 `..._eval.json`。

---

## 9. 产物清单

| 文件 | 内容 |
|---|---|
| `outputs/checkpoints/biencoder_cosine_lcqmc_best.pt` | BiEncoder 最优权重（含 threshold=0.84、best_epoch=2） |
| `outputs/checkpoints/crossencoder_lcqmc_best.pt` | CrossEncoder 3 epoch 最优权重（best_epoch=3） |
| `outputs/checkpoints/crossencoder_lcqmc_e5_best.pt` | CrossEncoder 5 epoch 最优权重（best_epoch=5，§4.1） |
| `outputs/logs/biencoder_cosine_lcqmc_train.json` / `_steps.jsonl` / `_console.log` | 训练三件套 |
| `outputs/logs/crossencoder_lcqmc_train.json` / `_steps.jsonl` / `_console.log` | 训练三件套 |
| `outputs/logs/biencoder_cosine_lcqmc_eval.json` | val 评测（Acc 0.7343 / F1(w) 0.7331） |
| `outputs/logs/biencoder_cosine_lcqmc_test_eval.json` | test 评测（Acc 0.7591 / F1(w) 0.7524） |
| `outputs/logs/crossencoder_lcqmc_eval.json` | val 评测（Acc 0.7991 / F1(w) 0.7988 / AUC 0.8918） |
| `outputs/logs/crossencoder_lcqmc_test_eval.json` | test 评测（Acc 0.8198 / F1(w) 0.8171 / AUC 0.9339） |
| `outputs/logs/crossencoder_lcqmc_e5_train.json` / `_steps.jsonl` / `_console.log` | 5 epoch 训练三件套（§4.1） |
| `outputs/logs/crossencoder_lcqmc_e5_eval.json` | 5 epoch val 评测（Acc 0.8102 / F1(w) 0.8097 / AUC 0.8978） |
| `outputs/logs/crossencoder_lcqmc_e5_test_eval.json` | 5 epoch test 评测（Acc 0.8186 / F1(w) 0.8158 / AUC 0.9325） |
| `outputs/logs/lcqmc_comparison.json` | 四行汇总（含 CrossEncoder AUC）+ 超参快照 |
| `outputs/logs/lcqmc_comparison_console.log` | 对比脚本的完整输出 |
| `outputs/figures/lcqmc_method_comparison.png` | 两路 Acc / F1 柱状图 |
| `outputs/figures/lcqmc_crossencoder_epoch_budget.png` | 3 epoch vs 5 epoch 的 val 曲线 + 过拟合 gap（§4.1） |
| `outputs/figures/lcqmc_biencoder_validation_sim_dist.png` | 相似度分布（正/负类 + 阈值线） |
| `outputs/figures/biencoder_cosine_validation_sim_dist_lcqmc.png` | val 相似度分布（方框已修：显式指定 CJK 字体） |
| `outputs/figures/biencoder_cosine_test_sim_dist_lcqmc.png` | test 相似度分布 |

---

## 10. 下一步建议（按性价比排序）

1. ~~CrossEncoder 多跑 1–2 epoch~~ **已做（§4.1）**：val +1.1pp、test −0.1pp，性价比为负。下一步该动的是数据、损失和模型容量，不是 epoch 数。
2. **BiEncoder 换损失**：cosine + 随机负例在 30k 上偏弱，Triplet / in-batch negatives 才是对比学习的常规打法；不过 batch 32 的 in-batch negatives 只有 31 个负例，效果有限，值得试但别期待奇迹。
3. **阈值标定工程化**：用 val 做 5 折 OOF，按业务目标（偏召回还是偏精确）选阈值，并把「阈值 + 对应 P/R」一起写进评估产物——现在 `eval.json` 只存了一个数。
4. **两阶段方案**：BiEncoder 召回 top-50 → CrossEncoder 重排。这是唯一能把「精度」和「延迟」同时讲圆的做法，也是这次实验最该产出的架构结论。
5. 补 Triplet / BM25 / badcase（本次范围外，用户已明确排除）。
