# Week08 作业实验报告

## 实验设计

课堂使用 AFQMC 训练，本作业改用**通用中文问句匹配 LCQMC**，同时把 **AFQMC** 留作金融域测试。两种架构共用 `chinese-roberta-wwm-ext` 的前 3 层、相同的训练与验证数据、种子 42、2 个 epoch、batch size 32 和 AdamW 学习率 5e-5。冻结 embedding 层，微调 Transformer 层；CrossEncoder 同时训练分类头。

| 模型 | 输入与训练目标 | 判定方式 |
|---|---|---|
| BiEncoder | 两句分别进入共享编码器。带 mask 的均值池化、L2 归一化、点积相似度。CosineEmbeddingLoss 等价式，负例 margin=0.30 | 在 LCQMC validation 的 201 个候选阈值中选 Macro-F1 最高的值 |
| CrossEncoder | 句对联合输入，两个句子的 token 在 Attention 中交互。带 mask 的均值池化加二分类头，交叉熵 | 正类 softmax 分数 ≥ 0.50 判相似 |

两者都按 LCQMC validation Macro-F1 选 checkpoint，然后用相同权重和阈值评估两个留出集。CrossEncoder 在本报告里按句对分类评估。

## 数据审核

| 数据 | 原始行数 | 清洗后 | 实际使用 | 正例 |
|---|---:|---:|---:|---:|
| LCQMC 训练采样包 | 30,000 | 29,921 | 2,048 | 1,195 |
| LCQMC validation | 8,802 | 8,793 | 800 | 400 |
| LCQMC test | 12,500 | 12,500 | 2,000 | 1,000 |
| AFQMC validation | 4,316 | 4,316 | 4,316 | 1,338 |

训练池去掉 50 条跨集重合、19 条同标签重复、10 条标签冲突。验证池去掉 7 条跨集重合和 2 条重复。实际训练、验证、测试样本的无序句对键没有交集。两种模型的逐条评估样本及顺序一致。

## 实测结果

| 评估数据 | 模型 | 阈值 | Accuracy | Macro-F1 | 加权 F1 | 正例 F1 | 正例召回 |
|---|---|---:|---:|---:|---:|---:|---:|
| LCQMC test，2,000 条 | BiEncoder | 0.88 | **0.7855** | **0.7852** | **0.7852** | **0.7935** | 0.8240 |
| LCQMC test，2,000 条 | CrossEncoder | 0.50 | 0.7120 | 0.6978 | 0.6978 | 0.7634 | **0.9290** |
| AFQMC，4,316 条 | BiEncoder | 0.88 | **0.6893** | 0.4390 | 0.5814 | 0.0642 | 0.0344 |
| AFQMC，4,316 条 | CrossEncoder | 0.50 | 0.6418 | **0.5145** | **0.6090** | **0.2659** | **0.2093** |

| 模型 | 训练 loss（第 1 → 2 轮） | 验证 Macro-F1（第 1 → 2 轮） | 最佳轮 | CPU 训练耗时 |
|---|---:|---:|---:|---:|
| BiEncoder | 0.2896 → 0.2562 | 0.7032 → 0.7262 | 2 | 92.4 秒 |
| CrossEncoder | 0.6121 → 0.4288 | 0.5259 → 0.6555 | 2 | 90.3 秒 |

两条 loss 的量纲不同，曲线只在同一模型内看变化。耗时含每轮验证和 checkpoint 写入，留出集评估另计。

## 结论与错例

1. **LCQMC 域内，BiEncoder 的准确性和正例 F1 更高。** CrossEncoder 召回 929/1,000 个正例，但把 505 条负例误判为正例。BiEncoder 召回 824/1,000 个正例，误报 253 条。这组结果只对应相同的 3 层、2 轮训练预算。
2. **AFQMC 跨域，两种模型的正例表现均下降。** BiEncoder 的 Accuracy 为 0.6893，而把所有样本判为不相似已经有 0.6900。它在 1,338 个正例里只召回 46 个。CrossEncoder 召回 280 个，误报 488 条。
3. **BiEncoder 出现明显的分数分布偏移，区分能力也下降了。** LCQMC 正例的余弦中位数是 0.9478，AFQMC 是 0.7017，两者使用同一个 0.88 阈值。按逐条预测计算，BiEncoder 的 ROC-AUC 从 0.8662 降到 0.6098，CrossEncoder 从 0.8270 降到 0.5484。因此，如果继续做域适配，可以另划带标签的金融域校准集做阈值调整和微调，再在独立样本上验证。

| 实际句对 | 标签 | BiEncoder | CrossEncoder | 观察 |
|---|---:|---|---|---|
| 在天龙八部中你最想当谁 / 天龙八部谁在玩 | 0 | 0.6319 → 0 | 0.6688 → 1 | 共享游戏名，问的分别是想扮演谁和谁在玩 |
| 可以关闭花呗 / 来关闭花呗 | 1 | 0.7940 → 0 | 0.5291 → 1 | BiEncoder 分数低于 LCQMC 标定阈值，金融域同义样本被漏掉 |

## 产物与复核

- [BiEncoder 指标](outputs/roberta-bi/metrics.json)、[训练记录](outputs/roberta-bi/history.json)。
- [CrossEncoder 指标](outputs/roberta-cross/metrics.json)、[训练记录](outputs/roberta-cross/history.json)。
- 两个输出目录均保留最佳权重、数据审核、LCQMC test 和 AFQMC 的逐条预测。已用逐条预测重算指标并与已保存数值一致。
- `bert-base-chinese` 作为可选基模，两种架构均做了 4 条样本的前向和反向验证。正式指标来自默认 RoBERTa 的 CPU 采样实验。
