# Week08 作业 · 句对匹配

将课堂训练数据从 AFQMC 换成 LCQMC，用同一基模和相同数据预算训练 BiEncoder 与 CrossEncoder。两者在相同的 LCQMC 测试样本和 AFQMC 跨域样本上评估，结果见 [REPORT.md](REPORT.md)。

## 从已有权重试一对句子

在本目录打开 PowerShell。当前课程机已有依赖，换机器时请在自己的虚拟环境按 `requirements.txt` 准备。数据、基模配置和分词器随仓库提供。Git 排除了课程提供的预训练权重和训练生成的 checkpoint。以下推理示例使用本地已有的 checkpoint。从仓库检出后，可先按下文复现训练，再把 `--checkpoint` 改为对应新运行目录下的 `best.pt`。

```powershell
python -B predict.py --checkpoint outputs/roberta-bi/best.pt '花呗怎么提额' '如何提高花呗额度'
python -B predict.py --checkpoint outputs/roberta-cross/best.pt '花呗怎么提额' '如何提高花呗额度'
```

输出的 `prediction=1` 代表预测相似。BiEncoder 的 `score` 是余弦相似度，CrossEncoder 是正类 softmax 分数，两种分数的数值不可直接比较。

## 复现训练

先将课程提供的 `model.safetensors` 放到 `models/chinese-roberta-wwm-ext/`，或在训练命令中传入 `--base` 指向包含权重的完整本地基模目录。

```powershell
python -B -u train.py --kind bi --output outputs/reproduce-bi
python -B -u train.py --kind cross --output outputs/reproduce-cross
```

默认使用 `chinese-roberta-wwm-ext` 的前 3 个 Transformer 层、种子 42、两轮训练、batch size 32。冻结 token、位置和类型 embedding，微调 Transformer 层；CrossEncoder 另训练分类头。每条命令使用新的输出目录。

**换基模**可在两条命令上使用 `--base bert-base-chinese`，复用主课程的 `pretrain_models/`，也可以传入 BERT 兼容模型的本地路径。推理时自定义路径用 `predict.py --base` 指定。要增加预算可用 `--layers 12 --train-limit 0 --validation-limit 0 --test-limit 0`，并确认可用时间或通过 `--device cuda` 使用已配置的 GPU。指定 0 会使用本作业数据副本清洗后的所有可用行。

## 代码从哪读

| 入口 | 先看什么 |
|---|---|
| [dataset.py](dataset.py) | `prepare_splits()`。先按无序句对排除跨集重复和冲突，再固定种子分层抽样。 |
| [model.py](model.py) | `PairCollator`。双塔分别 tokenize 和编码；交互模型联合 tokenize，让两句在同一次编码中交互。 |
| [model.py](model.py) | `BiEncoder.encode()` 做 mask-aware mean pooling、归一化和点积。`CrossEncoder.forward()` 联合编码后做 mean pooling 和二分类。 |
| [train.py](train.py) | `train_epoch()` 对比 Cosine 损失和交叉熵，`calibrate()` 只用 LCQMC 验证集定阈值。 |
| [predict.py](predict.py) | 恢复最佳 checkpoint 和保存的阈值，然后推理一个句对。 |

运行目录保留 `config.json`、`data-audit.json`、`history.json`、`metrics.json`、`best.pt` 以及两套逐条预测。可用逐条预测里的 `label`、`prediction` 和 `score` 复核假阳性、假阴性及阈值边界。
