# CMNEE 中文事件抽取实验

本项目当前使用 ModelScope 的
[CMNEE](https://www.modelscope.cn/datasets/mzzzhu/CMNEE) 数据集，比较规则、
BiLSTM-CRF、BERT、LoRA 和 API 模型在中文事件抽取任务上的效果。

## 当前数据

原始数据不随提交包提供，可从
[ModelScope CMNEE](https://www.modelscope.cn/datasets/mzzzhu/CMNEE)
重新下载到：

```text
data/cmnee/raw/CMNEE/
```

从零训练模型直接使用已提供的转换后数据：

```text
data/cmnee/processed/
├── train_extract.jsonl
├── dev_extract.jsonl
├── test_extract.jsonl
├── event_schema.json
├── few_shot_examples.json
├── audit_report.json
└── split_manifest.json
```

当前模型对比使用单事件口径：

| split | 样本数 |
|---|---:|
| train | 3,808 |
| dev | 766 |
| test | 693 |

当前提交包保留六方法训练和评测需要的 `*_extract.jsonl`。
下载原始数据后，可重新生成检测集、文档级数据和 clean 版本：

```powershell
python data/cmnee/scripts/prepare_cmnee.py
```

详细说明见 `data/cmnee/data_card.md`。

## 环境

建议使用 Python 3.12：

```powershell
conda activate py312
```

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

BERT 和 LoRA 从头训练还需要本地预训练权重：

```text
pretrain_models/bert-base-chinese/
pretrain_models/Qwen3-0.6B/
```

两个目录均需包含真实权重文件，不能只有 `config.json`。可通过
`--bert_path` 显式指定 BERT 路径；Qwen3 路径由 `llm_lora/model_paths.py`
自动解析。

## 数据和链路验证

```powershell
python data/cmnee/scripts/verify_cmnee.py

python common/evaluate_events.py `
  --gold data/cmnee/processed/dev_extract.jsonl `
  --pred data/cmnee/processed/dev_extract.jsonl
```

处理后的数据已随包提供。只有在重新下载 CMNEE 原始数据后，才需要运行：

```powershell
python data/cmnee/scripts/prepare_cmnee.py
```

## 实验入口

判别式模型：

```powershell
C:\Users\fengj\.conda\envs\py312\python.exe rule/run_rule.py `
  --data_dir data/cmnee/processed

C:\Users\fengj\.conda\envs\py312\python.exe bert/train.py `
  --data_dir data/cmnee/processed --max_len 512
```

LLM 链路：

```powershell
$env:EVENT_DATA_DIR = 'data/cmnee/processed'

# 首次运行 API 前：
Copy-Item .env.example .env
# 然后在 .env 中填写真实密钥

C:\Users\fengj\.conda\envs\py312\python.exe llm_zero_shot/llm_extract.py `
  --backend api --mode zero --n 200

C:\Users\fengj\.conda\envs\py312\python.exe llm_lora/train_sft.py `
  --data_dir data/cmnee/processed
```

## 当前结果

统一报告：

```text
outputs/report/cmnee_comparison.md
outputs/report/cmnee_all_results.csv
outputs/figures/cmnee_dev_methods.png
outputs/figures/cmnee_test_methods.png
```

test 693 条已完成六种方法评测。BERT+CRF 的 Trigger / Argument / Event F1 为：

```text
0.8057 / 0.5266 / 0.1802
```

API Zero-shot / Few-shot 的 test Event F1 分别为 `0.0708` / `0.1620`。
API 配置会自动从项目根目录 `.env` 加载，密钥不写入代码和报告。

重新生成统一报告：

```powershell
python eval/summarize_cmnee.py
```

## 当前限制

- 第一次模型对比只使用“恰好包含一个事件”的文档，保证适配现有单事件模型。
- 单事件测试子集没有覆盖所有类别的均衡分布，报告中必须注明这一口径。
- 文档级多事件结果需要使用 `*_docs.jsonl`，不能与单事件指标混为一谈。
