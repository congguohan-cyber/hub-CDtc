# CMNEE data preparation

This directory contains the CMNEE data preparation pipeline and processed data.

## Directory layout

```text
data/cmnee/
├── raw/CMNEE/          # optional; download separately from ModelScope
├── scripts/
│   └── prepare_cmnee.py
├── processed/          # generated JSONL and schema
└── data_card.md
```

## Regenerate processed data

The repository already contains the processed files needed for model training.
To rebuild them, first download CMNEE from
<https://www.modelscope.cn/datasets/mzzzhu/CMNEE> into `raw/CMNEE/`.

Run from the project root:

```powershell
python data/cmnee/scripts/prepare_cmnee.py
```

The script validates every trigger/argument span with:

```python
text[start:end] == span_text
```

It does not modify anything under `raw/`.

## Use the prepared data

Discriminative models:

```powershell
python bert/train.py --data_dir data/cmnee/processed --max_len 512
```

Generative models:

```powershell
$env:EVENT_DATA_DIR = 'data/cmnee/processed'
python llm_zero_shot/llm_extract.py --backend api --mode zero --n 200
python llm_lora/train_sft.py --data_dir data/cmnee/processed
```

The submitted benchmark uses `*_extract.jsonl`, which contains only documents
with exactly one event. The generation script can rebuild `*_docs.jsonl` and
`*_detect.jsonl` from the retained raw dataset.

`few_shot_examples.json` is generated from CMNEE train rows and is automatically
used by API few-shot prompting when `EVENT_DATA_DIR` points to this directory.
