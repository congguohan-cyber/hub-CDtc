# CMNEE data card

## Source

- Dataset: [CMNEE](https://www.modelscope.cn/datasets/mzzzhu/CMNEE)
- License: Apache License 2.0
- Task: Chinese document-level event extraction
- Raw source: download from the Dataset URL above; raw files are not bundled.

## Prepared data

The first benchmark uses official CMNEE split files without re-splitting.
The processed extraction files are included; raw source files are not.

| split | raw documents | raw events | single-event rows used for extraction |
|---|---:|---:|---:|
| train | 12000 | 19427 | 3808 |
| valid → dev | 2000 | 3236 | 766 |
| test | 3000 | 6560 | 693 |

Schema: **8 event types**, **11 unique roles**,
and **32 type-role slots**.

## Experiment scope

- `*_extract.jsonl` contains documents with exactly one event. This matches the
  current sentence-level, one-event model API.
- The current submission keeps `*_extract.jsonl`; run `prepare_cmnee.py` to
  rebuild `*_detect.jsonl` and `*_docs.jsonl` from the retained raw dataset.
- `few_shot_examples.json` contains one shortest training example per event type.
- Exact duplicate document text is removed only from extraction files.
- The generation script can additionally rebuild clean dev splits.

The raw document maximum length is 496 characters,
so extraction rows fit the planned `max_len >= 512` run without truncation.

## Known limitation

Single-event documents are not representative of the complete multi-event CMNEE
benchmark. Rebuild `*_docs.jsonl` for a later document-level experiment. The
first model comparison must report that it runs on the single-event subset.
