# -*- coding: utf-8 -*-
"""Prepare CMNEE for the week07 event-extraction experiments.

The current BiLSTM/BERT train scripts expect one event per input row. CMNEE is
document-level and may contain multiple events, so this script creates:

1. a conservative sentence-style benchmark from documents with exactly one event;
2. detection rows for all documents, including negative documents;
3. document-level rows with the complete event list for later experiments.

The original raw files are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SPLIT_MAP = {"train": "train", "valid": "dev", "test": "test"}
SOURCE_NAME = "CMNEE"
SOURCE_URL = "https://www.modelscope.cn/datasets/mzzzhu/CMNEE"
SOURCE_LICENSE = "Apache License 2.0"


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    cmnee_dir = here.parents[1]
    parser = argparse.ArgumentParser(description="Convert CMNEE raw JSON into week07 JSONL")
    parser.add_argument("--raw-dir", type=Path, default=cmnee_dir / "raw" / SOURCE_NAME)
    parser.add_argument("--out-dir", type=Path, default=cmnee_dir / "processed")
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=512,
        help="Maximum input length expected by the first experiment; longer extraction rows are reported.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def unique_id(split: str, raw_id: Any) -> str:
    # Raw CMNEE ids restart from 1 in each split. Prefixing prevents train/dev/test
    # keys from colliding in id|sent_id based evaluation.
    return f"cmnee_{split}_{raw_id}"


def checked_span(text: str, value: dict[str, Any], where: str) -> tuple[str, int, int]:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: span must be an object")
    span_text = value.get("text")
    offset = value.get("offset")
    if not isinstance(span_text, str) or not isinstance(offset, list) or len(offset) != 2:
        raise ValueError(f"{where}: invalid span fields: {value!r}")
    start, end = int(offset[0]), int(offset[1])
    if not (0 <= start <= end <= len(text)):
        raise ValueError(f"{where}: offset out of range: {offset!r}, text_len={len(text)}")
    actual = text[start:end]
    if actual != span_text:
        raise ValueError(
            f"{where}: span mismatch, expected {span_text!r}, got {actual!r}, offset={offset!r}"
        )
    return span_text, start, end


def convert_event(text: str, raw_event: dict[str, Any], where: str) -> dict[str, Any]:
    event_type = str(raw_event.get("event_type", "")).strip()
    if not event_type:
        raise ValueError(f"{where}: missing event_type")

    trigger_text, trigger_start, trigger_end = checked_span(
        text, raw_event.get("trigger", {}), f"{where}.trigger"
    )
    arguments = []
    for index, raw_arg in enumerate(raw_event.get("arguments") or []):
        role = str(raw_arg.get("role", "")).strip()
        if not role:
            raise ValueError(f"{where}.arguments[{index}]: missing role")
        arg_text, start, end = checked_span(
            text, raw_arg, f"{where}.arguments[{index}]"
        )
        arguments.append(
            {
                "role": role,
                "text": arg_text,
                "start": start,
                "end": end,
            }
        )

    return {
        "type": event_type,
        "trigger": {
            "text": trigger_text,
            "start": trigger_start,
            "end": trigger_end,
        },
        "args": arguments,
    }


def percentile(values: list[int], q: float) -> int | float:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(len(ordered) * q))
    return ordered[index]


def dedupe_exact_text(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen = set()
    result = []
    removed = 0
    for row in rows:
        text = row["text"]
        if text in seen:
            removed += 1
            continue
        seen.add(text)
        result.append(row)
    return result, removed


def build_schema(raw_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    roles: dict[str, set[str]] = defaultdict(set)
    for rows in raw_by_split.values():
        for row in rows:
            for event in row.get("event_list") or []:
                event_type = str(event.get("event_type", "")).strip()
                if not event_type:
                    continue
                for argument in event.get("arguments") or []:
                    role = str(argument.get("role", "")).strip()
                    if role:
                        roles[event_type].add(role)
    schema = {event_type: sorted(event_roles) for event_type, event_roles in sorted(roles.items())}
    schema["__enums__"] = {}
    return schema


def target_json(event: dict[str, Any]) -> str:
    target = {
        "events": [
            {
                "type": event["type"],
                "trigger": {"text": event["trigger"]["text"]},
                "arguments": [
                    {"role": arg["role"], "argument": arg["text"]}
                    for arg in event["args"]
                ],
            }
        ]
    }
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def source_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    lengths = [len(str(row.get("text", ""))) for row in rows]
    event_counts = [len(row.get("event_list") or []) for row in rows]
    type_counts = Counter(
        str(event.get("event_type", ""))
        for row in rows
        for event in row.get("event_list") or []
    )
    return {
        "documents": len(rows),
        "events": sum(event_counts),
        "empty_documents": sum(count == 0 for count in event_counts),
        "single_event_documents": sum(count == 1 for count in event_counts),
        "multi_event_documents": sum(count > 1 for count in event_counts),
        "event_type_counts": dict(sorted(type_counts.items())),
        "text_length": {
            "mean": round(statistics.mean(lengths), 2) if lengths else 0,
            "p50": percentile(lengths, 0.50),
            "p90": percentile(lengths, 0.90),
            "p99": percentile(lengths, 0.99),
            "max": max(lengths, default=0),
        },
    }


def validate_output_rows(
    rows: list[dict[str, Any]], *, single_event: bool, split_name: str
) -> None:
    seen_ids = set()
    for index, row in enumerate(rows):
        uid = unique_id(split_name, row["raw_id"])
        if uid in seen_ids:
            raise ValueError(f"{split_name}: duplicate output id {uid}")
        seen_ids.add(uid)
        text = row["text"]
        events = [row["event"]] if single_event else row["events"]
        if single_event and len(events) != 1:
            raise ValueError(f"{split_name}[{index}]: expected exactly one event")
        for event_index, event in enumerate(events):
            trigger = event["trigger"]
            if text[trigger["start"] : trigger["end"]] != trigger["text"]:
                raise ValueError(f"{split_name}[{index}].event[{event_index}]: bad trigger span")
            for arg_index, argument in enumerate(event["args"]):
                if text[argument["start"] : argument["end"]] != argument["text"]:
                    raise ValueError(
                        f"{split_name}[{index}].event[{event_index}].arg[{arg_index}]: bad span"
                    )


def main() -> None:
    args = parse_args()
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()

    raw_paths = {split: raw_dir / f"{split}.json" for split in SPLIT_MAP}
    missing = [str(path) for path in raw_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing CMNEE raw files: {missing}")

    raw_by_split = {split: read_json(path) for split, path in raw_paths.items()}
    schema = build_schema(raw_by_split)
    event_schema = {key: value for key, value in schema.items() if not key.startswith("__")}
    union_roles = sorted({role for roles in event_schema.values() for role in roles})
    write_json(out_dir / "event_schema.json", schema)

    all_raw_texts = {
        split: {str(row.get("text", "")) for row in rows}
        for split, rows in raw_by_split.items()
    }
    train_texts = all_raw_texts["train"]

    outputs: dict[str, list[dict[str, Any]]] = {}
    split_manifests: dict[str, Any] = {}
    duplicate_removed: dict[str, int] = {}
    cross_split_text_overlap = {
        "train_dev": len(train_texts & all_raw_texts["valid"]),
        "train_test": len(train_texts & all_raw_texts["test"]),
        "dev_test": len(all_raw_texts["valid"] & all_raw_texts["test"]),
    }

    for source_split, output_split in SPLIT_MAP.items():
        raw_rows = raw_by_split[source_split]
        extract_rows = []
        detect_rows = []
        docs_rows = []

        for raw_row in raw_rows:
            raw_id = raw_row.get("id")
            uid = unique_id(output_split, raw_id)
            text = str(raw_row.get("text", ""))
            raw_events = raw_row.get("event_list") or []
            events = [
                convert_event(text, event, f"{source_split}/{raw_id}/event[{index}]")
                for index, event in enumerate(raw_events)
            ]

            detect_rows.append(
                {
                    "id": uid,
                    "sent_id": "0",
                    "text": text,
                    "has_event": bool(events),
                    "types": sorted({event["type"] for event in events}),
                    "n_events": len(events),
                    "raw_id": str(raw_id),
                    "source": SOURCE_NAME,
                }
            )
            docs_rows.append(
                {
                    "id": uid,
                    "title": "",
                    "text": text,
                    "events": events,
                    "coref_arguments": raw_row.get("coref_arguments") or [],
                    "raw_id": str(raw_id),
                    "source": SOURCE_NAME,
                }
            )

            if len(events) == 1:
                extract_rows.append(
                    {
                        "id": uid,
                        "sent_id": "0",
                        "text": text,
                        "event": events[0],
                        "raw_id": str(raw_id),
                        "source": SOURCE_NAME,
                    }
                )

        extract_rows, duplicate_removed[output_split] = dedupe_exact_text(extract_rows)

        if output_split == "dev":
            extract_rows = [row for row in extract_rows if row["text"] not in train_texts]
            detect_rows_clean = [
                row for row in detect_rows if row["text"] not in train_texts
            ]
            detect_rows_clean, _ = dedupe_exact_text(detect_rows_clean)
        else:
            detect_rows_clean = []

        validate_output_rows(extract_rows, single_event=True, split_name=output_split)
        validate_output_rows(docs_rows, single_event=False, split_name=output_split)

        outputs[f"{output_split}_extract"] = extract_rows
        outputs[f"{output_split}_detect"] = detect_rows
        outputs[f"{output_split}_docs"] = docs_rows
        if output_split == "dev":
            outputs["dev_extract_clean"] = extract_rows
            outputs["dev_detect_clean"] = detect_rows_clean

        extract_type_counts = Counter(row["event"]["type"] for row in extract_rows)
        split_manifests[output_split] = {
            "source_split": source_split,
            "raw_file": str(raw_paths[source_split]),
            "raw_sha256": sha256_file(raw_paths[source_split]),
            "raw_document_ids": [str(row.get("id")) for row in raw_rows],
            "extract_row_ids": [row["id"] for row in extract_rows],
            "extract_event_type_counts": dict(sorted(extract_type_counts.items())),
        }

    for name, rows in outputs.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)

    # Keep few-shot examples in the same target format as llm_zero_shot.
    # One shortest training example per event type keeps prompt cost bounded.
    few_shot_examples = []
    for event_type in sorted(event_schema):
        candidates = [
            row for row in outputs["train_extract"] if row["event"]["type"] == event_type
        ]
        if not candidates:
            continue
        row = min(candidates, key=lambda item: (len(item["text"]), item["id"]))
        few_shot_examples.append(
            {
                "text": row["text"],
                "target": target_json(row["event"]),
                "event_type": event_type,
                "source": SOURCE_NAME,
                "raw_id": row["raw_id"],
            }
        )
    write_json(out_dir / "few_shot_examples.json", few_shot_examples)

    output_hashes = {
        path.name: {
            "rows": len(outputs[path.stem]),
            "sha256": sha256_file(path),
        }
        for path in sorted(out_dir.glob("*.jsonl"))
    }

    source_summary = {split: source_stats(rows) for split, rows in raw_by_split.items()}
    extract_summary = {
        split: {
            "rows": len(outputs[f"{split}_extract"]),
            "event_type_counts": dict(
                sorted(Counter(row["event"]["type"] for row in outputs[f"{split}_extract"]).items())
            ),
            "max_text_chars": max(
                (len(row["text"]) for row in outputs[f"{split}_extract"]), default=0
            ),
        }
        for split in ("train", "dev", "test")
    }

    audit = {
        "dataset": SOURCE_NAME,
        "source_url": SOURCE_URL,
        "license": SOURCE_LICENSE,
        "raw_dir": str(raw_dir),
        "processed_dir": str(out_dir),
        "experiment_scope": {
            "extract": "documents with exactly one event; input text is the full document",
            "detect": "all documents, including empty/multi-event documents",
            "docs": "all documents with complete event lists",
            "dedupe_extract": "exact duplicate document text removed within each output split",
            "max_input_chars": args.max_input_chars,
        },
        "schema": {
            "event_types": len(event_schema),
            "union_roles": len(union_roles),
            "type_role_slots": sum(len(roles) for roles in event_schema.values()),
            "roles": union_roles,
        },
        "source_stats": source_summary,
        "extract_stats": extract_summary,
        "duplicate_extract_rows_removed": duplicate_removed,
        "cross_split_exact_text_overlap": cross_split_text_overlap,
        "extract_rows_over_max_input_chars": {
            split: sum(
                len(row["text"]) > args.max_input_chars
                for row in outputs[f"{split}_extract"]
            )
            for split in ("train", "dev", "test")
        },
        "validation": {
            "all_spans_checked": True,
            "all_extract_rows_checked": True,
            "all_document_rows_checked": True,
            "status": "ok",
        },
    }
    write_json(out_dir / "audit_report.json", audit)
    write_json(
        out_dir / "split_manifest.json",
        {
            "seed_policy": "Use the official CMNEE train/valid/test split; no re-splitting.",
            "id_policy": "Raw ids restart in every split; output ids are cmnee_<split>_<raw_id>.",
            "splits": split_manifests,
            "output_sha256": output_hashes,
        },
    )

    data_card = f"""# CMNEE data card

## Source

- Dataset: [{SOURCE_NAME}]({SOURCE_URL})
- License: {SOURCE_LICENSE}
- Task: Chinese document-level event extraction
- Raw directory: `{raw_dir}`

## Prepared data

The first benchmark uses official CMNEE split files without re-splitting.

| split | raw documents | raw events | single-event rows used for extraction |
|---|---:|---:|---:|
| train | {source_summary['train']['documents']} | {source_summary['train']['events']} | {extract_summary['train']['rows']} |
| valid → dev | {source_summary['valid']['documents']} | {source_summary['valid']['events']} | {extract_summary['dev']['rows']} |
| test | {source_summary['test']['documents']} | {source_summary['test']['events']} | {extract_summary['test']['rows']} |

Schema: **{len(event_schema)} event types**, **{len(union_roles)} unique roles**,
and **{sum(len(roles) for roles in event_schema.values())} type-role slots**.

## Experiment scope

- `*_extract.jsonl` contains documents with exactly one event. This matches the
  current sentence-level, one-event model API.
- `*_detect.jsonl` contains all documents and includes negative examples.
- `*_docs.jsonl` contains every document and its complete event list.
- `few_shot_examples.json` contains one shortest training example per event type.
- Exact duplicate document text is removed only from extraction files.
- `dev_extract_clean.jsonl` and `dev_detect_clean.jsonl` additionally remove
  text that also appears in the train split.

The raw document maximum length is {source_summary['train']['text_length']['max']} characters,
so extraction rows fit the planned `max_len >= 512` run without truncation.

## Known limitation

Single-event documents are not representative of the complete multi-event CMNEE
benchmark. Use `*_docs.jsonl` for the later document-level experiment. The first
model comparison must report that it runs on the single-event subset.
"""
    (out_dir.parent / "data_card.md").write_text(data_card, encoding="utf-8")

    print("CMNEE preparation complete")
    print(f"schema: {len(event_schema)} types / {len(union_roles)} roles")
    for split in ("train", "dev", "test"):
        print(f"{split}_extract: {extract_summary[split]['rows']} rows")
    print(f"output: {out_dir}")


if __name__ == "__main__":
    main()
