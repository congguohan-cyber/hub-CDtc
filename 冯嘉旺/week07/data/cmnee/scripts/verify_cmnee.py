# -*- coding: utf-8 -*-
"""Independent checks for the prepared CMNEE files and LLM integration."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parents[1] / "processed"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_row(row: dict[str, Any], *, docs: bool = False) -> None:
    text = row["text"]
    events = row["events"] if docs else [row["event"]]
    for event in events:
        trigger = event["trigger"]
        assert text[trigger["start"] : trigger["end"]] == trigger["text"]
        for argument in event["args"]:
            assert text[argument["start"] : argument["end"]] == argument["text"]


def main() -> None:
    for split in ("train", "dev", "test"):
        extract = load_jsonl(DATA_DIR / f"{split}_extract.jsonl")
        detect = load_jsonl(DATA_DIR / f"{split}_detect.jsonl")
        docs = load_jsonl(DATA_DIR / f"{split}_docs.jsonl")
        assert len({row["id"] for row in extract}) == len(extract)
        assert len({row["id"] for row in detect}) == len(detect)
        assert len({row["id"] for row in docs}) == len(docs)
        assert all(len(row["event"].get("args", [])) >= 0 for row in extract)
        assert all(row["has_event"] == bool(row["types"]) for row in detect)
        for row in extract:
            validate_row(row)
        for row in docs:
            validate_row(row, docs=True)
        print(
            f"{split}: extract={len(extract)}, detect={len(detect)}, docs={len(docs)}"
        )

    common = load_module("cmnee_common_event_data", ROOT / "common" / "event_data.py")
    schema = common.load_schema(DATA_DIR / "event_schema.json")
    joint = common.build_joint_schema(schema)
    overview = common.dataset_overview(DATA_DIR)
    assert len(schema) == 8
    assert len(common.union_roles(schema)) == 11
    assert len(joint["labels"]) == 39
    print("schema:", json.dumps(overview["schema"], ensure_ascii=False))
    print("joint labels:", len(joint["labels"]))

    os.environ["EVENT_DATA_DIR"] = str(DATA_DIR)
    llm_data = load_module("cmnee_llm_event_data", ROOT / "llm_zero_shot" / "event_data.py")
    llm_prompt = load_module("cmnee_llm_event_prompt", ROOT / "llm_zero_shot" / "event_prompt.py")
    llm_schema = llm_data.load_schema()
    examples = llm_prompt.load_few_shot_examples(llm_schema)
    messages = llm_prompt.build_messages("示例文本", llm_schema, few_shot=True)
    assert Path(llm_data.DATA_DIR) == DATA_DIR
    assert len(examples) == 8
    assert len(messages) == 1 + 2 * len(examples) + 1
    assert "共 8 类" in messages[0]["content"]
    print("llm examples:", len(examples), "few-shot messages:", len(messages))
    print("verification: ok")


if __name__ == "__main__":
    main()
