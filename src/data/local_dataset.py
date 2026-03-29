"""Pluggable local (JSONL) dataset: flat columns or FAQ-style field mapping → input/target."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import DataConfig, LocalLayout
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)


def _default_faq_input_template(cfg: DataConfig) -> str:
    if cfg.faq_context_key:
        return "{question}\n\nContext:\n{context}"
    return "{question}"


def row_to_input_target(row: dict[str, Any], cfg: DataConfig) -> dict[str, str]:
    layout: LocalLayout = cfg.local_layout
    if layout == "flat":
        ik, ok = cfg.jsonl_input_key, cfg.jsonl_target_key
        if ik not in row or ok not in row:
            raise KeyError(f"Row missing keys {ik!r} or {ok!r}: {list(row.keys())}")
        return {"input": str(row[ik]).strip(), "target": str(row[ok]).strip()}

    if layout == "faq":
        qk, ak = cfg.faq_question_key, cfg.faq_answer_key
        if qk not in row or ak not in row:
            raise KeyError(
                f"FAQ row missing {qk!r} or {ak!r}: {list(row.keys())}. "
                f"Set data.faq_question_key / faq_answer_key to match your JSONL."
            )
        question = str(row[qk]).strip()
        answer = str(row[ak]).strip()
        context = ""
        if cfg.faq_context_key:
            context = str(row.get(cfg.faq_context_key, "")).strip()
        tmpl = cfg.faq_input_template or _default_faq_input_template(cfg)
        fmt: dict[str, str] = {
            k: str(v).strip() if v is not None else "" for k, v in row.items()
        }
        fmt["question"] = question
        fmt["answer"] = answer
        fmt["context"] = context
        try:
            input_text = tmpl.format(**fmt)
        except KeyError as e:
            raise ValueError(
                f"faq_input_template references unknown placeholder: {e}. "
                f"Use column names from your JSONL, plus question, answer, context."
            ) from e
        return {"input": input_text, "target": answer}

    raise ValueError(f"Unknown local_layout: {layout!r}")


def load_local_jsonl_records(cfg: DataConfig) -> list[dict[str, str]]:
    path = cfg.jsonl_path
    if path is None:
        raise ValueError("data.jsonl_path is required when source='jsonl'")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"JSONL not found: {path}")

    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {e}") from e
            if not isinstance(row, dict):
                raise TypeError(f"Line {lineno} must be a JSON object, got {type(row)}")
            try:
                records.append(row_to_input_target(row, cfg))
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e

    logger.info(
        "Loaded %d rows from %s (layout=%s)",
        len(records),
        path,
        cfg.local_layout,
    )
    return records
