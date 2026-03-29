"""Load raw records from Hugging Face datasets or local JSONL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import DataConfig
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)


def _normalize_keys(row: dict[str, Any], in_key: str, out_key: str) -> dict[str, str]:
    if in_key not in row or out_key not in row:
        raise KeyError(f"Row missing keys {in_key!r} or {out_key!r}: {row.keys()}")
    return {"input": str(row[in_key]).strip(), "target": str(row[out_key]).strip()}


def load_hf_records(cfg: DataConfig) -> list[dict[str, str]]:
    from datasets import load_dataset

    if cfg.hf_dataset_name.lower() == "samsum":
        split = cfg.hf_split or "train"
        try:
            ds = load_dataset("samsum", split=split)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Hugging Face dataset samsum split={split!r}: {e}"
            ) from e
        records: list[dict[str, str]] = []
        for i, row in enumerate(ds):
            if cfg.hf_max_samples is not None and i >= cfg.hf_max_samples:
                break
            records.append(
                {"input": str(row["dialogue"]).strip(), "target": str(row["summary"]).strip()}
            )
        logger.info("Loaded %d rows from samsum (%s)", len(records), split)
        return records

    config_name = cfg.hf_dataset_config
    try:
        if config_name:
            ds = load_dataset(cfg.hf_dataset_name, config_name, split=cfg.hf_split)
        else:
            ds = load_dataset(cfg.hf_dataset_name, split=cfg.hf_split)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load dataset {cfg.hf_dataset_name!r} split={cfg.hf_split!r}: {e}"
        ) from e

    records = []
    for i, row in enumerate(ds):
        if cfg.hf_max_samples is not None and i >= cfg.hf_max_samples:
            break
        in_key = cfg.jsonl_input_key
        out_key = cfg.jsonl_target_key
        if in_key not in row or out_key not in row:
            raise ValueError(
                f"Dataset row {i} missing keys {in_key!r} or {out_key!r}. "
                f"Set data.jsonl_input_key / jsonl_target_key to match column names."
            )
        records.append(_normalize_keys(row, in_key, out_key))
    logger.info("Loaded %d rows from %s", len(records), cfg.hf_dataset_name)
    return records


def load_jsonl_records(cfg: DataConfig) -> list[dict[str, str]]:
    from src.data.local_dataset import load_local_jsonl_records

    return load_local_jsonl_records(cfg)


def load_raw_records(cfg: DataConfig) -> list[dict[str, str]]:
    total = cfg.train_ratio + cfg.val_ratio + cfg.test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must sum to 1.0, got {total}"
        )

    if cfg.source == "huggingface":
        return load_hf_records(cfg)
    if cfg.source == "jsonl":
        return load_jsonl_records(cfg)
    raise ValueError(f"Unknown data source: {cfg.source!r}")
