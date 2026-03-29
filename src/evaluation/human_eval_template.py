"""Create a CSV template for manual scoring of base vs fine-tuned outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io import ensure_dir
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)

HUMAN_EVAL_COLUMNS: list[str] = [
    "input",
    "reference",
    "base_output",
    "finetuned_output",
    "base_correctness",
    "tuned_correctness",
    "base_completeness",
    "tuned_completeness",
    "notes",
]


def write_human_eval_template(
    output_path: Path,
    *,
    rows: list[dict[str, Any]] | None = None,
) -> Path:
    ensure_dir(output_path.parent)
    if rows is None:
        df = pd.DataFrame(columns=HUMAN_EVAL_COLUMNS)
    else:
        normalized: list[dict[str, Any]] = []
        for row in rows:
            item = {c: "" for c in HUMAN_EVAL_COLUMNS}
            for k, v in row.items():
                if k in item:
                    item[k] = v
            normalized.append(item)
        df = pd.DataFrame(normalized, columns=HUMAN_EVAL_COLUMNS)
    df.to_csv(output_path, index=False)
    logger.info("Wrote human eval template (%d rows) to %s", len(df), output_path)
    return output_path
