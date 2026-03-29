"""Export side-by-side base vs fine-tuned outputs to CSV."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from src.config import ProjectConfig, default_config
from src.evaluation.compare_models import build_side_by_side_rows
from src.evaluation.human_eval_template import write_human_eval_template
from src.utils.io import ensure_dir
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)

SplitName = Literal["validation", "test"]


def generate_samples_csv(
    project: ProjectConfig | None = None,
    *,
    split: SplitName = "test",
    max_samples: int | None = 50,
    finetuned_path: Path | None = None,
    output_csv: Path | None = None,
    human_eval_csv: Path | None = None,
    batch_size: int = 4,
) -> Path:
    project = project or default_config()
    project.ensure_directories()

    rows, _ = build_side_by_side_rows(
        project,
        split=split,
        max_samples=max_samples,
        finetuned_path=finetuned_path,
        batch_size=batch_size,
    )
    df = pd.DataFrame(rows)
    path = output_csv or (project.paths.artifacts_reports / "samples_comparison.csv")
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    logger.info("Wrote %d rows to %s", len(df), path)

    if human_eval_csv is not None:
        write_human_eval_template(human_eval_csv, rows=rows)

    return path
