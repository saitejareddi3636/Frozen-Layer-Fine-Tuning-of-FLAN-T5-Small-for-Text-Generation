#!/usr/bin/env python3
"""Compare base vs fine-tuned model ROUGE on a data split. Run from repo root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig, default_config
from src.data.cli import add_local_dataset_args, apply_local_dataset_cli
from src.evaluation.compare_models import compare_models


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ROUGE comparison: base vs fine-tuned on the same examples.")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Max examples per split; use 0 for no limit (all rows in the split).",
    )
    p.add_argument("--finetuned-path", type=Path, default=None, help="Fine-tuned checkpoint directory")
    p.add_argument("--output-json", type=Path, default=None, help="Defaults to artifacts/reports/model_comparison.json")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--data-source", choices=("huggingface", "jsonl"), default=None)
    p.add_argument("--jsonl-path", type=Path, default=None)
    add_local_dataset_args(p)
    p.add_argument("--hf-max-samples", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg: ProjectConfig = default_config()
    if args.data_source is not None:
        cfg.data.source = args.data_source
    if args.jsonl_path is not None:
        cfg.data.jsonl_path = Path(args.jsonl_path)
    apply_local_dataset_cli(cfg.data, args)
    if args.hf_max_samples is not None:
        cfg.data.hf_max_samples = args.hf_max_samples

    max_samples = args.max_samples if args.max_samples > 0 else None
    summary = compare_models(
        cfg,
        split=args.split,
        max_samples=max_samples,
        finetuned_path=args.finetuned_path,
        output_json=args.output_json,
        batch_size=args.batch_size,
    )
    print("rouge_base:", summary.get("rouge_base"))
    print("rouge_finetuned:", summary.get("rouge_finetuned"))
    print("rouge_delta:", summary.get("rouge_delta"))


if __name__ == "__main__":
    main()
