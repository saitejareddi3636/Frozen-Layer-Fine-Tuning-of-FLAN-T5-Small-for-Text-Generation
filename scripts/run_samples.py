#!/usr/bin/env python3
"""Write side-by-side CSV (and optional human-eval template). Run from repo root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig, default_config
from src.data.cli import add_local_dataset_args, apply_local_dataset_cli
from src.evaluation.generate_samples import generate_samples_csv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export base vs fine-tuned outputs to CSV.")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--max-samples", type=int, default=50, help="Use 0 for no limit.")
    p.add_argument("--finetuned-path", type=Path, default=None)
    p.add_argument("--output-csv", type=Path, default=None, help="Defaults to artifacts/reports/samples_comparison.csv")
    p.add_argument("--human-eval-csv", type=Path, default=None, help="Also write manual scoring template with same rows")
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
    path = generate_samples_csv(
        cfg,
        split=args.split,
        max_samples=max_samples,
        finetuned_path=args.finetuned_path,
        output_csv=args.output_csv,
        human_eval_csv=args.human_eval_csv,
        batch_size=args.batch_size,
    )
    print("Wrote:", path)


if __name__ == "__main__":
    main()
