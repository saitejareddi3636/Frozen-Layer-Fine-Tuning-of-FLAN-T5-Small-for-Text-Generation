#!/usr/bin/env python3
"""Run fine-tuning from the repository root: python scripts/run_train.py ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ProjectConfig, default_config
from src.data.cli import add_local_dataset_args, apply_local_dataset_cli
from src.training.train import run_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune FLAN-T5 with partial freezing (CPU-friendly defaults).")
    p.add_argument("--output-dir", type=Path, default=None, help="Checkpoint and metrics directory")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--train-batch-size", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--max-input-length", type=int, default=None)
    p.add_argument("--max-target-length", type=int, default=None)
    p.add_argument("--freezing-strategy", choices=("lm_head_only", "last_decoder", "last_encoder_decoder"), default=None)
    p.add_argument("--data-source", choices=("huggingface", "jsonl"), default=None)
    p.add_argument("--hf-max-samples", type=int, default=None)
    p.add_argument("--jsonl-path", type=Path, default=None)
    add_local_dataset_args(p)
    p.add_argument("--hf-dataset", type=str, default=None, help="Hugging Face dataset name (non-samsum loads generic columns).")
    p.add_argument("--prompt-template", type=str, default=None, help="Prompt template name from prompt_formatting.DEFAULT_TEMPLATES")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-overwrite-output", action="store_true", help="Fail if output_dir is non-empty")
    p.add_argument("--use-bleu", action="store_true", help="Include BLEU in eval (slower downloads)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg: ProjectConfig = default_config()

    if args.output_dir is not None:
        cfg.training.output_dir = args.output_dir
    if args.epochs is not None:
        cfg.training.num_train_epochs = args.epochs
    if args.train_batch_size is not None:
        cfg.training.per_device_train_batch_size = args.train_batch_size
    if args.eval_batch_size is not None:
        cfg.training.per_device_eval_batch_size = args.eval_batch_size
    if args.learning_rate is not None:
        cfg.training.learning_rate = args.learning_rate
    if args.max_input_length is not None:
        cfg.training.max_input_length = args.max_input_length
    if args.max_target_length is not None:
        cfg.training.max_target_length = args.max_target_length
    if args.freezing_strategy is not None:
        cfg.model.freezing_strategy = args.freezing_strategy
    if args.data_source is not None:
        cfg.data.source = args.data_source
    if args.hf_max_samples is not None:
        cfg.data.hf_max_samples = args.hf_max_samples
    if args.jsonl_path is not None:
        cfg.data.jsonl_path = Path(args.jsonl_path)
    apply_local_dataset_cli(cfg.data, args)
    if args.hf_dataset is not None:
        cfg.data.hf_dataset_name = args.hf_dataset
    if args.prompt_template is not None:
        cfg.prompt.template_name = args.prompt_template
    if args.seed is not None:
        cfg.training.seed = args.seed
        cfg.data.random_seed = args.seed
    if args.no_overwrite_output:
        cfg.training.overwrite_output_dir = False
    if args.use_bleu:
        cfg.training.use_bleu = True

    run_training(cfg)


if __name__ == "__main__":
    main()
