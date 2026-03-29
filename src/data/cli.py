"""Shared CLI application for local JSONL / FAQ fields onto DataConfig."""

from __future__ import annotations

import argparse
from typing import Any

from src.config import DataConfig


def add_local_dataset_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--local-layout",
        choices=("flat", "faq"),
        default=None,
        help="JSONL mapping: flat=input/target columns; faq=question/answer/(context) → input/target.",
    )
    p.add_argument("--jsonl-input-key", default=None, help="Flat layout: encoder-side column name.")
    p.add_argument("--jsonl-target-key", default=None, help="Flat layout: label column name.")
    p.add_argument("--faq-question-key", default=None)
    p.add_argument("--faq-answer-key", default=None)
    p.add_argument(
        "--faq-context-key",
        default=None,
        help="FAQ optional context column; use --faq-no-context to disable.",
    )
    p.add_argument(
        "--faq-no-context",
        action="store_true",
        help="FAQ layout: do not read a context column.",
    )
    p.add_argument(
        "--faq-input-template",
        default=None,
        help="Optional format string; placeholders = JSON keys plus question, answer, context.",
    )


def apply_local_dataset_cli(data: DataConfig, args: Any) -> None:
    if getattr(args, "local_layout", None) is not None:
        data.local_layout = args.local_layout
    if getattr(args, "jsonl_input_key", None) is not None:
        data.jsonl_input_key = args.jsonl_input_key
    if getattr(args, "jsonl_target_key", None) is not None:
        data.jsonl_target_key = args.jsonl_target_key
    if getattr(args, "faq_question_key", None) is not None:
        data.faq_question_key = args.faq_question_key
    if getattr(args, "faq_answer_key", None) is not None:
        data.faq_answer_key = args.faq_answer_key
    if getattr(args, "faq_no_context", False):
        data.faq_context_key = None
    elif getattr(args, "faq_context_key", None) is not None:
        data.faq_context_key = args.faq_context_key
    if getattr(args, "faq_input_template", None) is not None:
        data.faq_input_template = args.faq_input_template
