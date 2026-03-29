"""Load tokenizer and conditional generation model."""

from __future__ import annotations

from typing import Any

from src.config import ModelConfig
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)


def load_tokenizer(model_name_or_path: str) -> Any:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load tokenizer from {model_name_or_path!r}: {e}"
        ) from e
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_model_for_seq2seq(
    model_name_or_path: str,
    *,
    torch_dtype: Any | None = None,
) -> Any:
    from transformers import AutoModelForSeq2SeqLM

    kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path, **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model from {model_name_or_path!r}: {e}"
        ) from e
    return model


def load_model_and_tokenizer(cfg: ModelConfig) -> tuple[Any, Any]:
    name = cfg.model_name_or_path
    logger.info("Loading model and tokenizer: %s", name)
    tokenizer = load_tokenizer(name)
    model = load_model_for_seq2seq(name)
    return model, tokenizer
