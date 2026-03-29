"""Load-once inference for base or fine-tuned checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch

from src.config import ProjectConfig, default_config
from src.data.prompt_formatting import build_encoder_text
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)

ModelKind = Literal["base", "finetuned"]

_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()


def _resolve_checkpoint(model_type: ModelKind, project: ProjectConfig) -> str:
    if model_type == "base":
        return project.model.model_name_or_path
    if model_type == "finetuned":
        p = Path(project.training.output_dir).resolve()
        if not p.is_dir():
            raise FileNotFoundError(
                f"Fine-tuned checkpoint not found at {p}. Train first or set training.output_dir."
            )
        return str(p)
    raise ValueError("model_type must be 'base' or 'finetuned'")


def _resolve_tokenizer_for_inference(model_type: ModelKind, project: ProjectConfig) -> str:
    if model_type == "base":
        return project.model.model_name_or_path
    ft = Path(project.training.output_dir).resolve()
    if ft.is_dir() and (ft / "tokenizer_config.json").is_file():
        return str(ft)
    return project.model.model_name_or_path


def _get_model_and_tokenizer(model_type: ModelKind, project: ProjectConfig) -> tuple[Any, Any]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    ckpt = _resolve_checkpoint(model_type, project)
    key = f"{model_type}:{ckpt}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    logger.info("Loading model %s from %s", model_type, ckpt)
    tokenizer = AutoTokenizer.from_pretrained(_resolve_tokenizer_for_inference(model_type, project))
    model = AutoModelForSeq2SeqLM.from_pretrained(ckpt)
    model.eval()
    _MODEL_CACHE[key] = (model, tokenizer)
    return model, tokenizer


def predict(
    text: str,
    model_type: str = "finetuned",
    *,
    project: ProjectConfig | None = None,
    max_new_tokens: int | None = None,
    num_beams: int | None = None,
    temperature: float | None = None,
) -> str:
    if not text or not str(text).strip():
        raise ValueError("text must be a non-empty string")

    kind: ModelKind
    if model_type not in ("base", "finetuned"):
        raise ValueError("model_type must be 'base' or 'finetuned'")
    kind = model_type  # type: ignore[assignment]

    project = project or default_config()
    inf = project.inference
    tr = project.training

    m_new = inf.max_new_tokens if max_new_tokens is None else max_new_tokens
    m_beams = inf.num_beams if num_beams is None else num_beams
    temp = inf.temperature if temperature is None else temperature

    record = {"input": text.strip(), "target": ""}
    encoder_text = build_encoder_text(record, project.prompt)

    model, tokenizer = _get_model_and_tokenizer(kind, project)
    enc = tokenizer(
        encoder_text,
        return_tensors="pt",
        truncation=True,
        max_length=tr.max_input_length,
    )

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": m_new,
        "num_beams": m_beams,
    }
    if inf.do_sample:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = max(temp, 1e-5)
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        out = model.generate(**enc, **gen_kwargs)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    return decoded
