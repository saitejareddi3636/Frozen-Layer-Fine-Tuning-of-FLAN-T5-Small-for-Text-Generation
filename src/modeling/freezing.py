"""Freeze / unfreeze T5 (FLAN-T5) parameters by strategy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn

from src.config import FreezingStrategy, PathsConfig, ProjectConfig
from src.utils.io import ensure_dir, write_json
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)

REPORT_FILENAME = "trainable_params.json"


def freeze_all_parameters(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def _unfreeze_module(module: nn.Module | None) -> None:
    if module is None:
        return
    for p in module.parameters():
        p.requires_grad = True


def apply_freezing_strategy(model: nn.Module, strategy: FreezingStrategy) -> None:
    freeze_all_parameters(model)

    if not hasattr(model, "encoder") or not hasattr(model, "decoder"):
        raise TypeError("Model must expose .encoder and .decoder (e.g. T5ForConditionalGeneration)")

    enc = model.encoder
    dec = model.decoder

    if strategy == "lm_head_only":
        _unfreeze_module(getattr(model, "lm_head", None))
    elif strategy == "last_decoder":
        _unfreeze_module(dec.block[-1])
        _unfreeze_module(getattr(dec, "final_layer_norm", None))
        _unfreeze_module(getattr(model, "lm_head", None))
    elif strategy == "last_encoder_decoder":
        _unfreeze_module(enc.block[-1])
        _unfreeze_module(dec.block[-1])
        _unfreeze_module(getattr(dec, "final_layer_norm", None))
        _unfreeze_module(getattr(model, "lm_head", None))
    else:
        raise ValueError(f"Unknown freezing strategy: {strategy!r}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def parameter_summary(model: nn.Module, strategy: FreezingStrategy) -> dict[str, Any]:
    total, trainable = count_parameters(model)
    pct = (100.0 * trainable / total) if total else 0.0
    return {
        "strategy": strategy,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_percent": round(pct, 6),
    }


def log_parameter_summary(model: nn.Module, strategy: FreezingStrategy) -> dict[str, Any]:
    summary = parameter_summary(model, strategy)
    logger.info(
        "Parameters total=%s trainable=%s (%.4f%%)",
        summary["total_parameters"],
        summary["trainable_parameters"],
        summary["trainable_percent"],
    )
    return summary


def save_trainable_params_report(
    model: nn.Module,
    strategy: FreezingStrategy,
    *,
    reports_dir: Path | None = None,
    paths: PathsConfig | None = None,
    project: ProjectConfig | None = None,
) -> dict[str, Any]:
    if reports_dir is None:
        if project is not None:
            reports_dir = project.paths.artifacts_reports
        elif paths is not None:
            reports_dir = paths.artifacts_reports
        else:
            raise ValueError("Provide reports_dir, project.paths, or paths")

    summary = parameter_summary(model, strategy)
    out = reports_dir / REPORT_FILENAME
    ensure_dir(reports_dir)
    write_json(out, summary)
    logger.info("Wrote trainable parameter summary to %s", out)
    return summary
