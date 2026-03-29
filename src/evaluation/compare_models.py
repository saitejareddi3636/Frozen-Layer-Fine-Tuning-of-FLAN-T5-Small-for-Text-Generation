"""Compare base vs fine-tuned seq2seq models with ROUGE on the same split."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch

from src.config import ProjectConfig, default_config
from src.data.prompt_formatting import build_encoder_text
from src.training.metrics import compute_rouge_string_level
from src.utils.io import ensure_dir, write_json
from src.utils.logging_utils import setup_logging

logger = setup_logging(name=__name__)

SplitName = Literal["validation", "test"]


def _load_eval_records(
    project: ProjectConfig,
    split: SplitName,
    max_samples: int | None,
) -> list[dict[str, str]]:
    from src.data.dataset_loader import load_raw_records
    from src.data.preprocess import preprocess_records, split_train_val_test

    raw = load_raw_records(project.data)
    cleaned = preprocess_records(raw, project.data)
    splits = split_train_val_test(cleaned, project.data)
    if split not in splits:
        raise ValueError(f"Unknown split: {split!r}")
    rows: list[dict[str, str]] = splits[split]
    if max_samples is not None:
        rows = rows[: max(0, max_samples)]
    if not rows:
        raise ValueError(f"No rows available for split={split!r}")
    return rows


def _resolve_tokenizer_source(project: ProjectConfig, finetuned_path: Path) -> str:
    cfg_path = finetuned_path / "tokenizer_config.json"
    if finetuned_path.is_dir() and cfg_path.is_file():
        return str(finetuned_path.resolve())
    return project.model.model_name_or_path


def _load_tokenizer(from_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(from_path)


def _load_model_only(from_path: str) -> Any:
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(from_path)
    model.eval()
    return model


def _encoder_texts_for_records(records: list[dict[str, str]], project: ProjectConfig) -> list[str]:
    return [build_encoder_text(r, project.prompt) for r in records]


@torch.inference_mode()
def _generate_batch(
    model: Any,
    tokenizer: Any,
    encoder_texts: list[str],
    project: ProjectConfig,
) -> list[str]:
    inf = project.inference
    tr = project.training
    enc = tokenizer(
        encoder_texts,
        padding=True,
        truncation=True,
        max_length=tr.max_input_length,
        return_tensors="pt",
    )
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": inf.max_new_tokens,
        "num_beams": inf.num_beams,
    }
    if inf.do_sample:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = max(inf.temperature, 1e-5)
    else:
        gen_kwargs["do_sample"] = False

    outs = model.generate(**enc, **gen_kwargs)
    return tokenizer.batch_decode(outs, skip_special_tokens=True)


def generate_for_model(
    model: Any,
    tokenizer: Any,
    encoder_texts: list[str],
    project: ProjectConfig,
    *,
    batch_size: int = 4,
) -> list[str]:
    out: list[str] = []
    for i in range(0, len(encoder_texts), batch_size):
        chunk = encoder_texts[i : i + batch_size]
        out.extend(_generate_batch(model, tokenizer, chunk, project))
    return [s.strip() for s in out]


def build_side_by_side_rows(
    project: ProjectConfig,
    *,
    split: SplitName = "test",
    max_samples: int | None = 50,
    finetuned_path: Path | None = None,
    batch_size: int = 4,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    finetuned_path = Path(finetuned_path or project.training.output_dir).resolve()
    if not finetuned_path.is_dir():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint directory not found: {finetuned_path}. Train first or pass --finetuned-path."
        )

    records = _load_eval_records(project, split, max_samples)
    references = [r["target"] for r in records]
    encoder_texts = _encoder_texts_for_records(records, project)

    tok_src = _resolve_tokenizer_source(project, finetuned_path)
    logger.info("Loading tokenizer from %s", tok_src)
    tokenizer = _load_tokenizer(tok_src)

    base_model = _load_model_only(project.model.model_name_or_path)
    ft_model = _load_model_only(str(finetuned_path))

    base_preds = generate_for_model(
        base_model, tokenizer, encoder_texts, project, batch_size=batch_size
    )
    ft_preds = generate_for_model(
        ft_model, tokenizer, encoder_texts, project, batch_size=batch_size
    )

    base_rouge = compute_rouge_string_level(base_preds, references)
    ft_rouge = compute_rouge_string_level(ft_preds, references)

    rows: list[dict[str, str]] = []
    for rec, ref, bp, fp in zip(records, references, base_preds, ft_preds, strict=True):
        rows.append(
            {
                "input": rec["input"],
                "reference": ref,
                "base_output": bp,
                "finetuned_output": fp,
            }
        )

    summary: dict[str, Any] = {
        "split": split,
        "n_samples": len(rows),
        "base_model": project.model.model_name_or_path,
        "finetuned_path": str(finetuned_path),
        "rouge_base": base_rouge,
        "rouge_finetuned": ft_rouge,
        "rouge_delta": {
            k: round(ft_rouge[k] - base_rouge[k], 6)
            for k in base_rouge
            if k in ft_rouge
        },
    }
    return rows, summary


def compare_models(
    project: ProjectConfig | None = None,
    *,
    split: SplitName = "test",
    max_samples: int | None = 50,
    finetuned_path: Path | None = None,
    output_json: Path | None = None,
    batch_size: int = 4,
) -> dict[str, Any]:
    project = project or default_config()
    project.ensure_directories()

    rows, summary = build_side_by_side_rows(
        project,
        split=split,
        max_samples=max_samples,
        finetuned_path=finetuned_path,
        batch_size=batch_size,
    )
    summary["samples_preview"] = rows[: min(5, len(rows))]

    out_path = output_json or (project.paths.artifacts_reports / "model_comparison.json")
    ensure_dir(Path(out_path).parent)
    write_json(out_path, summary)
    logger.info("Wrote comparison report to %s", out_path)
    return summary
