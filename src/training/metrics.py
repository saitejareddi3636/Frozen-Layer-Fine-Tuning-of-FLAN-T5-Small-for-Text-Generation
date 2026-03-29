"""Seq2seq evaluation metrics (ROUGE; optional BLEU)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def compute_rouge_string_level(
    predictions: list[str],
    references: list[str],
) -> dict[str, float]:
    import evaluate

    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    rouge = evaluate.load("rouge")
    preds = [p.strip() for p in predictions]
    refs = [r.strip() for r in references]
    rouge_out = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    return {str(k): round(_rouge_score_to_float(v), 6) for k, v in rouge_out.items()}


def _rouge_score_to_float(value: Any) -> float:
    if hasattr(value, "mid") and hasattr(value.mid, "fmeasure"):
        return float(value.mid.fmeasure)
    if isinstance(value, (int, float)):
        return float(value)
    return float(value)


def build_compute_metrics(
    tokenizer: Any,
    *,
    use_bleu: bool = False,
) -> Callable[..., dict[str, float]]:
    import evaluate

    rouge = evaluate.load("rouge")
    bleu_metric = evaluate.load("bleu") if use_bleu else None

    def compute_metrics(eval_pred: tuple[Any, Any]) -> dict[str, float]:
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        result: dict[str, float] = {}
        rouge_out = rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )
        for k, v in rouge_out.items():
            result[str(k)] = round(_rouge_score_to_float(v), 6)

        if bleu_metric is not None:
            bleu_out = bleu_metric.compute(
                predictions=decoded_preds,
                references=[[r] for r in decoded_labels],
            )
            result["bleu"] = round(float(bleu_out["bleu"]), 6)

        return result

    return compute_metrics
