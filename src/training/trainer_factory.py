"""Seq2SeqTrainer and training arguments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.config import TrainingConfig
from src.training.metrics import build_compute_metrics


def build_data_collator(tokenizer: Any, model: Any) -> Any:
    from transformers import DataCollatorForSeq2Seq

    return DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, padding=True)


def build_seq2seq_training_args(cfg: TrainingConfig, output_dir: Path) -> Any:
    from transformers import Seq2SeqTrainingArguments

    gen_max = cfg.generation_max_length if cfg.generation_max_length is not None else cfg.max_target_length

    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_total_limit=cfg.save_total_limit,
        eval_strategy=cfg.eval_strategy,
        save_strategy=cfg.save_strategy,
        load_best_model_at_end=cfg.load_best_model_at_end,
        metric_for_best_model=cfg.metric_for_best_model,
        greater_is_better=cfg.greater_is_better,
        predict_with_generate=cfg.predict_with_generate,
        generation_max_length=gen_max,
        generation_num_beams=cfg.generation_num_beams,
        fp16=False,
        bf16=False,
        report_to=cfg.report_to,
        overwrite_output_dir=cfg.overwrite_output_dir,
        dataloader_num_workers=cfg.dataloader_num_workers,
        seed=cfg.seed,
    )


def build_seq2seq_trainer(
    *,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any | None,
    training_args: Any,
    data_collator: Any,
    training_cfg: TrainingConfig,
) -> Any:
    from transformers import Seq2SeqTrainer

    compute_metrics: Callable[..., dict[str, float]] = build_compute_metrics(
        tokenizer,
        use_bleu=training_cfg.use_bleu,
    )

    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
