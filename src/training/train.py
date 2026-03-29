"""Training pipeline: data → tokenize → Seq2SeqTrainer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import DatasetDict

from src.config import ProjectConfig, default_config, project_config_to_dict
from src.data.dataset_loader import load_raw_records
from src.data.preprocess import preprocess_records, records_to_hf_dataset, split_train_val_test
from src.data.prompt_formatting import build_encoder_text
from src.modeling.freezing import apply_freezing_strategy, save_trainable_params_report
from src.modeling.model_factory import load_model_and_tokenizer
from src.training.trainer_factory import (
    build_data_collator,
    build_seq2seq_training_args,
    build_seq2seq_trainer,
)
from src.utils.io import write_json
from src.utils.logging_utils import setup_logging
from src.utils.seed import set_seed

logger = setup_logging(name=__name__)


def _encode_targets(tokenizer: Any, targets: list[str], max_target_length: int) -> dict[str, Any]:
    try:
        return tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
        )
    except TypeError:
        return tokenizer(
            targets,
            max_length=max_target_length,
            truncation=True,
        )


def _tokenize_batch(
    examples: dict[str, list],
    tokenizer: Any,
    prompt_cfg: Any,
    max_input_length: int,
    max_target_length: int,
) -> dict[str, Any]:
    rows = [
        {"input": inp, "target": tgt}
        for inp, tgt in zip(examples["input"], examples["target"], strict=True)
    ]
    sources = [build_encoder_text(r, prompt_cfg) for r in rows]

    model_inputs = tokenizer(
        sources,
        max_length=max_input_length,
        truncation=True,
    )
    labels = _encode_targets(tokenizer, list(examples["target"]), max_target_length)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def build_tokenized_datasets(project: ProjectConfig, tokenizer: Any) -> DatasetDict:
    raw = load_raw_records(project.data)
    cleaned = preprocess_records(raw, project.data)
    splits = split_train_val_test(cleaned, project.data)
    ds = records_to_hf_dataset(splits)

    if len(ds["train"]) == 0:
        raise ValueError("Train split is empty after preprocessing.")

    tc = project.training
    pc = project.prompt

    def _map_fn(batch: dict[str, list]) -> dict[str, Any]:
        return _tokenize_batch(
            batch,
            tokenizer,
            pc,
            tc.max_input_length,
            tc.max_target_length,
        )

    tokenized = ds.map(
        _map_fn,
        batched=True,
        remove_columns=ds["train"].column_names,
        desc="Tokenizing",
    )
    return tokenized


def run_training(project: ProjectConfig | None = None) -> dict[str, Any]:
    project = project or default_config()
    project.ensure_directories()
    set_seed(project.training.seed)

    output_dir = Path(project.training.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(output_dir / "training_config.json", project_config_to_dict(project))

    model, tokenizer = load_model_and_tokenizer(project.model)
    apply_freezing_strategy(model, project.model.freezing_strategy)
    trainable_summary = save_trainable_params_report(
        model,
        project.model.freezing_strategy,
        project=project,
    )
    write_json(output_dir / "trainable_params.json", trainable_summary)

    tokenized = build_tokenized_datasets(project, tokenizer)
    train_ds = tokenized["train"]
    eval_ds = tokenized["validation"]
    if len(eval_ds) == 0:
        raise ValueError("Validation split is empty; add data or adjust split ratios.")

    training_args = build_seq2seq_training_args(project.training, output_dir)
    data_collator = build_data_collator(tokenizer, model)
    trainer = build_seq2seq_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        training_args=training_args,
        data_collator=data_collator,
        training_cfg=project.training,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    metrics_payload: dict[str, Any] = {
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "log_history": trainer.state.log_history,
    }
    write_json(output_dir / "metrics.json", metrics_payload)
    write_json(project.paths.artifacts_reports / "training_metrics.json", metrics_payload)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    logger.info("Saved model, tokenizer, and metrics under %s", output_dir)
    return metrics_payload
