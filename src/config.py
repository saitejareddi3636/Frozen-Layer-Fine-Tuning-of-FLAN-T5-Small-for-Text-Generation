"""Central configuration for paths, model, data, and training defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]

FreezingStrategy = Literal["lm_head_only", "last_decoder", "last_encoder_decoder"]
DatasetSource = Literal["huggingface", "jsonl"]
LocalLayout = Literal["flat", "faq"]


@dataclass
class PathsConfig:
    repo_root: Path = REPO_ROOT
    data_raw: Path = field(default_factory=lambda: REPO_ROOT / "data" / "raw")
    data_processed: Path = field(default_factory=lambda: REPO_ROOT / "data" / "processed")
    artifacts_models: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "models")
    artifacts_reports: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "reports")
    artifacts_figures: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "figures")


@dataclass
class ModelConfig:
    model_name_or_path: str = "google/flan-t5-small"
    freezing_strategy: FreezingStrategy = "last_decoder"


@dataclass
class DataConfig:
    source: DatasetSource = "huggingface"
    hf_dataset_name: str = "samsum"
    hf_dataset_config: str | None = None
    hf_split: str = "train"
    hf_max_samples: int | None = 2000
    jsonl_path: Path | None = None
    local_layout: LocalLayout = "flat"
    jsonl_input_key: str = "input"
    jsonl_target_key: str = "target"
    faq_question_key: str = "question"
    faq_answer_key: str = "answer"
    faq_context_key: str | None = "context"
    faq_input_template: str | None = None
    max_input_chars: int = 2000
    max_target_chars: int = 512
    min_input_chars: int = 3
    min_target_chars: int = 1
    train_ratio: float = 0.85
    val_ratio: float = 0.10
    test_ratio: float = 0.05
    random_seed: int = 42


@dataclass
class PromptConfig:
    template_name: str = "instruction_summarize_dialogue"
    custom_template: str | None = None


@dataclass
class InferenceConfig:
    max_new_tokens: int = 64
    num_beams: int = 1
    temperature: float = 1.0
    do_sample: bool = False


@dataclass
class TrainingConfig:
    output_dir: Path | None = None
    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    learning_rate: float = 5e-5
    max_input_length: int = 128
    max_target_length: int = 64
    warmup_ratio: float = 0.05
    logging_steps: int = 50
    save_total_limit: int = 2
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_rougeL"
    greater_is_better: bool = True
    seed: int = 42
    predict_with_generate: bool = True
    generation_max_length: int | None = None
    generation_num_beams: int = 1
    dataloader_num_workers: int = 0
    use_bleu: bool = False
    report_to: str = "none"
    overwrite_output_dir: bool = True

    def __post_init__(self) -> None:
        if self.output_dir is None:
            self.output_dir = REPO_ROOT / "artifacts" / "models" / "finetuned_run"


@dataclass
class ProjectConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def ensure_directories(self) -> None:
        for p in (
            self.paths.data_raw,
            self.paths.data_processed,
            self.paths.artifacts_models,
            self.paths.artifacts_reports,
            self.paths.artifacts_figures,
        ):
            p.mkdir(parents=True, exist_ok=True)


def default_config() -> ProjectConfig:
    return ProjectConfig()


def project_config_to_dict(cfg: ProjectConfig) -> dict:
    from dataclasses import asdict

    def convert(obj: object) -> object:
        if isinstance(obj, Path):
            return str(obj.resolve())
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    return convert(asdict(cfg))
