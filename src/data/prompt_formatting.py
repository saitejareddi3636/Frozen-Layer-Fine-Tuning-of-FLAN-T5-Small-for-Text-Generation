"""Instruction-style prompts for FLAN-T5."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import PromptConfig


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    encoder_template: str

    def format_encoder(self, **kwargs: str) -> str:
        try:
            return self.encoder_template.format(**kwargs)
        except KeyError as e:
            raise KeyError(
                f"Template {self.name!r} missing placeholder: {e}. "
                f"Provided keys: {sorted(kwargs.keys())}"
            ) from e


DEFAULT_TEMPLATES: dict[str, PromptTemplate] = {
    "instruction_qa": PromptTemplate(
        name="instruction_qa",
        encoder_template=(
            "Instruction: Answer the question based on the provided context.\n"
            "Question: {question}\n"
            "Context: {context}\n"
            "Answer:"
        ),
    ),
    "instruction_summarize": PromptTemplate(
        name="instruction_summarize",
        encoder_template=(
            "Instruction: Summarize the following text in one or two sentences.\n"
            "Text:\n{input}\n"
            "Summary:"
        ),
    ),
    "instruction_summarize_dialogue": PromptTemplate(
        name="instruction_summarize_dialogue",
        encoder_template=(
            "Instruction: Summarize the conversation.\n"
            "Conversation:\n{input}\n"
            "Summary:"
        ),
    ),
}


def get_template(cfg: PromptConfig) -> PromptTemplate:
    if cfg.custom_template is not None:
        return PromptTemplate(name="custom", encoder_template=cfg.custom_template)
    if cfg.template_name not in DEFAULT_TEMPLATES:
        raise ValueError(
            f"Unknown template_name {cfg.template_name!r}. "
            f"Known: {sorted(DEFAULT_TEMPLATES)} or set prompt.custom_template."
        )
    return DEFAULT_TEMPLATES[cfg.template_name]


def build_encoder_text(record: dict[str, str], cfg: PromptConfig) -> str:
    template = get_template(cfg)
    inp = record["input"]

    if template.name == "instruction_qa":
        question = record.get("question", inp)
        context = record.get("context", "")
        return template.format_encoder(question=question, context=context)

    if template.name == "custom":
        keys = {k: str(v) for k, v in record.items()}
        return template.encoder_template.format(**keys)

    return template.format_encoder(input=inp)
