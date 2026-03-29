"""Tests for instruction-style prompts."""

from __future__ import annotations

import pytest

from src.config import PromptConfig
from src.data.prompt_formatting import build_encoder_text, get_template


def test_summarize_dialogue_template() -> None:
    cfg = PromptConfig(template_name="instruction_summarize_dialogue")
    row = {"input": "A: Hi\nB: Hello", "target": "A greeting."}
    out = build_encoder_text(row, cfg)
    assert "Instruction:" in out
    assert "A: Hi" in out
    assert out.rstrip().endswith("Summary:")


def test_instruction_qa_template() -> None:
    cfg = PromptConfig(template_name="instruction_qa")
    row = {"input": "What is 2+2?", "target": "4"}
    out = build_encoder_text(row, cfg)
    assert "Question:" in out
    assert "What is 2+2?" in out
    assert "Context:" in out
    assert out.rstrip().endswith("Answer:")


def test_custom_template_with_extra_keys() -> None:
    cfg = PromptConfig(template_name="instruction_summarize", custom_template="CTX: {input}\nOUT:")
    out = build_encoder_text({"input": "x", "target": "y"}, cfg)
    assert "CTX: x" in out


def test_unknown_template_name_raises() -> None:
    cfg = PromptConfig(template_name="nonexistent_template")
    with pytest.raises(ValueError, match="Unknown template_name"):
        get_template(cfg)
