"""Local JSONL layout: flat vs FAQ → input/target."""

from __future__ import annotations

import pytest

from src.config import DataConfig
from src.data.local_dataset import row_to_input_target


def test_flat_layout_maps_columns() -> None:
    cfg = DataConfig(local_layout="flat", jsonl_input_key="x", jsonl_target_key="y")
    row = {"x": " hello ", "y": " world "}
    out = row_to_input_target(row, cfg)
    assert out == {"input": "hello", "target": "world"}


def test_faq_layout_default_template_with_context() -> None:
    cfg = DataConfig(
        local_layout="faq",
        faq_question_key="question",
        faq_answer_key="answer",
        faq_context_key="context",
    )
    row = {"question": "Q?", "answer": "A.", "context": "CTX"}
    out = row_to_input_target(row, cfg)
    assert out["target"] == "A."
    assert "Q?" in out["input"]
    assert "CTX" in out["input"]


def test_faq_layout_no_context_column() -> None:
    cfg = DataConfig(
        local_layout="faq",
        faq_question_key="question",
        faq_answer_key="answer",
        faq_context_key=None,
    )
    row = {"question": "Only Q", "answer": "Only A"}
    out = row_to_input_target(row, cfg)
    assert out["input"] == "Only Q"
    assert out["target"] == "Only A"


def test_faq_custom_template_uses_extra_json_fields() -> None:
    cfg = DataConfig(
        local_layout="faq",
        faq_question_key="question",
        faq_answer_key="answer",
        faq_context_key=None,
        faq_input_template="{title}: {question}",
    )
    row = {"title": "FAQ", "question": "Hi?", "answer": "Yo"}
    out = row_to_input_target(row, cfg)
    assert out["input"] == "FAQ: Hi?"
    assert out["target"] == "Yo"


def test_faq_missing_required_key() -> None:
    cfg = DataConfig(local_layout="faq", faq_question_key="q", faq_answer_key="a")
    with pytest.raises(KeyError):
        row_to_input_target({"q": "x"}, cfg)
