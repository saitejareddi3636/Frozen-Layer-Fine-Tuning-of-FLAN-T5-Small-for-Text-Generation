"""Tests for frozen partial fine-tuning (no checkpoint download)."""

from __future__ import annotations

import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from src.modeling.freezing import apply_freezing_strategy, freeze_all_parameters


def _tiny_t5() -> T5ForConditionalGeneration:
    cfg = T5Config(
        vocab_size=128,
        d_model=32,
        d_ff=64,
        d_kv=8,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=4,
    )
    return T5ForConditionalGeneration(cfg)


def _any_trainable(module: torch.nn.Module) -> bool:
    return any(p.requires_grad for p in module.parameters())


def test_freeze_all_disables_grads() -> None:
    m = _tiny_t5()
    freeze_all_parameters(m)
    assert not any(p.requires_grad for p in m.parameters())


def test_lm_head_only_strategy() -> None:
    m = _tiny_t5()
    apply_freezing_strategy(m, "lm_head_only")
    assert _any_trainable(m.lm_head)
    assert not _any_trainable(m.encoder.block[0])
    assert not _any_trainable(m.decoder.block[0])


def test_last_decoder_strategy() -> None:
    m = _tiny_t5()
    apply_freezing_strategy(m, "last_decoder")
    assert _any_trainable(m.lm_head)
    assert _any_trainable(m.decoder.block[-1])
    assert not _any_trainable(m.encoder.block[-1])
    assert not _any_trainable(m.encoder.block[0])


def test_last_encoder_decoder_strategy() -> None:
    m = _tiny_t5()
    apply_freezing_strategy(m, "last_encoder_decoder")
    assert _any_trainable(m.lm_head)
    assert _any_trainable(m.encoder.block[-1])
    assert _any_trainable(m.decoder.block[-1])
    assert not _any_trainable(m.encoder.block[0])


def test_unknown_strategy_raises() -> None:
    m = _tiny_t5()
    with pytest.raises(ValueError, match="Unknown freezing strategy"):
        apply_freezing_strategy(m, "invalid_strategy")  # type: ignore[arg-type]
