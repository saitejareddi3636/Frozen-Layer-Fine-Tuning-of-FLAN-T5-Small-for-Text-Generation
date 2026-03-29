"""API and predict validation tests (no full model download)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from src.api.main import app
from src.inference.predict import predict


def test_health() -> None:
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


@patch("src.api.main.predict")
def test_predict_endpoint(mock_predict: object) -> None:
    mock_predict.return_value = "mocked output"
    client = TestClient(app)
    r = client.post("/predict", json={"text": "hello world", "model_type": "base"})
    assert r.status_code == 200
    body = r.json()
    assert body["generated_text"] == "mocked output"
    assert body["model_type"] == "base"


def test_predict_empty_text_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        predict("   ", model_type="base")


def test_predict_invalid_model_type() -> None:
    with pytest.raises(ValueError, match="model_type"):
        predict("hello", model_type="not_a_kind")  # type: ignore[arg-type]


def test_predict_request_validation() -> None:
    client = TestClient(app)
    r = client.post("/predict", json={"text": "", "model_type": "finetuned"})
    assert r.status_code == 422
