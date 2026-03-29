"""FastAPI service for CPU-friendly generation."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ProjectConfig, default_config
from src.inference.predict import predict

app = FastAPI(title="FLAN-T5 Frozen FT", version="1.0.0")


def get_project() -> ProjectConfig:
    return default_config()


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw task input (e.g. dialogue to summarize).")
    model_type: Literal["base", "finetuned"] = "finetuned"


class PredictResponse(BaseModel):
    model_type: Literal["base", "finetuned"]
    generated_text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(body: PredictRequest) -> PredictResponse:
    try:
        text = predict(body.text, model_type=body.model_type, project=get_project())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}") from e
    return PredictResponse(model_type=body.model_type, generated_text=text)
