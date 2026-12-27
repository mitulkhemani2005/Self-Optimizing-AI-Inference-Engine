import os
from contextlib import asynccontextmanager
from enum import StrEnum
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "Bert-Tiny-Task-Classification-Model"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "train" / "model" / MODEL_NAME
MAX_LENGTH = 256  # Matches the tokenizer settings used for fine-tuning.


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class PredictionInput(BaseModel):
    prompt: str = Field(examples=["What is seven plus five?"])
    context: str | None = None

    @field_validator("prompt")
    @classmethod
    def require_nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must contain text.")
        return value


class Prediction(BaseModel):
    label_id: int
    label: Difficulty
    confidence: float
    probabilities: dict[Difficulty, float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("CORTEX_MODEL_PATH", DEFAULT_MODEL_PATH)).resolve()
    if not model_path.is_dir():
        raise RuntimeError(f"Model directory not found at {model_path}. Set CORTEX_MODEL_PATH to the local export.")

    app.state.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True
    ).eval()
    if model.config.id2label != dict(enumerate(Difficulty)):
        raise RuntimeError(f"Expected a model with easy, medium, and hard labels at {model_path}.")
    app.state.model = model
    yield


app = FastAPI(title="Cortex AI Prompt Difficulty API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionInput, request: Request) -> Prediction:
    model = request.app.state.model
    tokenizer = request.app.state.tokenizer
    prompt = payload.prompt
    if payload.context:
        prompt = f"{prompt}\n\nContext: {payload.context}"
    inputs = tokenizer(
        prompt,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        scores = torch.softmax(logits, dim=-1).tolist()

    label_id = max(range(len(scores)), key=scores.__getitem__)
    labels = list(Difficulty)
    return Prediction(
        label_id=label_id,
        label=labels[label_id],
        confidence=scores[label_id],
        probabilities=dict(zip(labels, scores, strict=True)),
    )
