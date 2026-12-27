import os
from contextlib import asynccontextmanager
from enum import StrEnum
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from generation import Provider, ProviderError, Route, generate_answer


MODEL_NAME = "Bert-Tiny-Task-Classification-Model"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "train" / "model" / MODEL_NAME
WEB_PATH = Path(__file__).resolve().parent / "web"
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


class GeneratedAnswer(BaseModel):
    classification: Prediction
    route: Route
    answer: str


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
    app.state.routes = {
        Difficulty.EASY: Route(tier="low", provider=Provider.OLLAMA, model="gemma3:270m"),
        Difficulty.MEDIUM: Route(tier="medium", provider=Provider.GROQ, model="qwen/qwen3.8-27b"),
        Difficulty.HARD: Route(
            tier="high", provider=Provider.GEMINI, model=os.environ.get("CORTEX_GEMINI_MODEL", "gemini-3.8-flash")
        ),
    }
    yield


app = FastAPI(title="Cortex AI Prompt Router", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB_PATH), name="assets")


@app.get("/", include_in_schema=False)
def web_app() -> FileResponse:
    return FileResponse(WEB_PATH / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictionInput, request: Request) -> Prediction:
    return classify(request.app, prompt_text(payload))


@app.get("/routes")
def routes(request: Request) -> dict[Difficulty, Route]:
    return request.app.state.routes


@app.post("/generate")
def generate(
    payload: PredictionInput,
    request: Request,
    response: Response,
    x_groq_api_key: str | None = Header(default=None),
    x_gemini_api_key: str | None = Header(default=None),
) -> GeneratedAnswer:
    prompt = prompt_text(payload)
    classification = classify(request.app, prompt)
    route = request.app.state.routes[classification.label]
    api_key = {Provider.GROQ: x_groq_api_key, Provider.GEMINI: x_gemini_api_key}.get(route.provider)
    try:
        answer = generate_answer(route, prompt, api_key)
    except ProviderError as error:
        raise HTTPException(
            status_code=error.status,
            detail={
                "code": error.code,
                "message": str(error),
                "route": route.model_dump(),
                "difficulty": classification.label,
            },
            headers={"Cache-Control": "no-store"},
        ) from None

    response.headers["Cache-Control"] = "no-store"
    return GeneratedAnswer(classification=classification, route=route, answer=answer)


def prompt_text(payload: PredictionInput) -> str:
    if payload.context:
        return f"{payload.prompt}\n\nContext: {payload.context}"
    return payload.prompt


def classify(app: FastAPI, prompt: str) -> Prediction:
    model = app.state.model
    tokenizer = app.state.tokenizer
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
