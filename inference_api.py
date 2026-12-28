from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator

from bert_classifier import BertClassifier
from inference_orchestrator import GeneratedAnswer, InferenceError, InferenceOrchestrator
from routing.decision import DecisionEngine
from routing.registry import load_config
from routing.scoring import Preferences, Preset, Weights
from routing.types import Difficulty, Prediction, Provider, Route


WEB_PATH = Path(__file__).resolve().parent / "web"
Capability = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)]


class PredictionInput(BaseModel):
    prompt: str = Field(examples=["What is the capital of France?"])
    context: str | None = None

    @field_validator("prompt")
    @classmethod
    def require_nonblank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must contain text.")
        return value


class GenerationInput(PredictionInput):
    preferences: Preferences | None = None
    required_capabilities: set[Capability] = Field(default_factory=set)


class RoutingSettings(BaseModel):
    default_preset: Preset
    presets: dict[Preset, Weights]


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    classifier = BertClassifier(config.probability_temperature)
    app.state.classifier = classifier
    app.state.orchestrator = InferenceOrchestrator(classifier, DecisionEngine(config))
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
    return request.app.state.classifier.predict(prompt_text(payload))


@app.get("/routes")
def routes(request: Request) -> dict[Difficulty, Route]:
    return {model.difficulty: model.route for model in request.app.state.orchestrator.engine.models}


@app.get("/routing-settings")
def routing_settings(request: Request) -> RoutingSettings:
    config = request.app.state.orchestrator.engine.config
    return RoutingSettings(default_preset=config.default_preset, presets={
        preset: weights.normalized() for preset, weights in config.presets.items()
    })


@app.post("/generate")
def generate(
    payload: GenerationInput,
    request: Request,
    response: Response,
    x_groq_api_key: str | None = Header(default=None),
    x_gemini_api_key: str | None = Header(default=None),
) -> GeneratedAnswer:
    try:
        result = request.app.state.orchestrator.answer(
            prompt_text(payload),
            payload.preferences,
            {Provider.GROQ: x_groq_api_key, Provider.GEMINI: x_gemini_api_key},
            {"text"} | payload.required_capabilities,
        )
    except InferenceError as error:
        headers = {"Cache-Control": "no-store"}
        if error.error.retry_after_seconds is not None:
            headers["Retry-After"] = str(error.error.retry_after_seconds)
        raise HTTPException(
            status_code=error.error.status, detail=jsonable_encoder(error.detail), headers=headers,
        ) from None

    response.headers["Cache-Control"] = "no-store"
    return result


def prompt_text(payload: PredictionInput) -> str:
    if payload.context:
        return f"{payload.prompt}\n\nContext: {payload.context}"
    return payload.prompt
