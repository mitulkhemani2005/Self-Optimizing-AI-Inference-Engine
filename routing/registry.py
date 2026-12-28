import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from routing.scoring import AppliedPreferences, Preferences, Preset, Weights
from routing.types import Difficulty, Provider, Route


UnitInterval = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PositiveMetric = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonnegativeMetric = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quality_by_difficulty: dict[Difficulty, UnitInterval] = Field(default_factory=dict)
    average_latency_ms: PositiveMetric | None = None
    p95_latency_ms: PositiveMetric | None = None
    tokens_per_second: PositiveMetric | None = None
    sample_size: PositiveInt | None = None
    last_benchmark_at: datetime | None = None
    source: str | None = None


class Pricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_usd_per_million: NonnegativeMetric
    output_usd_per_million: NonnegativeMetric
    source: str = Field(min_length=1)


class ModelProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    context_window_tokens: PositiveInt
    max_output_tokens: PositiveInt | None = None
    capabilities: frozenset[str] = frozenset({"text"})
    enabled: bool = True
    benchmark: Benchmark = Field(default_factory=Benchmark)
    pricing: Pricing | None = None
    local_compute_usd_per_request: NonnegativeMetric | None = None


class RegisteredModel(BaseModel):
    difficulty: Difficulty
    route: Route
    profile: ModelProfile


DEFAULT_PRESETS = {
    Preset.BALANCED: Weights(quality=0.50, latency=0.25, cost=0.25),
    Preset.BEST_QUALITY: Weights(quality=0.80, latency=0.10, cost=0.10),
    Preset.FASTEST: Weights(quality=0.30, latency=0.60, cost=0.10),
    Preset.LOWEST_COST: Weights(quality=0.30, latency=0.10, cost=0.60),
}

PROVIDERS = {
    Difficulty.EASY: (Provider.OLLAMA, "low"),
    Difficulty.MEDIUM: (Provider.GROQ, "medium"),
    Difficulty.HARD: (Provider.GEMINI, "high"),
}

MODEL_ENV = {
    Difficulty.EASY: "CORTEX_OLLAMA_MODEL",
    Difficulty.MEDIUM: "CORTEX_GROQ_MODEL",
    Difficulty.HARD: "CORTEX_GEMINI_MODEL",
}


def default_models(today: date) -> dict[Difficulty, ModelProfile]:
    gemini_input, gemini_output = (0.75, 3.75) if today < date(2027, 1, 1) else (1.50, 7.50)
    return {
        Difficulty.EASY: ModelProfile(model="gemma3:270m", context_window_tokens=4096),
        Difficulty.MEDIUM: ModelProfile(
            model="qwen/qwen3.8-27b",
            context_window_tokens=131_072,
            max_output_tokens=16_384,
            pricing=Pricing(
                input_usd_per_million=0.80,
                output_usd_per_million=4.00,
                source="https://console.groq.com/docs/model/qwen/qwen3.8-27b",
            ),
        ),
        Difficulty.HARD: ModelProfile(
            model="gemini-3.8-flash",
            context_window_tokens=1_048_576,
            max_output_tokens=65_536,
            pricing=Pricing(
                input_usd_per_million=gemini_input,
                output_usd_per_million=gemini_output,
                source="https://aistudio.google.com/docs/pricing#gemini-3.8-flash",
            ),
        ),
    }


class RoutingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[Difficulty, ModelProfile]
    presets: dict[Preset, Weights] = Field(default_factory=lambda: DEFAULT_PRESETS.copy())
    default_preset: Preset = Preset.BALANCED
    confidence_threshold: UnitInterval = 0.75
    probability_temperature: PositiveMetric | None = None
    latency_scale_ms: PositiveMetric = 10_000
    cost_scale_usd: PositiveMetric = 0.01
    estimated_output_tokens: PositiveInt = 512
    max_output_tokens: PositiveInt = 2048
    max_attempts: Annotated[int, Field(ge=1, le=3)] = 3
    provider_timeout_seconds: PositiveMetric = 90

    @model_validator(mode="after")
    def validate_config(self) -> Self:
        if set(self.presets) != set(DEFAULT_PRESETS) or self.default_preset not in self.presets:
            raise ValueError("Configure the four named presets and select one as default.")
        if self.estimated_output_tokens > self.max_output_tokens:
            raise ValueError("Estimated output tokens cannot exceed the maximum output tokens.")
        return self

    def registered_models(self) -> list[RegisteredModel]:
        return [
            RegisteredModel(
                difficulty=difficulty,
                route=Route(tier=PROVIDERS[difficulty][1], provider=PROVIDERS[difficulty][0], model=profile.model),
                profile=profile,
            )
            for difficulty, profile in self.models.items()
        ]

    def apply_preferences(self, preferences: Preferences | None) -> AppliedPreferences:
        preset = preferences.preset if preferences else self.default_preset
        weights = preferences.weights if preferences and preferences.weights is not None else self.presets[preset]
        return AppliedPreferences(preset=preset, weights=weights.normalized())


def load_config() -> RoutingConfig:
    path = os.environ.get("CORTEX_ROUTING_CONFIG")
    data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    overrides = data.pop("models", {})
    defaults = default_models(datetime.now(UTC).date())
    models = {}
    for difficulty, default in defaults.items():
        overrides_for_model = overrides.pop(difficulty, {})
        model_id = os.environ.get(MODEL_ENV[difficulty], overrides_for_model.get("model", default.model))
        if "model" in overrides_for_model and overrides_for_model["model"] != model_id:
            raise ValueError(f"{MODEL_ENV[difficulty]} conflicts with the configured model for {difficulty}.")
        if model_id != default.model:
            default = ModelProfile(model=model_id, context_window_tokens=4096)
        models[difficulty] = {**default.model_dump(), **overrides_for_model, "model": model_id}
    if overrides:
        raise ValueError(f"Unsupported registry tiers: {', '.join(overrides)}")
    return RoutingConfig(models=models, presets={**DEFAULT_PRESETS, **data.pop("presets", {})}, **data)
