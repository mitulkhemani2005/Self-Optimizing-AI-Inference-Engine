from enum import StrEnum

from pydantic import BaseModel

from routing.registry import RegisteredModel
from routing.types import DIFFICULTIES, Difficulty, Prediction, Provider, Route


class Availability(StrEnum):
    AVAILABLE = "available"
    UNCHECKED = "unchecked"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MODEL_UNAVAILABLE = "model_unavailable"
    RATE_LIMIT = "rate_limit"


class Exclusion(BaseModel):
    code: str
    reason: str


class ExcludedModel(BaseModel):
    route: Route
    exclusions: list[Exclusion]


def minimum_difficulty(prediction: Prediction, confidence_threshold: float) -> Difficulty:
    index = DIFFICULTIES.index(prediction.label)
    if prediction.confidence < confidence_threshold:
        index = min(index + 1, len(DIFFICULTIES) - 1)
    return DIFFICULTIES[index]


def filter_models(
    models: list[RegisteredModel],
    minimum: Difficulty,
    input_tokens: int,
    output_budget: int,
    required_capabilities: set[str],
    providers_with_keys: set[Provider],
    availability: dict[Provider, Availability],
) -> tuple[list[RegisteredModel], list[ExcludedModel]]:
    eligible = []
    excluded = []
    for model in models:
        route, profile = model.route, model.profile
        reasons = []
        if not profile.enabled:
            reasons.append(Exclusion(code="disabled", reason="The model is disabled in the registry."))
        if DIFFICULTIES.index(model.difficulty) < DIFFICULTIES.index(minimum):
            reasons.append(Exclusion(code="difficulty", reason=f"This request requires at least the {minimum} tier."))
        if missing := required_capabilities - profile.capabilities:
            reasons.append(Exclusion(code="capability", reason=f"Missing capabilities: {', '.join(sorted(missing))}."))
        if input_tokens + output_budget > profile.context_window_tokens:
            reasons.append(Exclusion(code="context_window", reason="The estimated prompt and output budget exceed the context window."))
        if profile.max_output_tokens is not None and output_budget > profile.max_output_tokens:
            reasons.append(Exclusion(code="output_budget", reason="The output budget exceeds the model's output limit."))
        if route.provider != Provider.OLLAMA and route.provider not in providers_with_keys:
            reasons.append(Exclusion(code="key_required", reason="This provider requires a session API key."))
        state = availability.get(route.provider, Availability.UNCHECKED)
        unavailable = {
            Availability.PROVIDER_UNAVAILABLE: "The provider could not be reached.",
            Availability.MODEL_UNAVAILABLE: "The provider does not have this model available.",
            Availability.RATE_LIMIT: "The provider has a known rate limit for this session.",
        }
        if state in unavailable:
            reasons.append(Exclusion(code=state, reason=unavailable[state]))
        if reasons:
            excluded.append(ExcludedModel(route=route, exclusions=reasons))
        else:
            eligible.append(model)
    return eligible, excluded
