from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel

from generation import PROVIDER_NAMES, ProviderError, generate_answer, ollama_availability
from routing.decision import DecisionEngine, RoutingDecision
from routing.eligibility import minimum_difficulty
from routing.metrics import estimate_input_tokens
from routing.scoring import Preferences
from routing.types import Difficulty, Prediction, Provider, Route


RETRYABLE = {"provider_timeout", "provider_unavailable", "model_unavailable", "rate_limit", "provider_error"}


class Classifier(Protocol):
    def predict(self, prompt: str) -> Prediction: ...


class Attempt(BaseModel):
    route: Route
    status: Literal["answered", "failed"]
    latency_ms: float
    error_code: str | None = None
    retry_after_seconds: int | None = None


class GeneratedAnswer(BaseModel):
    classification: Prediction
    route: Route
    answer: str
    decision: RoutingDecision
    attempts: list[Attempt]


class InferenceError(Exception):
    def __init__(
        self, error: ProviderError, prediction: Prediction, decision: RoutingDecision,
        attempts: list[Attempt], route: Route | None = None,
    ):
        super().__init__(str(error))
        self.error = error
        self.detail = {
            "code": error.code,
            "message": str(error),
            "difficulty": prediction.label,
            "classification": prediction,
            "route": route,
            "decision": decision,
            "attempts": attempts,
        }


class InferenceOrchestrator:
    def __init__(self, classifier: Classifier, engine: DecisionEngine):
        self.classifier = classifier
        self.engine = engine

    def answer(
        self, prompt: str, preferences: Preferences | None,
        keys: dict[Provider, str | None], required_capabilities: set[str],
    ) -> GeneratedAnswer:
        started_at = perf_counter()
        prediction = self.classifier.predict(prompt)
        config = self.engine.config
        input_tokens = estimate_input_tokens(prompt)
        minimum = minimum_difficulty(prediction, config.confidence_threshold)
        availability = {}
        local = config.models.get(Difficulty.EASY)
        if (
            minimum == Difficulty.EASY and local and local.enabled
            and input_tokens + config.max_output_tokens <= local.context_window_tokens
            and required_capabilities <= local.capabilities
        ):
            availability[Provider.OLLAMA] = ollama_availability(local.model)

        decision = self.engine.decide(
            prediction, input_tokens, preferences, {provider for provider, key in keys.items() if key and key.strip()},
            required_capabilities, availability, started_at=started_at,
        )
        if not decision.eligible_candidates:
            route = next((
                model.route for model in decision.excluded_models
                if [item.code for item in model.exclusions] == ["key_required"]
            ), None)
            if route:
                message = f"Enter your {PROVIDER_NAMES[route.provider]} API key and run the prompt again."
                raise InferenceError(ProviderError(401, "key_required", message), prediction, decision, [], route)
            message = "No eligible model is available. Check the routing details for excluded models."
            raise InferenceError(ProviderError(503, "no_eligible_model", message), prediction, decision, [])

        attempts = []
        for candidate in decision.eligible_candidates[:config.max_attempts]:
            route = candidate.route
            started_attempt = perf_counter()
            try:
                answer = generate_answer(
                    route, prompt, keys.get(route.provider), output_budget=config.max_output_tokens,
                    context_window=config.models[candidate.difficulty].context_window_tokens,
                    timeout=config.provider_timeout_seconds,
                )
            except ProviderError as error:
                attempts.append(Attempt(
                    route=route, status="failed", latency_ms=round((perf_counter() - started_attempt) * 1000, 2),
                    error_code=error.code, retry_after_seconds=error.retry_after_seconds,
                ))
                if error.code not in RETRYABLE:
                    raise InferenceError(error, prediction, without_selection(decision), attempts, route) from None
                last_error = error
                continue

            attempts.append(Attempt(
                route=route, status="answered", latency_ms=round((perf_counter() - started_attempt) * 1000, 2),
            ))
            if len(attempts) > 1:
                failures = len(attempts) - 1
                attempt_label = "attempt" if failures == 1 else "attempts"
                decision = decision.model_copy(update={
                    "selected_model": route,
                    "selected_score": candidate.score,
                    "fallback_ranking": [item.route for item in decision.eligible_candidates[len(attempts):]],
                    "explanation": f"{decision.explanation} {route.model} answered after {failures} failed {attempt_label}.",
                })
            return GeneratedAnswer(classification=prediction, route=route, answer=answer, decision=decision, attempts=attempts)

        error = ProviderError(
            last_error.status, "fallback_exhausted", f"No eligible model could answer within the attempt limit. {last_error}",
            last_error.retry_after_seconds,
        )
        raise InferenceError(error, prediction, without_selection(decision), attempts, attempts[-1].route)


def without_selection(decision: RoutingDecision) -> RoutingDecision:
    return decision.model_copy(update={"selected_model": None, "selected_score": None, "fallback_ranking": []})
