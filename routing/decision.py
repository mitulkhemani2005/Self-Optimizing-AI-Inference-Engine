from time import perf_counter
from typing import Literal

from pydantic import BaseModel

from routing.eligibility import Availability, ExcludedModel, filter_models, minimum_difficulty
from routing.metrics import EstimatedMetrics, estimate_metrics
from routing.registry import RoutingConfig
from routing.scoring import AppliedPreferences, Preferences, weighted_score
from routing.types import DIFFICULTIES, Difficulty, Prediction, Provider, Route


class Candidate(BaseModel):
    route: Route
    difficulty: Difficulty
    availability: Availability
    metrics: EstimatedMetrics
    score: float | None
    missing_metrics: list[str]


class RoutingDecision(BaseModel):
    method: Literal["benchmark", "rule_based"]
    preferences: AppliedPreferences
    minimum_difficulty: Difficulty
    confidence_threshold: float
    probabilities_calibrated: bool
    estimated_input_tokens: int
    estimated_output_tokens: int
    max_output_tokens: int
    eligible_candidates: list[Candidate]
    excluded_models: list[ExcludedModel]
    selected_model: Route | None
    selected_score: float | None
    fallback_ranking: list[Route]
    explanation: str
    decision_latency_ms: float


def rule_based_ranking(candidates: list[Candidate], preferences: AppliedPreferences) -> str:
    weights = preferences.weights

    if weights.quality > 0.5:
        candidates.reverse()
        return "The rule-based quality preference starts with the highest eligible tier."
    if weights.latency > 0.5 and all(candidate.metrics.latency_ms is not None for candidate in candidates):
        candidates.sort(key=lambda candidate: candidate.metrics.latency_ms)
        return "The rule-based speed preference starts with the lowest measured average latency."
    if weights.cost > 0.5 and all(candidate.metrics.estimated_cost_usd is not None for candidate in candidates):
        candidates.sort(key=lambda candidate: candidate.metrics.estimated_cost_usd)
        return "The rule-based cost preference starts with the lowest estimated cost."
    return "The rule-based policy starts with the lowest eligible tier."


class DecisionEngine:
    def __init__(self, config: RoutingConfig):
        self.config = config
        self.models = config.registered_models()

    def decide(
        self,
        prediction: Prediction,
        input_tokens: int,
        preferences: Preferences | None,
        providers_with_keys: set[Provider],
        required_capabilities: set[str],
        availability: dict[Provider, Availability],
        *,
        started_at: float | None = None,
    ) -> RoutingDecision:
        started_at = perf_counter() if started_at is None else started_at
        config = self.config
        applied = config.apply_preferences(preferences)
        minimum = minimum_difficulty(prediction, config.confidence_threshold)
        eligible, excluded = filter_models(
            self.models, minimum, input_tokens, config.max_output_tokens, required_capabilities,
            providers_with_keys, availability,
        )
        candidates = []
        for model in eligible:
            metrics = estimate_metrics(model, prediction, input_tokens, config)
            score, missing = weighted_score(applied.weights, metrics.quality, metrics.normalized_latency, metrics.normalized_cost)
            candidates.append(Candidate(
                route=model.route, difficulty=model.difficulty,
                availability=availability.get(model.route.provider, Availability.UNCHECKED),
                metrics=metrics, score=score, missing_metrics=missing,
            ))

        candidates.sort(key=lambda candidate: DIFFICULTIES.index(candidate.difficulty))
        explanation = f"BERT classified this prompt as {prediction.label} with {prediction.confidence:.1%} confidence."
        if minimum != prediction.label:
            explanation += f" Confidence is below {config.confidence_threshold:.0%}, so routing starts at the {minimum} tier."
        method: Literal["benchmark", "rule_based"] = "rule_based"
        if not candidates:
            explanation += " No model meets the routing requirements."
        elif missing := sorted({metric for candidate in candidates for metric in candidate.missing_metrics}):
            explanation += f" Optimization metrics are incomplete ({', '.join(missing)})."
            explanation += f" {rule_based_ranking(candidates, applied)}"
        else:
            method = "benchmark"
            candidates.sort(key=lambda candidate: candidate.score, reverse=True)
            explanation += " Eligible models were ranked by the weighted quality, latency, and cost score."

        selected = candidates[0] if candidates else None
        return RoutingDecision(
            method=method, preferences=applied, minimum_difficulty=minimum,
            confidence_threshold=config.confidence_threshold, probabilities_calibrated=config.probability_temperature is not None,
            estimated_input_tokens=input_tokens, estimated_output_tokens=config.estimated_output_tokens,
            max_output_tokens=config.max_output_tokens, eligible_candidates=candidates, excluded_models=excluded,
            selected_model=selected.route if selected else None, selected_score=selected.score if selected else None,
            fallback_ranking=[candidate.route for candidate in candidates[1:]], explanation=explanation,
            decision_latency_ms=round((perf_counter() - started_at) * 1000, 2),
        )
