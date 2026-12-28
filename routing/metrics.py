import re
from typing import Literal

from pydantic import BaseModel

from routing.registry import Benchmark, Pricing, RegisteredModel, RoutingConfig
from routing.types import DIFFICULTIES, Prediction, Provider


TOKEN_PIECES = re.compile(r"[^\W\d_]+|[^\s]")


class EstimatedMetrics(BaseModel):
    quality: float | None
    latency_ms: float | None
    normalized_latency: float | None
    api_cost_usd: float | None
    local_compute_cost_usd: float | None
    estimated_cost_usd: float | None
    cost_basis: Literal["api_only", "api_plus_local_compute"]
    normalized_cost: float | None
    benchmark: Benchmark
    pricing: Pricing | None


def estimate_input_tokens(prompt: str) -> int:
    # Use the larger of a byte estimate and a lexical estimate for code and numbers.
    byte_estimate = (len(prompt.encode("utf-8")) + 2) // 3
    lexical_estimate = sum(1 for _ in TOKEN_PIECES.finditer(prompt))
    return max(byte_estimate, lexical_estimate) + 16


def estimate_metrics(
    model: RegisteredModel, prediction: Prediction, input_tokens: int, config: RoutingConfig
) -> EstimatedMetrics:
    benchmark, pricing = model.profile.benchmark, model.profile.pricing
    quality_scores = benchmark.quality_by_difficulty
    if config.probability_temperature is None:
        quality = quality_scores.get(prediction.label)
    elif all(label in quality_scores for label in DIFFICULTIES):
        quality = sum(prediction.probabilities[label] * quality_scores[label] for label in DIFFICULTIES)
        quality = min(1.0, quality)
    else:
        quality = None

    local_compute = model.profile.local_compute_usd_per_request if model.route.provider == Provider.OLLAMA else None
    if model.route.provider == Provider.OLLAMA:
        api_cost = 0.0
    elif pricing:
        api_cost = (
            (input_tokens / 1_000_000) * pricing.input_usd_per_million
            + (config.estimated_output_tokens / 1_000_000) * pricing.output_usd_per_million
        )
    else:
        api_cost = None
    cost = api_cost
    if local_compute is not None:
        cost = api_cost + local_compute
    latency = benchmark.average_latency_ms

    return EstimatedMetrics(
        quality=quality,
        latency_ms=latency,
        normalized_latency=min(1.0, latency / config.latency_scale_ms) if latency is not None else None,
        api_cost_usd=api_cost,
        local_compute_cost_usd=local_compute,
        estimated_cost_usd=cost,
        cost_basis="api_plus_local_compute" if local_compute is not None else "api_only",
        normalized_cost=min(1.0, cost / config.cost_scale_usd) if cost is not None else None,
        benchmark=benchmark,
        pricing=pricing,
    )
