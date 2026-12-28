from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator


class Preset(StrEnum):
    BALANCED = "balanced"
    BEST_QUALITY = "best_quality"
    FASTEST = "fastest"
    LOWEST_COST = "lowest_cost"
    CUSTOM = "custom"


Weight = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Weights(BaseModel):
    quality: Weight
    latency: Weight
    cost: Weight

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        if max(self.quality, self.latency, self.cost) == 0:
            raise ValueError("At least one optimization weight must be greater than zero.")
        return self

    def normalized(self) -> Self:
        scale = max(self.quality, self.latency, self.cost)
        quality, latency, cost = self.quality / scale, self.latency / scale, self.cost / scale
        total = quality + latency + cost
        return self.__class__(quality=quality / total, latency=latency / total, cost=cost / total)


class Preferences(BaseModel):
    preset: Preset
    weights: Weights | None = None

    @model_validator(mode="after")
    def validate_preset(self) -> Self:
        if (self.preset == Preset.CUSTOM) != (self.weights is not None):
            raise ValueError("Supply weights only for the custom preset.")
        return self


class AppliedPreferences(BaseModel):
    preset: Preset
    weights: Weights


def weighted_score(
    weights: Weights, quality: float | None, latency: float | None, cost: float | None
) -> tuple[float | None, list[str]]:
    terms = ((weights.quality, quality, "quality"), (-weights.latency, latency, "latency"), (-weights.cost, cost, "cost"))
    missing = [name for weight, metric, name in terms if weight and metric is None]
    if missing:
        return None, missing
    return sum(weight * metric for weight, metric, _ in terms if metric is not None), []
