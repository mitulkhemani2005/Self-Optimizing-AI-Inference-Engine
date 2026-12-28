from enum import StrEnum
from typing import Literal

from pydantic import BaseModel


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


DIFFICULTIES = tuple(Difficulty)


class Provider(StrEnum):
    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"


class Route(BaseModel):
    tier: Literal["low", "medium", "high"]
    provider: Provider
    model: str


class Prediction(BaseModel):
    label_id: int
    label: Difficulty
    confidence: float
    probabilities: dict[Difficulty, float]
