from typing import Any

from pydantic import BaseModel, Field


class PredictResponse(BaseModel):
    model: str
    prediction: str
    confidence: float
    low_confidence: bool
    latency_ms: float
    probabilities: dict[str, float]
    warnings: list[str] = Field(default_factory=list)
    explanation: dict[str, Any] | None = None


class PredictionBundle(BaseModel):
    modality: str
    results: list[PredictResponse]

