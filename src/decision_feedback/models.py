"""Domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class RetrainSeverity(str, Enum):
    NONE = "none"
    WARN = "warn"
    CRITICAL = "critical"


class PredictionCreate(BaseModel):
    entity_id: str | None = None
    model_version: str = "v0"
    score: float = Field(ge=0.0, le=1.0, description="Predicted probability / score")
    predicted_label: int | None = Field(default=None, description="Optional hard label 0/1")
    features: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    prediction_id: str
    created_at: datetime
    entity_id: str | None = None
    model_version: str
    score: float
    predicted_label: int | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    true_label: int | None = None
    feedback_at: datetime | None = None


class FeedbackCreate(BaseModel):
    true_label: int = Field(ge=0, le=1)
    notes: str | None = None


class QualityReport(BaseModel):
    window_hours: float
    total_predictions: int
    labeled: int
    unlabeled: int
    label_rate: float
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    mean_score: float | None = None
    model_versions: dict[str, int] = Field(default_factory=dict)


class RetrainSignal(BaseModel):
    should_retrain: bool
    severity: RetrainSeverity
    reasons: list[str] = Field(default_factory=list)
    quality: QualityReport
    accuracy_threshold: float
    min_labeled: int
    min_label_rate: float
    webhook_delivered: bool | None = None


class DemoResult(BaseModel):
    predictions: int
    feedbacks: int
    quality: QualityReport
    signal: RetrainSignal
