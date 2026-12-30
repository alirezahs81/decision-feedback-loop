"""FastAPI surface for the feedback loop."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from decision_feedback.models import FeedbackCreate, PredictionCreate, QualityReport, RetrainSignal
from decision_feedback.service.loop import FeedbackLoop

loop = FeedbackLoop()
app = FastAPI(
    title="Decision Feedback Loop",
    version="0.1.0",
    description="Log predictions, collect labels, measure quality, emit retrain signals.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(body: PredictionCreate):
    return loop.predict(body)


@app.post("/feedback/{prediction_id}")
def feedback(prediction_id: str, body: FeedbackCreate):
    try:
        return loop.feedback(prediction_id, body)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/quality", response_model=QualityReport)
def quality(window_hours: float = 24.0) -> QualityReport:
    return loop.quality(window_hours)


@app.get("/retrain-signal", response_model=RetrainSignal)
def retrain_signal(window_hours: float = 24.0) -> RetrainSignal:
    return loop.retrain_signal(window_hours)
