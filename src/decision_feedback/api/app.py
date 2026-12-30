"""FastAPI surface for the feedback loop."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from decision_feedback.models import FeedbackCreate, PredictionCreate, QualityReport, RetrainSignal
from decision_feedback.service.loop import FeedbackLoop
from decision_feedback.store.sqlite_store import SQLiteStore


def _default_db_path() -> str:
    env = os.environ.get("DFL_DB_PATH")
    if env:
        return env
    data_dir = Path(os.environ.get("DFL_DATA_DIR", ".dfl"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return str(data_dir / "predictions.db")


def create_app(
    *,
    db_path: str | None = None,
    webhook_url: str | None = None,
    accuracy_threshold: float = 0.7,
    min_labeled: int = 20,
    min_label_rate: float = 0.3,
) -> FastAPI:
    path = db_path if db_path is not None else _default_db_path()
    store = SQLiteStore(path)
    loop = FeedbackLoop(
        store=store,
        accuracy_threshold=accuracy_threshold,
        min_labeled=min_labeled,
        min_label_rate=min_label_rate,
        webhook_url=webhook_url,
    )

    app = FastAPI(
        title="Decision Feedback Loop",
        version="0.1.0",
        description="Log predictions, collect labels, measure quality, emit retrain signals.",
    )
    app.state.loop = loop
    app.state.db_path = path

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "db_path": path}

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
    def retrain_signal(window_hours: float = 24.0, notify: bool = True) -> RetrainSignal:
        return loop.retrain_signal(window_hours, notify=notify)

    return app


app = create_app()
