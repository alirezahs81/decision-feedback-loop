"""SQLite persistence for predictions and feedback."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from decision_feedback.models import FeedbackCreate, PredictionCreate, PredictionRecord, utcnow


class SQLiteStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                entity_id TEXT,
                model_version TEXT NOT NULL,
                score REAL NOT NULL,
                predicted_label INTEGER,
                features TEXT NOT NULL,
                metadata TEXT NOT NULL,
                true_label INTEGER,
                feedback_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_pred_created ON predictions(created_at);
            CREATE INDEX IF NOT EXISTS idx_pred_model ON predictions(model_version);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def log_prediction(self, payload: PredictionCreate) -> PredictionRecord:
        pid = f"pred_{uuid4().hex[:12]}"
        now = utcnow()
        pred_label = payload.predicted_label
        if pred_label is None:
            pred_label = 1 if payload.score >= 0.5 else 0
        self._conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, created_at, entity_id, model_version, score,
                predicted_label, features, metadata, true_label, feedback_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                pid,
                now.isoformat(),
                payload.entity_id,
                payload.model_version,
                payload.score,
                pred_label,
                json.dumps(payload.features),
                json.dumps(payload.metadata),
            ),
        )
        self._conn.commit()
        return self.get_prediction(pid)  # type: ignore[return-value]

    def get_prediction(self, prediction_id: str) -> PredictionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)
        ).fetchone()
        return self._row_to_record(row) if row else None

    def add_feedback(self, prediction_id: str, feedback: FeedbackCreate) -> PredictionRecord:
        existing = self.get_prediction(prediction_id)
        if existing is None:
            raise KeyError(f"Unknown prediction_id: {prediction_id}")
        now = utcnow()
        self._conn.execute(
            """
            UPDATE predictions
            SET true_label = ?, feedback_at = ?
            WHERE prediction_id = ?
            """,
            (feedback.true_label, now.isoformat(), prediction_id),
        )
        self._conn.commit()
        updated = self.get_prediction(prediction_id)
        assert updated is not None
        return updated

    def list_in_window(self, window_hours: float = 24.0) -> list[PredictionRecord]:
        cutoff = utcnow() - timedelta(hours=window_hours)
        rows = self._conn.execute(
            "SELECT * FROM predictions WHERE created_at >= ? ORDER BY created_at",
            (cutoff.isoformat(),),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()
        return int(row["c"]) if row else 0

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> PredictionRecord:
        def parse_dt(value: str | None) -> datetime | None:
            if not value:
                return None
            return datetime.fromisoformat(value)

        return PredictionRecord(
            prediction_id=row["prediction_id"],
            created_at=parse_dt(row["created_at"]) or utcnow(),
            entity_id=row["entity_id"],
            model_version=row["model_version"],
            score=float(row["score"]),
            predicted_label=row["predicted_label"],
            features=json.loads(row["features"] or "{}"),
            metadata=json.loads(row["metadata"] or "{}"),
            true_label=row["true_label"],
            feedback_at=parse_dt(row["feedback_at"]),
        )
