"""Quality metrics and retrain decision logic."""

from __future__ import annotations

from collections import Counter

from decision_feedback.models import (
    FeedbackCreate,
    PredictionCreate,
    PredictionRecord,
    QualityReport,
    RetrainSeverity,
    RetrainSignal,
)
from decision_feedback.store.sqlite_store import SQLiteStore


class FeedbackLoop:
    def __init__(
        self,
        store: SQLiteStore | None = None,
        *,
        accuracy_threshold: float = 0.7,
        min_labeled: int = 20,
        min_label_rate: float = 0.3,
        window_hours: float = 24.0,
    ) -> None:
        self.store = store or SQLiteStore(":memory:")
        self.accuracy_threshold = accuracy_threshold
        self.min_labeled = min_labeled
        self.min_label_rate = min_label_rate
        self.window_hours = window_hours

    def predict(self, payload: PredictionCreate) -> PredictionRecord:
        return self.store.log_prediction(payload)

    def feedback(self, prediction_id: str, body: FeedbackCreate) -> PredictionRecord:
        return self.store.add_feedback(prediction_id, body)

    def quality(self, window_hours: float | None = None) -> QualityReport:
        hours = window_hours if window_hours is not None else self.window_hours
        rows = self.store.list_in_window(hours)
        total = len(rows)
        labeled_rows = [r for r in rows if r.true_label is not None]
        labeled = len(labeled_rows)
        unlabeled = total - labeled
        label_rate = (labeled / total) if total else 0.0
        accuracy = None
        mean_score = None
        if labeled_rows:
            correct = sum(
                1
                for r in labeled_rows
                if r.predicted_label is not None and r.predicted_label == r.true_label
            )
            accuracy = correct / labeled
            mean_score = sum(r.score for r in labeled_rows) / labeled
        versions = Counter(r.model_version for r in rows)
        return QualityReport(
            window_hours=hours,
            total_predictions=total,
            labeled=labeled,
            unlabeled=unlabeled,
            label_rate=label_rate,
            accuracy=accuracy,
            mean_score=mean_score,
            model_versions=dict(versions),
        )

    def retrain_signal(self, window_hours: float | None = None) -> RetrainSignal:
        report = self.quality(window_hours)
        reasons: list[str] = []
        severity = RetrainSeverity.NONE

        if report.labeled < self.min_labeled:
            reasons.append(
                f"insufficient labels: {report.labeled} < min_labeled={self.min_labeled}"
            )
        if report.total_predictions > 0 and report.label_rate < self.min_label_rate:
            reasons.append(
                f"low label rate: {report.label_rate:.2f} < min_label_rate={self.min_label_rate}"
            )
            severity = RetrainSeverity.WARN

        if (
            report.accuracy is not None
            and report.labeled >= self.min_labeled
            and report.accuracy < self.accuracy_threshold
        ):
            reasons.append(
                f"accuracy {report.accuracy:.2f} < threshold {self.accuracy_threshold}"
            )
            severity = RetrainSeverity.CRITICAL

        should = severity == RetrainSeverity.CRITICAL or (
            severity == RetrainSeverity.WARN and report.labeled >= self.min_labeled
        )
        if not reasons:
            reasons.append("quality within thresholds")

        return RetrainSignal(
            should_retrain=should and severity == RetrainSeverity.CRITICAL,
            severity=severity,
            reasons=reasons,
            quality=report,
            accuracy_threshold=self.accuracy_threshold,
            min_labeled=self.min_labeled,
            min_label_rate=self.min_label_rate,
        )
