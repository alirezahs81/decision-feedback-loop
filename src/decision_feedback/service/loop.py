"""Quality metrics and retrain decision logic."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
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

logger = logging.getLogger(__name__)


def _binary_metrics(
    rows: list[PredictionRecord],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return accuracy, precision, recall, f1 for binary 0/1 labels."""
    labeled = [
        r
        for r in rows
        if r.true_label is not None and r.predicted_label is not None
    ]
    if not labeled:
        return None, None, None, None

    correct = sum(1 for r in labeled if r.predicted_label == r.true_label)
    accuracy = correct / len(labeled)

    tp = sum(1 for r in labeled if r.predicted_label == 1 and r.true_label == 1)
    fp = sum(1 for r in labeled if r.predicted_label == 1 and r.true_label == 0)
    fn = sum(1 for r in labeled if r.predicted_label == 0 and r.true_label == 1)

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return accuracy, precision, recall, f1


class FeedbackLoop:
    def __init__(
        self,
        store: SQLiteStore | None = None,
        *,
        accuracy_threshold: float = 0.7,
        min_labeled: int = 20,
        min_label_rate: float = 0.3,
        window_hours: float = 24.0,
        webhook_url: str | None = None,
    ) -> None:
        self.store = store or SQLiteStore(":memory:")
        self.accuracy_threshold = accuracy_threshold
        self.min_labeled = min_labeled
        self.min_label_rate = min_label_rate
        self.window_hours = window_hours
        self.webhook_url = webhook_url or os.environ.get("DFL_RETRAIN_WEBHOOK")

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
        accuracy, precision, recall, f1 = _binary_metrics(rows)
        mean_score = None
        if labeled_rows:
            mean_score = sum(r.score for r in labeled_rows) / labeled
        versions = Counter(r.model_version for r in rows)
        return QualityReport(
            window_hours=hours,
            total_predictions=total,
            labeled=labeled,
            unlabeled=unlabeled,
            label_rate=label_rate,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1=f1,
            mean_score=mean_score,
            model_versions=dict(versions),
        )

    def retrain_signal(
        self,
        window_hours: float | None = None,
        *,
        notify: bool = True,
    ) -> RetrainSignal:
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

        should = severity == RetrainSeverity.CRITICAL
        if not reasons:
            reasons.append("quality within thresholds")

        signal = RetrainSignal(
            should_retrain=should,
            severity=severity,
            reasons=reasons,
            quality=report,
            accuracy_threshold=self.accuracy_threshold,
            min_labeled=self.min_labeled,
            min_label_rate=self.min_label_rate,
            webhook_delivered=None,
        )

        if notify and should and self.webhook_url:
            signal.webhook_delivered = self._post_webhook(signal)
        return signal

    def _post_webhook(self, signal: RetrainSignal) -> bool:
        url = self.webhook_url
        if not url:
            return False
        data = signal.model_dump(mode="json")
        body = json.dumps(data).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "decision-feedback-loop/0.1"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("retrain webhook failed: %s", exc)
            return False
