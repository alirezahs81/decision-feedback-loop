"""Unit tests for the feedback loop."""

from __future__ import annotations

from decision_feedback.models import FeedbackCreate, PredictionCreate
from decision_feedback.service.loop import FeedbackLoop
from decision_feedback.store.sqlite_store import SQLiteStore


def test_predict_and_feedback_updates_label():
    store = SQLiteStore(":memory:")
    loop = FeedbackLoop(store=store, min_labeled=1)
    rec = loop.predict(PredictionCreate(score=0.9, model_version="t"))
    assert rec.true_label is None
    updated = loop.feedback(rec.prediction_id, FeedbackCreate(true_label=1))
    assert updated.true_label == 1
    assert updated.feedback_at is not None
    store.close()


def test_quality_accuracy():
    loop = FeedbackLoop(min_labeled=2)
    a = loop.predict(PredictionCreate(score=0.9))  # pred 1
    b = loop.predict(PredictionCreate(score=0.1))  # pred 0
    loop.feedback(a.prediction_id, FeedbackCreate(true_label=1))
    loop.feedback(b.prediction_id, FeedbackCreate(true_label=0))
    q = loop.quality()
    assert q.labeled == 2
    assert q.accuracy == 1.0


def test_retrain_signal_on_low_accuracy():
    loop = FeedbackLoop(accuracy_threshold=0.9, min_labeled=5, min_label_rate=0.1)
    for _ in range(5):
        rec = loop.predict(PredictionCreate(score=0.9))  # always predicts 1
        loop.feedback(rec.prediction_id, FeedbackCreate(true_label=0))  # always wrong
    signal = loop.retrain_signal()
    assert signal.quality.accuracy == 0.0
    assert signal.severity.value == "critical"
    assert signal.should_retrain is True


def test_unknown_feedback_raises():
    loop = FeedbackLoop()
    try:
        loop.feedback("missing", FeedbackCreate(true_label=1))
        raise AssertionError("expected KeyError")
    except KeyError:
        pass
