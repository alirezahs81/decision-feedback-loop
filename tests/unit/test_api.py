"""HTTP API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from decision_feedback.api.app import create_app
from decision_feedback.models import FeedbackCreate, PredictionCreate
from decision_feedback.service.loop import FeedbackLoop
from decision_feedback.store.sqlite_store import SQLiteStore


def test_health_and_predict_feedback_quality(tmp_path):
    db = str(tmp_path / "api.db")
    client = TestClient(create_app(db_path=db, min_labeled=1, accuracy_threshold=0.5))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert "api.db" in h.json()["db_path"]

    r = client.post("/predict", json={"score": 0.9, "model_version": "v1"})
    assert r.status_code == 200
    pid = r.json()["prediction_id"]

    f = client.post(f"/feedback/{pid}", json={"true_label": 1})
    assert f.status_code == 200
    assert f.json()["true_label"] == 1

    q = client.get("/quality")
    assert q.status_code == 200
    body = q.json()
    assert body["labeled"] == 1
    assert body["accuracy"] == 1.0
    assert body["precision"] == 1.0
    assert body["recall"] == 1.0

    s = client.get("/retrain-signal", params={"notify": False})
    assert s.status_code == 200
    assert s.json()["should_retrain"] is False


def test_feedback_404(tmp_path):
    client = TestClient(create_app(db_path=str(tmp_path / "x.db")))
    r = client.post("/feedback/nope", json={"true_label": 0})
    assert r.status_code == 404


def test_webhook_on_retrain(tmp_path, monkeypatch):
    calls: list[dict] = []

    def fake_urlopen(req, timeout=5):
        class Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        import json

        calls.append(json.loads(req.data.decode()))
        return Resp()

    monkeypatch.setattr(
        "decision_feedback.service.loop.urllib.request.urlopen",
        fake_urlopen,
    )

    db = str(tmp_path / "w.db")
    store = SQLiteStore(db)
    loop = FeedbackLoop(
        store=store,
        accuracy_threshold=0.9,
        min_labeled=3,
        min_label_rate=0.1,
        webhook_url="http://example.test/hook",
    )
    for _ in range(3):
        rec = loop.predict(PredictionCreate(score=0.95))
        loop.feedback(rec.prediction_id, FeedbackCreate(true_label=0))

    signal = loop.retrain_signal(notify=True)
    assert signal.should_retrain is True
    assert signal.webhook_delivered is True
    assert len(calls) == 1
    assert calls[0]["should_retrain"] is True
    store.close()
