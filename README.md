# decision-feedback-loop

Local-first **prediction → feedback → quality → retrain signal** loop for ML systems.

Most ML demos stop at `train` and `serve`. This project closes the gap that matters in production:

1. Log every prediction (score, model version, features)
2. Attach ground-truth labels when they arrive
3. Measure online quality in a time window
4. Emit a **retrain signal** when accuracy or label coverage drops

Pairs naturally with a retraining pipeline (e.g. [mlops-retraining-pipeline](https://github.com/alirezahs81/mlops-retraining-pipeline)).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
dfl demo
dfl serve   # http://127.0.0.1:8090/docs
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/predict` | Log a prediction |
| `POST` | `/feedback/{prediction_id}` | Attach `true_label` |
| `GET` | `/quality?window_hours=24` | Online metrics |
| `GET` | `/retrain-signal` | Should we retrain? |
| `GET` | `/health` | Liveness |

### Example

```bash
# predict
curl -s -X POST localhost:8090/predict \
  -H 'content-type: application/json' \
  -d '{"score": 0.82, "model_version": "v1", "entity_id": "u1"}'

# feedback (use prediction_id from response)
curl -s -X POST localhost:8090/feedback/pred_... \
  -H 'content-type: application/json' \
  -d '{"true_label": 1}'

curl -s localhost:8090/quality
curl -s localhost:8090/retrain-signal
```

## Retrain logic (MVP)

- **CRITICAL / should_retrain=true** when enough labels exist and accuracy < threshold (default 0.7)
- **WARN** when label rate is low
- Configurable: `accuracy_threshold`, `min_labeled`, `min_label_rate`, `window_hours`

## Layout

```
src/decision_feedback/
  models.py
  store/sqlite_store.py
  service/loop.py
  api/app.py
  cli/main.py
```

## License

MIT
