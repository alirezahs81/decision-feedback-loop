# decision-feedback-loop

Local-first **prediction → feedback → quality → retrain signal** loop for ML systems.

Most ML demos stop at `train` and `serve`. This project closes the gap that matters in production:

1. Log every prediction (score, model version, features)
2. Attach ground-truth labels when they arrive
3. Measure online quality (accuracy, precision, recall, F1)
4. Emit a **retrain signal** (optional webhook) when accuracy drops

Pairs with a retraining pipeline such as [mlops-retraining-pipeline](https://github.com/alirezahs81/mlops-retraining-pipeline).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
dfl demo
dfl serve   # http://127.0.0.1:8090/docs
```

### Persistence

By default the API writes to **`.dfl/predictions.db`** (survives restart).

```bash
export DFL_DB_PATH=/tmp/dfl.db
export DFL_RETRAIN_WEBHOOK=https://example.com/hooks/retrain   # optional
dfl serve
```

## API

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/predict` | Log a prediction |
| `POST` | `/feedback/{prediction_id}` | Attach `true_label` |
| `GET` | `/quality?window_hours=24` | Online metrics |
| `GET` | `/retrain-signal?notify=true` | Should we retrain? (+ webhook) |
| `GET` | `/health` | Liveness + `db_path` |

## Retrain logic (MVP)

- **CRITICAL / should_retrain=true** when enough labels exist and accuracy < threshold (default 0.7)
- **WARN** when label rate is low
- Optional `DFL_RETRAIN_WEBHOOK`: POST full signal JSON when retrain is required

## Layout

```
src/decision_feedback/
  models.py
  store/sqlite_store.py
  service/loop.py
  api/app.py          # create_app(), file-backed DB
  cli/main.py
```

## License

MIT
