"""CLI for local demos."""

from __future__ import annotations

import os
import random
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from decision_feedback.models import FeedbackCreate, PredictionCreate
from decision_feedback.service.loop import FeedbackLoop
from decision_feedback.store.sqlite_store import SQLiteStore

app = typer.Typer(help="Decision Feedback Loop CLI")
console = Console()


def _loop_from_env() -> FeedbackLoop:
    db = os.environ.get("DFL_DB_PATH", str(Path(".dfl") / "predictions.db"))
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    return FeedbackLoop(store=SQLiteStore(db))


@app.command()
def demo(
    n: int = typer.Option(40, help="Number of predictions"),
    noise: float = typer.Option(0.35, help="Label noise / error rate for demo"),
    seed: int = typer.Option(42, help="RNG seed"),
) -> None:
    """Simulate predictions + delayed labels and print quality + retrain signal."""
    random.seed(seed)
    loop = FeedbackLoop(accuracy_threshold=0.75, min_labeled=10, min_label_rate=0.5)
    for i in range(n):
        true = 1 if random.random() < 0.4 else 0
        if i < n // 2:
            score = 0.8 if true == 1 else 0.2
        else:
            score = 0.55 if true == 1 else 0.45
        if random.random() < noise:
            score = 1.0 - score
        rec = loop.predict(
            PredictionCreate(
                entity_id=f"user_{i % 7}",
                model_version="demo-v1",
                score=round(score, 3),
                features={"i": i},
            )
        )
        loop.feedback(rec.prediction_id, FeedbackCreate(true_label=true))

    quality = loop.quality()
    signal = loop.retrain_signal(notify=False)

    table = Table(title="Demo quality")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("predictions", str(quality.total_predictions))
    table.add_row("labeled", str(quality.labeled))
    table.add_row("accuracy", f"{quality.accuracy:.3f}" if quality.accuracy is not None else "-")
    table.add_row("precision", f"{quality.precision:.3f}" if quality.precision is not None else "-")
    table.add_row("recall", f"{quality.recall:.3f}" if quality.recall is not None else "-")
    table.add_row("f1", f"{quality.f1:.3f}" if quality.f1 is not None else "-")
    table.add_row("label_rate", f"{quality.label_rate:.3f}")
    table.add_row("should_retrain", str(signal.should_retrain))
    table.add_row("severity", signal.severity.value)
    console.print(table)
    for r in signal.reasons:
        console.print(f"• {r}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8090) -> None:
    """Start the FastAPI server (DB path from DFL_DB_PATH or .dfl/predictions.db)."""
    import uvicorn

    uvicorn.run("decision_feedback.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
