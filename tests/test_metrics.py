"""Quality gate: fail the pipeline if the model is not accurate enough."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = REPO_ROOT / "models" / "metrics.json"

MIN_ACCURACY = 0.90


def test_accuracy_above_threshold():
    assert METRICS_PATH.exists(), "metrics.json not found - did training run?"
    metrics = json.loads(METRICS_PATH.read_text())
    assert metrics["accuracy"] >= MIN_ACCURACY, (
        f"Accuracy {metrics['accuracy']:.3f} is below {MIN_ACCURACY}"
    )