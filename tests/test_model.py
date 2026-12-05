"""Tests that check the trained model is present and behaves sensibly."""
import pickle
from pathlib import Path

# Path to the trained model, built from this file's location.
# __file__ = tests/test_model.py -> parent = tests -> parent.parent = repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "model.pkl"


def load_model():
    """Load the trained model from disk."""
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def test_model_file_exists():
    """After training, models/model.pkl must exist."""
    assert MODEL_PATH.exists(), "model.pkl not found - did you run training first?"


def test_model_distinguishes_species():
    """A setosa-like flower and a virginica-like flower must get different predictions."""
    model = load_model()

    # Order: sepal length, sepal width, petal length, petal width (in cm)
    setosa_like = [[5.1, 3.5, 1.4, 0.2]]
    virginica_like = [[6.9, 3.1, 5.4, 2.1]]

    setosa_prediction = model.predict(setosa_like)[0]
    virginica_prediction = model.predict(virginica_like)[0]

    assert setosa_prediction != virginica_prediction