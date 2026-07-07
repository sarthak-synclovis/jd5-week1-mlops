"""Smoke test: production model loads and returns sane predictions on 5 inputs."""
from pathlib import Path
import joblib

MODEL = Path("models/production/model.joblib")

SAMPLES = [
    "United defeats Rangers in overtime thriller",
    "TechNova shares rise after strong earnings report",
    "Researchers develop faster algorithm for machine learning",
    "Government announces new policy on trade",
    "Championship final set between City and Bears",
]


def test_model_file_exists():
    assert MODEL.exists(), "No promoted model found — run the pipeline first."


def test_five_predictions():
    model = joblib.load(MODEL)["model"]
    preds = model.predict(SAMPLES)
    assert len(preds) == 5
    assert all(0 <= p <= 3 for p in preds), f"Prediction out of label range: {preds}"


def test_predict_proba_shape():
    model = joblib.load(MODEL)["model"]
    proba = model.predict_proba(SAMPLES)
    assert proba.shape == (5, 4)
