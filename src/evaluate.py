"""Eval step: accuracy + latency metrics written to metrics.json."""
import json
import time
from pathlib import Path
import joblib
from sklearn.metrics import accuracy_score, f1_score

METRICS_PATH = Path("models/metrics.json")


def evaluate(model_path: str = "models/model.joblib") -> dict:
    bundle = joblib.load(model_path)
    model, X_test, y_test = bundle["model"], bundle["X_test"], bundle["y_test"]

    start = time.perf_counter()
    preds = model.predict(X_test)
    elapsed = time.perf_counter() - start

    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "f1_macro": round(f1_score(y_test, preds, average="macro"), 4),
        "latency_ms_per_pred": round(elapsed / len(X_test) * 1000, 4),
        "n_test": int(len(X_test)),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    evaluate()
