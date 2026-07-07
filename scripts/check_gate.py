"""Standalone deployment gate for CI: reads metrics.json, exits 1 below thresholds."""
import json
import sys
from pathlib import Path

ACCURACY_GATE = 0.85
LATENCY_GATE_MS = 50.0

metrics = json.loads(Path("models/metrics.json").read_text())
print(f"Metrics: {metrics}")
print(f"Gates: accuracy >= {ACCURACY_GATE}, latency <= {LATENCY_GATE_MS} ms/pred")

if metrics["accuracy"] < ACCURACY_GATE:
    print("BLOCKED: accuracy below gate")
    sys.exit(1)
if metrics["latency_ms_per_pred"] > LATENCY_GATE_MS:
    print("BLOCKED: latency above gate")
    sys.exit(1)
print("Gate passed — promotion allowed.")
