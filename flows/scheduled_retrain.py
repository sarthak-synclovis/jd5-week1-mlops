"""Continuous training trigger: re-runs the pipeline when new data appears.

Run once (checks and exits) — schedule it via cron, Prefect deployment, or GitHub Actions cron.
State (last seen data hash) is kept in .ct_state.json.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefect import flow

from flows.pipeline import training_pipeline
from src.ingest import ingest as ingest_fn

STATE = Path(".ct_state.json")


def data_fingerprint() -> str:
    path = ingest_fn()
    return hashlib.sha256(path.read_bytes()).hexdigest()


@flow(name="jd5-week1-continuous-training")
def continuous_training():
    fp = data_fingerprint()
    last = json.loads(STATE.read_text())["fingerprint"] if STATE.exists() else None
    if fp == last:
        print("No new data — skipping retrain.")
        return
    print("New data detected — retraining.")
    training_pipeline()
    STATE.write_text(json.dumps({"fingerprint": fp}))


if __name__ == "__main__":
    continuous_training()
