"""Week 1 main flow: ingest -> train -> eval -> deploy, with retries and failure alerting."""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prefect import flow, task

from src.deploy import deploy as deploy_fn
from src.evaluate import evaluate as evaluate_fn
from src.ingest import ingest as ingest_fn
from src.train import train as train_fn

ACCURACY_GATE = 0.85
LATENCY_GATE_MS = 50.0


def alert(message: str) -> None:
    """Send failure alert to Slack/Discord webhook if configured, else print."""
    url = os.environ.get("ALERT_WEBHOOK_URL")
    if not url:
        print(f"[ALERT] {message}")
        return
    payload = json.dumps({"text": message, "content": message}).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=10)
    except Exception as e:
        print(f"[ALERT] webhook failed ({e}): {message}")


def on_failure(flow_, flow_run, state):
    alert(f"Pipeline FAILED: {flow_run.name} — {state.message}")


@task(retries=3, retry_delay_seconds=10)
def ingest_task():
    return ingest_fn()


@task(retries=2, retry_delay_seconds=5)
def train_task(data_path):
    return train_fn(str(data_path), n_trials=int(os.environ.get("OPTUNA_TRIALS", "10")))


@task
def evaluate_task(model_path):
    return evaluate_fn(str(model_path))


@task
def gate_task(metrics: dict) -> bool:
    ok = metrics["accuracy"] >= ACCURACY_GATE and metrics["latency_ms_per_pred"] <= LATENCY_GATE_MS
    if not ok:
        alert(f"Deployment gate BLOCKED promotion: {metrics}")
        raise ValueError(f"Gate failed: {metrics} (need acc>={ACCURACY_GATE}, latency<={LATENCY_GATE_MS}ms)")
    print("Deployment gate passed")
    return ok


@task
def deploy_task(model_path):
    return deploy_fn(str(model_path))


@flow(name="jd5-week1-pipeline", on_failure=[on_failure])
def training_pipeline():
    data = ingest_task()
    model = train_task(data)
    metrics = evaluate_task(model)
    gate_task(metrics)
    deploy_task(model)
    return metrics


if __name__ == "__main__":
    training_pipeline()
