# JD#5 Week 1 — ML Pipeline + CI/CD/CT (Zero-Cost)

End-to-end training pipeline with hyperparameter tuning, data validation,
deployment gate, smoke tests, and continuous training. Everything runs locally
and free. Tested end-to-end.

## Quick start

```bash
pip install -r requirements.txt
python flows/pipeline.py          # full run: ingest -> train -> eval -> gate -> deploy
python scripts/check_gate.py      # standalone gate check
pytest tests/ -v                  # smoke tests against promoted model
python flows/scheduled_retrain.py # continuous-training check (run twice: 2nd skips)
```

First run takes ~1–2 min on CPU (Optuna, 10 trials — set OPTUNA_TRIALS=5 for faster).

## What maps to which JD task

| JD Task | Where |
|---|---|
| End-to-end pipeline | `flows/pipeline.py` (Prefect: ingest → train → eval → deploy) |
| Retry/failure alerting | `@task(retries=...)` + `alert()` webhook in `flows/pipeline.py` |
| Hyperparameter optimization | Optuna in `src/train.py` (C, ngram range, min_df) |
| CI data validation | `validation/validate_data.py` (Great Expectations, 7 expectations) |
| Smoke tests | `tests/test_smoke.py` (load promoted model, 5 predictions) |
| Deployment gate | `scripts/check_gate.py` + `gate_task` (acc ≥ 0.85, latency ≤ 50ms/pred) |
| Continuous training trigger | `flows/scheduled_retrain.py` (data fingerprint) + CI cron |

## Alerting

Set a free Slack or Discord webhook:
```bash
export ALERT_WEBHOOK_URL="https://hooks.slack.com/services/..."
```
Unset, alerts print to console — fine for local dev.

## CI (GitHub Actions, free)

`.github/workflows/ci.yml` runs on every push/PR:
ingest → GE validation → pipeline → gate → smoke tests.
A daily cron job runs the continuous-training check.
Use a **public repo** for unlimited free minutes. Add `ALERT_WEBHOOK_URL` as a repo secret.

## Data

`src/ingest.py` pulls a 2,000-row AG News sample from GitHub; if offline it
falls back to the bundled `data/sample_data.csv` so the pipeline always runs.

## Exercises for the student (don't skip these)

1. Break the gate: set `ACCURACY_GATE = 0.99` and watch CI block promotion. Screenshot it.
2. Break the data: inject a null row into `data/raw.csv` and watch GE fail the build.
3. Trigger a retrain: change `sample_size` in ingest and confirm `scheduled_retrain.py` detects it.
4. Point `ALERT_WEBHOOK_URL` at a real Slack/Discord webhook and force a failure.

These four screenshots + the DAG run screenshot = the Week 1 evidence pack.
