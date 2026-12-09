# Running Gateflow with your existing MLflow and Airflow

Gateflow ships as one image, `ghcr.io/minhquang1604/gateflow`. It doesn't
replace MLflow or Airflow. It sits next to them: Airflow still executes
training, MLflow still tracks runs, and Gateflow decides whether a
retrain may happen and whether its result may be promoted, recording why
in its own database.

```
          ┌──────────── Gateflow (this image) ────────────┐
          │ readiness → eligibility → approval → promotion │
          │      decision record (own Postgres)            │
          └──────┬──────────────────────────▲──────────────┘
   trigger DAG   │ REST                     │ callbacks (X-Console-Token)
                 ▼                          │
          your Airflow ── mlops_training_pipeline ──► your MLflow
```

## 1. Start Gateflow

```bash
curl -LO https://github.com/minhquang1604/Gateflow/releases/latest/download/compose.yml
curl -L  https://github.com/minhquang1604/Gateflow/releases/latest/download/gateflow.env.example -o .env
# Edit .env: MLFLOW_TRACKING_URI, AIRFLOW_BASE_URL, CONSOLE_WRITE_TOKEN
docker compose up -d
```

The console is at `http://localhost:8000`. The database schema is
migrated on start.

To keep Gateflow's records in a Postgres you already run, set
`DATABASE_URL` in `.env` and start only the two Gateflow services:
`docker compose up -d --no-deps gateflow serving`.

Without compose:

```bash
docker run -d -p 8000:8000 \
  -e DATABASE_URL=postgresql+psycopg://user:pass@db:5432/gateflow \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  -e AIRFLOW_BASE_URL=http://airflow:8080 \
  -e CONSOLE_WRITE_TOKEN=... \
  ghcr.io/minhquang1604/gateflow:latest
```

## 2. Connect your Airflow

Gateflow starts training by triggering a DAG. The DAG reports back over
HTTP and never imports Gateflow, so it runs on a stock Airflow 2.x with
no SQLAlchemy conflicts.

1. Copy `mlops_training_pipeline.py` from the release assets into your
   `dags/` folder. Optionally copy `mlops_drift_check.py` too, for
   scheduled drift checks.
2. Make sure Airflow's Python environment has `httpx` and `mlflow`.
3. Set these in the environment of the scheduler and workers:

   | Variable | Value |
   |---|---|
   | `APP_BASE_URL` | Where Airflow reaches Gateflow, e.g. `http://gateflow-host:8000` |
   | `SERVING_BRIDGE_URL` | e.g. `http://gateflow-host:8001` (empty to skip model reloads) |
   | `CONSOLE_WRITE_TOKEN` | The same value as in Gateflow's `.env` |

4. Enable the REST API's basic auth so Gateflow can trigger runs:
   `AIRFLOW__API__AUTH_BACKENDS=airflow.api.auth.backend.basic_auth`.

## 3. Point it at your training code

The DAG's `train` task imports your training function by
`module:callable`: the `training_entrypoint` you pass to
`RetrainingWorkflow.run(...)` or set on a schedule, while `pipeline_id`
names the DAG (`mlops_training_pipeline`). That module only has to be
importable from Airflow (on `PYTHONPATH` or installed). It must not
import `mlops_framework`.
[`case_studies/fraud_detection/pipelines.py`](../case_studies/fraud_detection/pipelines.py)
is a complete example of the function's contract.

## Checking the connection

- `http://localhost:8000/ready` answers 200 once the database is reachable.
- The console's Airflow and MLflow pages show "unavailable" with a reason
  if either URL is wrong.
- A first run that fails at `resolve_context` with 401/503 means
  `CONSOLE_WRITE_TOKEN` differs between Gateflow and Airflow, or
  `APP_BASE_URL` is unreachable from Airflow.
