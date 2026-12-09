"""Does the governance chain still work when the representation itself
changes -- pixels and bounding boxes, not rows and columns -- and does
it still work through the same real Airflow executor E1-E4 use, not a
lighter stand-in?

E1-E4 measure one lifecycle end to end: fraud detection, tabular
features, XGBoost, real Airflow. This changes three things at once:
domain (real photographs, not financial records), task shape (object
detection, not classification), and model family (YOLOv8n, fine-tuned
from pretrained COCO weights, not gradient-boosted trees) --- while
keeping the fourth axis, the executor, identical: the same
``AirflowOrchestrator``, the same DAG (``mlops_training_pipeline``),
the same LocalExecutor subprocess model, the same three quality gates.
Because three things change together, this is a demonstration that the
chain tolerates all of them changing at once, not a controlled
ablation isolating which one matters -- the paper should not claim
more than that.

At the boundary the drift detector actually sees, nothing is new:
:class:`ScipyDriftDetector` still runs a KS-test over five numeric
image statistics (brightness, contrast, a colour-channel mean, width,
height) exactly as it ran over 29 financial features for fraud. What
changed is only what produced those numbers and what the training
pipeline does with the underlying data --- here, real pixels and
YOLO-format labels, fine-tuned for 15 epochs at a reduced image size,
executed as a real Airflow DAG run rather than an in-process call.

Two changes were required in shared, already-reported-against code to
make this possible, both additive and backward-compatible (verified:
fraud's own default behaviour is unchanged):

* ``mlops_training_pipeline.py``'s ``validate_metrics`` gate checked a
  hardcoded ``(f1, precision, recall)`` -- fraud's own metric names,
  never meant to be every pipeline's. It now reads
  ``metadata.required_metrics``, defaulting to exactly the old tuple
  when a caller does not set it.
* the Airflow image gained ``torch``/``ultralytics`` (CPU wheels; this
  cluster has no GPU), and ``opencv-python`` -- ultralytics' own
  dependency, not ours -- was swapped for ``opencv-python-headless``:
  the GUI build needs X11 libraries a minimal image does not carry.

Five scenarios, not two, and not a quick sanity check: the same five
conditions E2 tests on fraud data (no_drift, insufficient_data,
rejected, below_floor, promote), replayed here so RQ2's enforcement
claim -- not just RQ1's provenance claim -- is tested on a domain the
policies were never tuned against. No B0 baseline: the
baseline-vs-governed question is already settled by E2; what this adds
is evidence that Gateflow's *own* enforcement generalises. Promotion
compares mAP50 against a floor rather than f1 -- object detection's
usual accuracy figure, which PromotionConfig.min_metrics accepts as-is,
since the governance layer was never told what metric name to expect.

Every scenario shares one ``DatasetVersion`` (the 180-image reference
manifest is what ``train_yolo`` actually fits, via the version's
recorded ``storage_uri``) -- exactly the pattern E2 uses for fraud,
where one dataset version is fixed across all five scenarios and only
the drift-comparison window and the policy under test vary. State
carries across scenarios in run order: ``no_drift`` and ``rejected``
need no existing production model and run first; ``promote`` runs
third, establishing one; ``insufficient_data`` runs fourth so its
row-count check has a production version to compare against (matching
this case study's original two-scenario design exactly); ``below_floor``
runs last and needs nothing from the others. Two of the five --
``promote`` and ``below_floor`` -- reach real training on the real
Airflow DAG; the other three are refused before a training run starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RESULTS = Path("experiments/results")

#: Where the Airflow pods' hostPath mount holds the same images this
#: script reads locally to compute proxy statistics -- see the
#: migration memory's Hazard 2 and FIRE_DATA_ROOT in the ConfigMap.
POD_DATA_ROOT = "/opt/demo_data/fire_detection"


def _feature_frame(csv_path: str, columns: list[str]) -> dict[str, list[float]]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    return {col: df[col].astype(float).tolist() for col in columns}


def run_scenario(
    session: Any,
    *,
    label: str,
    dataset_version_id: int,
    model_id: int,
    reference_csv: str,
    candidate_csv: str,
    eligibility_min_new_rows: int | None,
    approved: bool,
    min_map50: float,
    require_drift_to_retrain: bool | None = None,
    epochs: int,
    imgsz: int,
    timeout: float,
    airflow_url: str,
    mlflow_uri: str,
    mlflow_uri_internal: str,
    mlflow_experiment: str,
) -> dict[str, Any]:
    from case_studies.fire_detection.data import monitored_feature_columns
    from mlops_framework.approval.base import AutoApproveGate, DenyAllGate
    from mlops_framework.database.models.dataset_version import DatasetVersion
    from mlops_framework.database.models.model import Model as ModelRow
    from mlops_framework.dataset.manager import DatasetManager
    from mlops_framework.drift.detector import DriftConfig, DriftService, ScipyDriftDetector
    from mlops_framework.governance.eligibility import EligibilityConfig
    from mlops_framework.governance.promotion import PromotionConfig
    from mlops_framework.orchestration.airflow import AirflowOrchestrator
    from mlops_framework.readiness.engine import TrainingPolicy
    from mlops_framework.tracking.mlflow import MLflowTracker
    from mlops_framework.training.manager import TrainingManager
    from mlops_framework.training.service import TrainingService
    from mlops_framework.workflow.retraining import RetrainingWorkflow

    orchestrator = AirflowOrchestrator(
        base_url=airflow_url, username="airflow", password="airflow"
    )
    tracker = MLflowTracker(
        tracking_uri=mlflow_uri, experiment_name=mlflow_experiment,
        # Real bug, found and fixed in E1's re-verification on this same
        # cluster: without this, the pod running train_yolo received this
        # same host-facing URI and tried to log the model against it --
        # "localhost" inside that pod is the pod itself, not the tracking
        # server, so model/dataset logging failed silently there. See
        # MLflowTracker's docstring.
        remote_tracking_uri=mlflow_uri_internal,
    )
    dm = DatasetManager(session)
    service = TrainingService(
        training_manager=TrainingManager(session, dm),
        orchestrator=orchestrator,
        tracker=tracker,
    )
    workflow = RetrainingWorkflow(
        session,
        training_service=service,
        drift_service=DriftService(session, ScipyDriftDetector()),
        approval_gate=AutoApproveGate() if approved else DenyAllGate(),
        actor="experiments:e6",
    )

    cols = monitored_feature_columns()
    outcome = workflow.run(
        dataset_version=session.get(DatasetVersion, dataset_version_id),
        model=session.get(ModelRow, model_id),
        training_policy=TrainingPolicy(required_size=10),
        eligibility_config=EligibilityConfig(
            min_new_rows=eligibility_min_new_rows,
            require_drift_to_retrain=require_drift_to_retrain,
        ),
        promotion_config=PromotionConfig(
            min_metrics={"mAP50": min_map50}, must_beat_production=False,
            allow_cold_start=True,
        ),
        drift_config=DriftConfig(correction="bonferroni"),
        reference_data=_feature_frame(reference_csv, cols),
        current_data=_feature_frame(candidate_csv, cols),
        # dag_id, not "module:callable" -- this run goes through the
        # real Airflow DAG. The callable itself travels in run_metadata
        # ("training_entrypoint") for the DAG to resolve at train time,
        # exactly as fraud's own E2 runs do (see e2_gateflow.py).
        pipeline_id="mlops_training_pipeline",
        training_entrypoint="case_studies.fire_detection.pipelines:train_yolo",
        trigger_type="SCHEDULED",
        training_timeout=timeout,
        run_metadata={
            # train()'s training_config only picks up extra pipeline
            # config from metadata.parameters (see the DAG's train()) --
            # epochs/imgsz sitting at the top level here were silently
            # dropped, so every prior run trained on train_yolo's own
            # hardcoded default (epochs=2) regardless of --epochs.
            "parameters": {"epochs": epochs, "imgsz": imgsz},
            "model_name": "fire-detection-yolov8n",
            # validate_metrics' override -- see this module's docstring.
            "required_metrics": ["mAP50", "precision", "recall"],
        },
    )
    session.commit()
    orchestrator.close()

    stopped = None
    if not outcome.promoted:
        for step in reversed(outcome.steps):
            if not step.passed:
                stopped = step.name
                break
    metrics = None
    if outcome.model_version_id:
        from mlops_framework.database.models.model_version import ModelVersion

        mv = session.get(ModelVersion, outcome.model_version_id)
        if mv and mv.metrics_json:
            metrics = json.loads(mv.metrics_json)
    return {
        "label": label,
        "outcome": "PROMOTE" if outcome.promoted else "BLOCK",
        "stopped_at": stopped,
        "blocked_reason": outcome.blocked_reason,
        "decision_id": outcome.decision_id,
        "model_version_id": outcome.model_version_id,
        "steps": [s.name for s in outcome.steps],
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database-url", required=True)
    ap.add_argument("--airflow", default="http://localhost:8080")
    ap.add_argument("--mlflow", default="http://localhost:5000")
    ap.add_argument(
        "--mlflow-internal", default="http://mlflow:5000",
        help="URI the Airflow-side pipeline uses to log the model/dataset "
             "-- must be the in-cluster service DNS name, not --mlflow's "
             "host-facing NodePort address. See MLflowTracker's docstring.",
    )
    ap.add_argument("--experiment", default="fire-detection-domain-check")
    ap.add_argument("--data-dir", default="experiments/data/fire_detection/manifests")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default="e6_vision.json")
    args = ap.parse_args(argv)

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from case_studies.fire_detection import data as fire
    from mlops_framework.database import models  # noqa: F401
    from mlops_framework.database.models.dataset import Dataset
    from mlops_framework.database.models.dataset_version import DatasetVersion
    from mlops_framework.database.models.model import Model as ModelRow

    data_dir = Path(args.data_dir)
    # 240 images total in the train pool. Reference draws from the
    # first 180 (offset=0); both candidates draw from the disjoint
    # remaining 60 (offset=180), so no image can appear in both a
    # reference and a candidate manifest. record_root points the
    # image_path/label_path columns at the Airflow pods' hostPath copy
    # of the same files, not this machine's -- the manifest is read
    # locally (for the proxy stats and the drift comparison below) but
    # trained on inside the cluster.
    pod_extracted = f"{POD_DATA_ROOT}/extracted"
    reference_csv = fire.write_manifest_csv(
        data_dir / "reference.csv", n_images=180, seed=1, offset=0,
        record_root=pod_extracted,
    )
    full_csv = fire.write_manifest_csv(
        data_dir / "candidate_full.csv", n_images=40, seed=2, offset=180,
        record_root=pod_extracted,
    )
    small_csv = fire.write_manifest_csv(
        data_dir / "candidate_small.csv", n_images=5, seed=3, offset=180,
        record_root=pod_extracted,
    )

    session = sessionmaker(bind=create_engine(args.database_url))()

    # Unique-constrained names; a second run reuses the identity (new
    # DatasetVersion, new decision) instead of failing on a duplicate.
    dataset = session.query(Dataset).filter_by(name="fire-detection").first()
    if dataset is None:
        dataset = Dataset(name="fire-detection")
        session.add(dataset)
        session.flush()
    next_version = (
        session.query(DatasetVersion).filter_by(dataset_id=dataset.id).count() + 1
    )
    # storage_uri is the manifest's *pod* path too -- train() on the
    # scheduler reads it with pandas exactly like fraud's own
    # /opt/demo_data/dataset_v2.csv. The manifest file itself still
    # needs copying into the node's hostPath; this script does not do
    # that automatically (see the accompanying docker cp step).
    ref_version = DatasetVersion(
        dataset_id=dataset.id, version_number=next_version,
        storage_uri=f"{POD_DATA_ROOT}/manifests/reference.csv",
        checksum="0" * 64, schema_hash="0" * 64, row_count=180,
    )
    session.add(ref_version)
    model = session.query(ModelRow).filter_by(name="fire-detection-yolov8n").first()
    if model is None:
        model = ModelRow(name="fire-detection-yolov8n")
        session.add(model)
    session.commit()

    # The five scenarios E2 runs on fraud data, replayed here. Order
    # matters: no_drift and rejected need no existing production model
    # and go first; promote goes third, establishing one;
    # insufficient_data goes fourth so its row-count check has a
    # production version to compare against (0 new rows since the same
    # 180-row DatasetVersion promoted in scenario 3 -- the mechanism
    # this case study originally shipped with); below_floor is
    # independent of production state and goes last. Only promote and
    # below_floor reach a real training run.
    scenarios = [
        {
            "label": "no_drift", "justified": False, "expected": "BLOCK",
            "expected_gate": "eligibility",
            "candidate_csv": reference_csv,  # identical to reference: KS
            # statistic is 0 and p=1.0 for every feature by construction,
            # the same "zero injected shift" control E2 uses for fraud.
            "eligibility_min_new_rows": None, "approved": True,
            "require_drift_to_retrain": True, "min_map50": 0.02,
            "note": "drift required to retrain, none found",
        },
        {
            "label": "rejected", "justified": False, "expected": "BLOCK",
            "expected_gate": "approval",
            "candidate_csv": full_csv,
            "eligibility_min_new_rows": None, "approved": False,
            "require_drift_to_retrain": None, "min_map50": 0.02,
            "note": "operator denies",
        },
        {
            "label": "promote", "justified": True, "expected": "PROMOTE",
            "expected_gate": None,
            "candidate_csv": full_csv,
            "eligibility_min_new_rows": None, "approved": True,
            "require_drift_to_retrain": None, "min_map50": 0.1,
            "note": "disjoint 40-image candidate, low floor -> real training",
        },
        {
            "label": "insufficient_data", "justified": False, "expected": "BLOCK",
            "expected_gate": "eligibility",
            "candidate_csv": small_csv,
            "eligibility_min_new_rows": 20, "approved": True,
            "require_drift_to_retrain": None, "min_map50": 0.02,
            "note": "same DatasetVersion just promoted -> 0 new rows",
        },
        {
            "label": "below_floor", "justified": False, "expected": "BLOCK",
            "expected_gate": "promotion",
            "candidate_csv": full_csv,
            "eligibility_min_new_rows": None, "approved": True,
            "require_drift_to_retrain": None, "min_map50": 0.75,
            "note": "real training, floor set above what this fit reaches",
        },
    ]

    rows = []
    for sc in scenarios:
        print(f"\n[{sc['label']}] {sc['note']} -> expect {sc['expected']}"
              f"{' at ' + sc['expected_gate'] if sc['expected_gate'] else ''}")
        r = run_scenario(
            session, label=sc["label"],
            dataset_version_id=ref_version.id, model_id=model.id,
            reference_csv=str(reference_csv),
            candidate_csv=str(sc["candidate_csv"]),
            eligibility_min_new_rows=sc["eligibility_min_new_rows"],
            approved=sc["approved"],
            require_drift_to_retrain=sc["require_drift_to_retrain"],
            min_map50=sc["min_map50"],
            epochs=args.epochs, imgsz=args.imgsz, timeout=args.timeout,
            airflow_url=args.airflow, mlflow_uri=args.mlflow,
            mlflow_uri_internal=args.mlflow_internal,
            mlflow_experiment=args.experiment,
        )
        ok = r["outcome"] == sc["expected"] and (
            sc["expected_gate"] is None or r["stopped_at"] == sc["expected_gate"]
        )
        r["justified"] = sc["justified"]
        r["expected"] = sc["expected"]
        r["expected_gate"] = sc["expected_gate"]
        r["correct"] = ok
        print(f"  -> {r['outcome']} / {r['stopped_at']}"
              f"  {'correct' if ok else 'UNEXPECTED'}"
              + (f"  metrics={r['metrics']}" if r.get("metrics") else ""))
        rows.append(r)

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / args.out
    out.write_text(json.dumps(
        {"dataset": "fire-detection", "model_family": "yolov8n",
         "backend": "airflow", "scenarios": rows},
        indent=2))
    correct = sum(1 for r in rows if r["correct"])
    print(f"\n{correct}/{len(rows)} scenarios correct")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
