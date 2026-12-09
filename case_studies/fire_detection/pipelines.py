"""Training entrypoint for the vision-domain portability check.

Same result contract as the other case studies' pipelines --- status,
metrics, artifact_path, params, pipeline --- so every orchestrator
captures it identically. Everything inside that contract is real
object-detection training: YOLOv8n fine-tuned from pretrained COCO
weights on the images the manifest CSV points at, promoted on mAP50
rather than f1.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


def _build_yolo_dataset(manifest_df: Any, workdir: Path) -> Path:
    """Materialise a manifest's rows as a YOLO-format directory
    (images/ + labels/, symlinked rather than copied --- the images
    already live on disk, no need to duplicate megapixels) plus the
    ``data.yaml`` ultralytics expects, and return that yaml's path."""
    from case_studies.fire_detection.data import valid_images_dir

    images_dir = workdir / "images"
    labels_dir = workdir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    for _, row in manifest_df.iterrows():
        img_src = Path(row["image_path"])
        lbl_src = Path(row["label_path"])
        (images_dir / img_src.name).symlink_to(img_src)
        if lbl_src.exists():
            (labels_dir / lbl_src.name).symlink_to(lbl_src)

    data_yaml = workdir / "data.yaml"
    data_yaml.write_text(
        f"train: {images_dir.resolve()}\n"
        f"val: {valid_images_dir().resolve()}\n"
        "nc: 1\n"
        "names: ['fire']\n"
    )
    return data_yaml


def train_yolo(config: dict) -> dict:
    """Fine-tune YOLOv8n on the fire-detection images a manifest CSV
    points at.

    Reads ``csv_uri`` from ``config`` (the framework forwards
    ``dataset_version.storage_uri``) --- a manifest written by
    :func:`case_studies.fire_detection.data.write_manifest_csv`, not
    the images themselves; the paths inside it are what get trained
    on.
    """
    try:
        import pandas as pd  # type: ignore[import-not-found]
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - env dependent
        return {
            "status": "FAILED",
            "error": f"train_yolo requires ultralytics, pandas: {exc}",
            "pipeline": "fire-detection-yolov8",
        }

    # Defensive, not just the one-time global setting done at install
    # time: ultralytics' own MLflow autolog would otherwise start a
    # second, unrelated run against whatever MLFLOW_TRACKING_URI is in
    # the environment, fighting the tracker_run_id this function is
    # given below.
    try:
        from ultralytics import settings as yolo_settings

        yolo_settings.update({"mlflow": False})
    except Exception:  # noqa: BLE001 - cosmetic; training still works
        pass

    params = {
        "epochs": int(config.get("epochs", 2)),
        "imgsz": int(config.get("imgsz", 320)),
        "batch": int(config.get("batch", 8)),
        "seed": int(config.get("seed", 42)),
    }

    csv_uri = config.get("csv_uri")
    if not csv_uri:
        return {
            "status": "FAILED",
            "error": "train_yolo requires 'csv_uri' in config",
            "pipeline": "fire-detection-yolov8",
        }

    from case_studies.fire_detection.data import normalize_columns

    try:
        df = normalize_columns(pd.read_csv(csv_uri))
    except (ValueError, OSError) as exc:
        return {
            "status": "FAILED",
            "error": f"{exc} (source: {csv_uri})",
            "pipeline": "fire-detection-yolov8",
        }

    workdir = Path(tempfile.mkdtemp(prefix="fire-yolo-run-"))
    try:
        data_yaml = _build_yolo_dataset(df, workdir / "dataset")
        model = YOLO("yolov8n.pt")
        results = model.train(
            data=str(data_yaml),
            epochs=params["epochs"],
            imgsz=params["imgsz"],
            batch=params["batch"],
            seed=params["seed"],
            workers=0,
            verbose=False,
            plots=False,
            project=str(workdir / "runs"),
        )
    except Exception as exc:  # noqa: BLE001 - a training failure is a result
        shutil.rmtree(workdir, ignore_errors=True)
        return {
            "status": "FAILED",
            "error": f"YOLOv8 training failed: {exc}",
            "pipeline": "fire-detection-yolov8",
        }

    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50-95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }
    # "n_rows", not "n_images": the shared Airflow DAG's validate_row_count
    # gate reads params.n_rows generically across every pipeline (rows of
    # any kind, not just tabular ones) to confirm training actually
    # consumed the row count the DatasetVersion was registered with.
    params.update({"n_rows": int(len(df))})

    best_weights = workdir / "runs" / "train" / "weights" / "best.pt"
    artifact_path = str(best_weights) if best_weights.exists() else None

    tracker_run_id = config.get("tracker_run_id")
    mlflow_logging_warning: str | None = None
    if tracker_run_id and artifact_path:
        try:
            import mlflow  # type: ignore[import-not-found]
        except ImportError:
            pass
        else:
            try:
                tracking_uri = config.get("tracking_uri")
                if tracking_uri:
                    mlflow.set_tracking_uri(tracking_uri)
                with mlflow.start_run(run_id=tracker_run_id):
                    mlflow.log_params(params)
                    mlflow.log_metrics(metrics)
                    mlflow.log_artifact(artifact_path)
            except Exception as exc:  # pragma: no cover - env dependent
                mlflow_logging_warning = str(exc)
                print(f"[fire-detection-yolov8] mlflow logging failed: {exc}")

    print(json.dumps({"params": params, "metrics": metrics}))

    result: dict[str, Any] = {
        "status": "SUCCESS",
        "metrics": metrics,
        "artifact_path": artifact_path or "",
        "params": params,
        "pipeline": "fire-detection-yolov8",
    }
    if mlflow_logging_warning is not None:
        result["warning"] = mlflow_logging_warning
    return result
