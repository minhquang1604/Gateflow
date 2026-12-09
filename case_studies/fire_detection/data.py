"""Fire-detection images as a manifest CSV, and the numeric proxy
features drift monitoring reads it by.

The framework's drift detector runs a per-column Kolmogorov-Smirnov
test over ``dict[str, list[float]]`` --- it has no notion of a pixel
grid. Rather than bend the detector to fit images, this module gives
it what it already knows how to read: five interpretable numeric
statistics of each photograph (brightness, contrast, a colour-channel
mean, width, height). The manifest CSV these functions produce carries
those statistics plus a path to the actual image and its YOLO label
file; ``pipelines.py`` reads the paths and trains on the pixels,
monitoring never does.
"""

from __future__ import annotations

import os
import random
import zipfile
from pathlib import Path
from typing import Any

_ZIP_URL = (
    "https://raw.githubusercontent.com/Yusuf-ozen/Yolov8_Fire_Detection/"
    "main/datasets/Converted_data_yolov8_format/fire_detection.v1i.yolov8.zip"
)
# FIRE_DATA_ROOT lets the Airflow pods point this module at the copy
# already sitting on their hostPath mount (/opt/demo_data/fire_detection
# -- see the migration memory's Hazard 2) instead of downloading their
# own. Unset on this developer machine, so local runs are unaffected.
_ROOT = Path(os.environ.get("FIRE_DATA_ROOT", "experiments/data/fire_detection"))
_ZIP_PATH = _ROOT / "fire.zip"
_EXTRACT_DIR = _ROOT / "extracted"


def _ensure_extracted() -> Path:
    """Download the zip once, extract it once; reuse after that."""
    if (_EXTRACT_DIR / "train" / "images").exists():
        return _EXTRACT_DIR
    import urllib.request

    _ROOT.mkdir(parents=True, exist_ok=True)
    if not _ZIP_PATH.exists():
        with urllib.request.urlopen(_ZIP_URL, timeout=60) as resp:  # noqa: S310
            _ZIP_PATH.write_bytes(resp.read())
    with zipfile.ZipFile(_ZIP_PATH) as zf:
        zf.extractall(_EXTRACT_DIR)
    return _EXTRACT_DIR


def train_images_dir() -> Path:
    return _ensure_extracted() / "train" / "images"


def train_labels_dir() -> Path:
    return _ensure_extracted() / "train" / "labels"


def valid_images_dir() -> Path:
    """The fixed 10-image held-out split shipped with the dataset,
    used as YOLO's own validation set regardless of which manifest is
    training --- the governance experiment does not need to interpret
    validation images itself, only give the trainer somewhere to
    measure mAP against."""
    return _ensure_extracted() / "valid" / "images"


def valid_labels_dir() -> Path:
    return _ensure_extracted() / "valid" / "labels"


def monitored_feature_columns() -> list[str]:
    return ["brightness_mean", "contrast_std", "red_mean", "width", "height"]


def feature_columns() -> list[str]:
    return [*monitored_feature_columns(), "image_path", "label_path"]


def normalize_columns(df: Any) -> Any:
    missing = [c for c in feature_columns() if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df.reindex(columns=feature_columns())


def _image_stats(path: Path) -> dict[str, float]:
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"could not read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return {
        "brightness_mean": float(np.mean(gray)),
        "contrast_std": float(np.std(gray)),
        "red_mean": float(np.mean(img[:, :, 2])),  # BGR: index 2 is red
        "width": float(img.shape[1]),
        "height": float(img.shape[0]),
    }


def write_manifest_csv(
    path: str | Path, *, n_images: int, seed: int, offset: int = 0,
    record_root: str | Path | None = None,
) -> Path:
    """Sample ``n_images`` from the 240-image train pool (deterministic
    given ``seed``) and write a manifest with their proxy statistics
    and paths.

    ``offset`` shifts which images are eligible to be drawn from, so a
    "reference" and a "candidate" manifest can be built from
    non-overlapping slices of the same pool.

    ``record_root``, when given, is what gets written into the
    manifest's ``image_path``/``label_path`` columns in place of this
    machine's own extracted-data path -- the proxy statistics are
    still computed by reading the real, local files (there is no way
    to compute them otherwise), but the *paths recorded* point at
    wherever those same bytes live for whoever trains on this
    manifest. This is what lets one manifest be built here and trained
    on inside a cluster: point ``record_root`` at the hostPath (e.g.
    ``/opt/demo_data/fire_detection/extracted``) the Airflow pods
    mount the same images under, matching fraud's own convention of a
    dataset's ``storage_uri`` being a path meaningful to whichever
    runtime trains on it, not to the one that registered it.
    """
    import pandas as pd

    images_dir = train_images_dir()
    labels_dir = train_labels_dir()
    all_images = sorted(images_dir.glob("*.jpg"))
    pool = all_images[offset:] if offset else all_images
    if n_images > len(pool):
        raise ValueError(
            f"requested {n_images} images but only {len(pool)} available "
            f"(offset={offset}, pool_size={len(pool)})"
        )
    rng = random.Random(seed)
    chosen = rng.sample(pool, n_images)

    record_images_dir = Path(record_root) / "train" / "images" if record_root else images_dir
    record_labels_dir = Path(record_root) / "train" / "labels" if record_root else labels_dir

    rows = []
    for img_path in chosen:
        label_path = labels_dir / (img_path.stem + ".txt")
        stats = _image_stats(img_path)  # reads the real, local bytes
        stats["image_path"] = str(record_images_dir / img_path.name)
        stats["label_path"] = str(record_labels_dir / label_path.name)
        rows.append(stats)

    df = pd.DataFrame(rows, columns=feature_columns())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p
