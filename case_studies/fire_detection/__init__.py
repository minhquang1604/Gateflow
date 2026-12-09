"""Fire detection (YOLOv8) — the vision-domain portability check.

The furthest point from credit-card fraud detection this repository
reaches: real photographs, real bounding-box annotations, object
detection rather than classification, a convolutional model fine-tuned
from pretrained COCO weights rather than a tree-based model over
tabular features. This changes domain, model family and task shape at
once, so it is a demonstration that the governance chain tolerates all
three changing together, not a controlled ablation isolating which one
matters --- the paper should not claim more than that.

Dataset: 260 fire-detection images (240 train / 10 valid / 10 test),
single class, YOLOv8-format labels, exported from Roboflow Universe
under CC BY 4.0 (workspace ``yusufozen``, project
``fire_detection-yiy75``, https://universe.roboflow.com/yusufozen/
fire_detection-yiy75/dataset/1), bundled directly in a public GitHub
repository (github.com/Yusuf-ozen/Yolov8_Fire_Detection) so it can be
fetched with a single unauthenticated download. Cached once at
``experiments/data/fire_detection/`` rather than re-fetched per run,
for the same reason every other case study's data is.

Monitoring and training see different representations of the same row:
drift monitoring reads five numeric image statistics (brightness,
contrast, a colour-channel mean, width, height) --- the framework's
:class:`ScipyDriftDetector` has no notion of a pixel grid, only of a
per-column Kolmogorov-Smirnov test over numbers, so this is what it is
given to read. The training pipeline in ``pipelines.py`` fine-tunes
YOLOv8n on the actual pixels and the actual bounding-box labels
underneath those numbers. Promotion here compares ``mAP50``, not
``f1`` --- object detection's usual accuracy figure --- which
``PromotionConfig.min_metrics`` accepts as-is: the governance layer
was never told what metric name to expect.

Not evaluated the way fraud detection is: no Airflow DAG (trained via
the local backend --- ``LocalDockerOrchestrator`` + a real
``MLflowTracker``, the same orchestrator E3 used to prove backend
portability on fraud data; re-proving that here would test the same
claim a second time rather than a new one), no baseline B0, no
five-scenario sweep, and only two fine-tuning epochs at a reduced
image size --- enough to produce a real, imperfect, genuinely trained
detector, not a claim of a production-quality model. See
``experiments/e6_vision.py``.
"""
