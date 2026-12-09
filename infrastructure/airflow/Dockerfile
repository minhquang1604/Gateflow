# Airflow image for the MLOps Framework.
#
# This image does NOT install the `mlops_framework` package. Airflow
# 2.10.4 pins `SQLAlchemy==1.4.x` internally, and its own ORM models
# use a style SQLAlchemy 2.0 rejects (`MappedAnnotationError`) — the
# framework's own models require `sqlalchemy>=2.0.0`
# (`Mapped`/`mapped_column`). The two cannot coexist in one Python
# environment.
#
# `infrastructure/airflow/dags/mlops_training_pipeline.py` therefore
# talks to the framework over HTTP (`APP_BASE_URL`) instead of
# importing it — see that file's module docstring. The only things
# this image needs are:
#
#   * Airflow itself (from the base image).
#   * The case-study pipeline modules (`case_studies/*`), which have
#     zero `mlops_framework` imports, and their runtime deps (mlflow
#     client, xgboost, scikit-learn, pandas — installed for logging
#     to MLflow directly and running `train_xgboost`).
#   * httpx, for the DAG's calls to the app's internal API and the
#     ServingBridge.
#
# DAGs are baked into the image. docker-compose bind-mounted them for
# local editing, but ECS has no bind mount — without the COPY below
# /opt/airflow/dags is empty and Airflow registers zero DAGs.

FROM apache/airflow:2.10.4-python3.11

USER root

ENV AIRFLOW_HOME=/opt/airflow \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

USER airflow

WORKDIR /opt/airflow

# Runtime deps required by case_studies/*/pipelines.py and the DAG's
# HTTP calls. Pin versions for reproducible deployments; revisit if
# Airflow breaks these versions.
COPY --chown=airflow:root infrastructure/airflow/requirements.txt /tmp/requirements.txt
# --extra-index-url, not --index-url: torch resolves the CPU-only wheel
# from PyTorch's own index (no CUDA deps, ~190MB instead of several GB
# — this cluster has no GPU), while ultralytics and everything else
# still resolves from PyPI. Using --index-url alone would restrict
# every package in the file to PyTorch's index and fail to find them.
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /tmp/requirements.txt
# ultralytics declares a hard dependency on `opencv-python` (the GUI
# build), which needs X11/GTK system libraries this slim base image
# does not have (confirmed: ImportError: libxcb.so.1). pip has no way
# to substitute `opencv-python-headless` for it during resolution --
# they are different package names providing the same cv2 module --
# so it is swapped in as an explicit follow-up rather than pinned in
# requirements.txt, where it would just get overwritten right back.
RUN pip uninstall -y opencv-python && \
    pip install --no-cache-dir opencv-python-headless==5.0.0.93

# Case study pipeline modules (e.g. case_studies.fraud_detection.
# pipelines) — the DAG's `train` task imports these by module path.
# Copied without the rest of the framework source tree so this image
# never has `mlops_framework` importable.
COPY --chown=airflow:root case_studies /opt/case_studies

# DAG definitions. Baked in rather than mounted — see the header.
COPY --chown=airflow:root infrastructure/airflow/dags /opt/airflow/dags

# /opt so `import case_studies.<study>.pipelines` resolves against
# /opt/case_studies. The base image sets no PYTHONPATH, so this is
# the full value rather than an append.
ENV PYTHONPATH=/opt/airflow/dags:/opt

USER root
COPY infrastructure/airflow/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
USER airflow

ENTRYPOINT ["/entrypoint.sh"]
