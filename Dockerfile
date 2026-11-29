FROM python:3.12-slim

ARG TORCH_VERSION=2.12.1
ARG TORCHVISION_VERSION=0.27.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    MODEL_DIR=/models \
    MODEL_MODE=btxrd_fold1 \
    MODEL_DEVICE=cpu \
    DETECTOR_CONF=0.025 \
    ENABLE_API_DOCS=false \
    RATE_LIMIT_REQUESTS=30 \
    RATE_LIMIT_WINDOW_SECONDS=60 \
    FORWARDED_ALLOW_IPS=127.0.0.1

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/backend/requirements.inference.txt /tmp/requirements.inference.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    && python -m pip install -r /tmp/requirements.inference.txt \
    && python -m pip install --no-deps ultralytics==8.4.81

COPY api/__init__.py api/__main__.py api/config.py api/inference.py api/main.py api/schemas.py ./api/
COPY src/__init__.py ./src/
COPY src/data/__init__.py src/data/prepare_dataset.py src/data/osgdf_preprocessing.py ./src/data/
COPY src/models/__init__.py src/models/btxrd_head_detector.py src/models/btxrd_classifier.py src/models/btxrd_head_data.py src/models/train_handoff.py ./src/models/
COPY src/utils/__init__.py src/utils/relational_head.py src/utils/allmlp_decoder.py src/utils/bilra_attention.py src/utils/roi_partition.py src/utils/rtrb.py ./src/utils/
COPY deploy/__init__.py ./deploy/
COPY deploy/backend/__init__.py deploy/backend/checkpoints.json deploy/backend/fetch_models.py deploy/backend/start.py deploy/backend/healthcheck.py ./deploy/backend/

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /models \
    && chown -R appuser:appuser /app /models
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=15s --start-period=180s --retries=3 CMD ["python", "deploy/backend/healthcheck.py"]
CMD ["python", "-m", "deploy.backend.start"]
