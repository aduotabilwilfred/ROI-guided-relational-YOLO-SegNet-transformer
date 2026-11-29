"""Verify model provenance, configure the API, and start one inference worker."""
from __future__ import annotations

import os
from pathlib import Path

from deploy.backend.fetch_models import ensure_models


def main() -> None:
    if not os.getenv("API_ACCESS_TOKEN", "").strip():
        raise RuntimeError("API_ACCESS_TOKEN is required by the hosted backend entry point")
    models = ensure_models(Path(os.getenv("MODEL_DIR", "/models")))
    os.environ["DETECTOR_CHECKPOINT"] = str(models["detector.pt"])
    os.environ["HEAD_CHECKPOINT"] = str(models["relational_head.pt"])
    os.environ["CLASSIFIER_CHECKPOINT"] = str(models["classifier.pt"])
    os.environ["MODEL_MODE"] = "btxrd_fold1"
    os.environ.setdefault("MODEL_DEVICE", "cpu")
    os.environ.setdefault("DETECTOR_CONF", "0.025")
    os.environ.setdefault("ENABLE_SEGMENTATION", "true")
    os.environ.setdefault("ENABLE_CLASSIFICATION", "true")
    os.environ.setdefault("ENABLE_API_DOCS", "false")

    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        workers=1,
        access_log=False,
        proxy_headers=True,
        forwarded_allow_ips=os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1"),
    )


if __name__ == "__main__":
    main()
