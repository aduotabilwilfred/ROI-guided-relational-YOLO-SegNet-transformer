"""Acquire approved inference checkpoints and verify their frozen hashes."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "checkpoints.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ensure_models(model_dir: Path) -> dict[str, Path]:
    model_dir.mkdir(parents=True, exist_ok=True)
    repository = os.getenv("MODEL_REPOSITORY", "").strip()
    revision = os.getenv("MODEL_REVISION", "").strip()
    if repository and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise RuntimeError("MODEL_REVISION must be an immutable 40-character commit SHA")
    missing = [name for name in MANIFEST if not (model_dir / name).is_file()]
    if missing and repository:
        if not os.getenv("HF_TOKEN"):
            raise RuntimeError("HF_TOKEN is required for the approved private model repository")
        from huggingface_hub import HfApi, snapshot_download

        info = HfApi(token=os.environ["HF_TOKEN"]).model_info(repository, revision=revision)
        if not info.private or info.sha.lower() != revision.lower():
            raise RuntimeError("Model source must be a private repository at the pinned commit")

        snapshot_download(
            repo_id=repository,
            repo_type="model",
            revision=revision,
            token=os.getenv("HF_TOKEN") or None,
            local_dir=model_dir,
            allow_patterns=list(MANIFEST),
        )

    verified: dict[str, Path] = {}
    for name, expected_hash in MANIFEST.items():
        path = model_dir / name
        if not path.is_file():
            raise RuntimeError(
                f"Missing {name}. Mount it in {model_dir} or configure a private MODEL_REPOSITORY."
            )
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"Hash mismatch for {name}: expected {expected_hash}, got {actual_hash}")
        verified[name] = path
    return verified


if __name__ == "__main__":
    resolved = ensure_models(Path(os.getenv("MODEL_DIR", "/models")))
    print("Verified approved checkpoints: " + ", ".join(sorted(resolved)))
