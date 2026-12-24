"""Shared offline FastAPI TestClient parity verification helpers (FEAT-003 / FEAT-005)."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.splits import compute_parity_report


def score_via_testclient(
    checkpoint: Path | str,
    tokenizer_dir: Path | str,
    target: str,
    threshold: float,
    batch_size: int,
    threads: int,
    texts: Sequence[str],
) -> tuple[dict, list[int], list[float], str | None]:
    """Score texts against a slim checkpoint using offline FastAPI TestClient."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from fastapi.testclient import TestClient

    from src.serving.app import create_app
    from src.serving.settings import Settings

    ckpt_path = Path(checkpoint)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    source_sha256 = payload.get("sha256_of_source") if isinstance(payload, dict) else None

    settings = Settings(
        checkpoint_path=ckpt_path,
        tokenizer_dir=Path(tokenizer_dir),
        target=target,
        decision_threshold=threshold,
        max_batch=batch_size,
        torch_num_threads=threads,
    )

    preds: list[int] = []
    scores: list[float] = []
    with TestClient(create_app(settings=settings)) as client:
        ready = client.get("/readyz")
        if ready.status_code != 200:
            raise RuntimeError(f"GET /readyz returned {ready.status_code}: {ready.text}")

        info_resp = client.get("/v1/model")
        if info_resp.status_code != 200:
            raise RuntimeError(f"GET /v1/model returned {info_resp.status_code}: {info_resp.text}")
        model_info = info_resp.json()

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            resp = client.post("/v1/predict/batch", json={"texts": batch})
            if resp.status_code != 200:
                raise RuntimeError(
                    f"POST /v1/predict/batch returned {resp.status_code}: {resp.text}"
                )
            for item in resp.json()["predictions"]:
                preds.append(int(item["label"]))
                scores.append(float(item["score_positive"]))

    return model_info, preds, scores, source_sha256


def verify_slim_serving_parity(
    slim_checkpoint_path: Path | str,
    tokenizer_dir: Path | str,
    val_texts: Sequence[str],
    val_labels: np.ndarray,
    reference_scores: np.ndarray,
    target: str = "teve_veto",
    threshold: float = 0.5,
    batch_size: int = 16,
    threads: int = 4,
) -> tuple[dict[str, float], str]:
    """Run offline TestClient parity check against an exported slim checkpoint."""
    slim_path = Path(slim_checkpoint_path)
    slim_sha256 = hashlib.sha256(slim_path.read_bytes()).hexdigest()
    _, _, scores, _ = score_via_testclient(
        checkpoint=slim_path,
        tokenizer_dir=tokenizer_dir,
        target=target,
        threshold=threshold,
        batch_size=batch_size,
        threads=threads,
        texts=val_texts,
    )
    parity = compute_parity_report(
        y_true=val_labels,
        scores_ref=reference_scores,
        scores_srv=np.asarray(scores, dtype=np.float64),
        threshold=threshold,
    )
    return parity, slim_sha256
