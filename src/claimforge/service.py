from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from .modeling import ModelBundle, load_bundle
from .risk import risk_band
from .schemas import ClaimInput, ScoreResponse


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    path = Path(os.getenv("CLAIMFORGE_MODEL_PATH", "artifacts/model.joblib"))
    if not path.exists():
        raise FileNotFoundError(path)
    return load_bundle(path)


def create_app() -> FastAPI:
    api = FastAPI(
        title="ClaimForge API",
        description="Fraud scoring and claims risk intelligence for motor insurance.",
        version="0.1.0",
    )

    @api.get("/health")
    def health() -> dict[str, str | bool]:
        try:
            bundle = get_bundle()
            return {"status": "ok", "model_ready": True, "model_version": bundle.model_version}
        except (FileNotFoundError, OSError, TypeError):
            return {"status": "degraded", "model_ready": False, "model_version": "unavailable"}

    @api.get("/model-card")
    def model_card() -> dict[str, object]:
        try:
            bundle = get_bundle()
        except (FileNotFoundError, OSError, TypeError) as exc:
            raise HTTPException(status_code=503, detail="Model artifact is unavailable") from exc
        return {
            "model_version": bundle.model_version,
            "created_at": bundle.created_at,
            "threshold": bundle.threshold,
            "metrics": bundle.metrics,
            "top_features": bundle.top_features,
        }

    @api.post("/score", response_model=ScoreResponse)
    def score(claim: ClaimInput) -> ScoreResponse:
        try:
            bundle = get_bundle()
        except (FileNotFoundError, OSError, TypeError) as exc:
            raise HTTPException(status_code=503, detail="Model artifact is unavailable") from exc
        frame = pd.DataFrame([claim.model_dump()])
        probability = float(bundle.predict_proba(frame)[0])
        return ScoreResponse(
            fraud_probability=round(probability, 6),
            decision="review" if probability >= bundle.threshold else "clear",
            threshold=round(bundle.threshold, 6),
            risk_band=risk_band(probability),
            model_version=bundle.model_version,
        )

    @api.post("/score/batch")
    def score_batch(claims: list[ClaimInput]) -> dict[str, object]:
        if not claims or len(claims) > 5_000:
            raise HTTPException(status_code=422, detail="Batch size must be between 1 and 5000")
        try:
            bundle = get_bundle()
        except (FileNotFoundError, OSError, TypeError) as exc:
            raise HTTPException(status_code=503, detail="Model artifact is unavailable") from exc
        frame = pd.DataFrame([claim.model_dump() for claim in claims])
        probabilities = bundle.predict_proba(frame)
        results = [
            {
                "fraud_probability": round(float(probability), 6),
                "decision": "review" if probability >= bundle.threshold else "clear",
                "risk_band": risk_band(float(probability)),
            }
            for probability in probabilities
        ]
        return {
            "model_version": bundle.model_version,
            "threshold": bundle.threshold,
            "results": results,
        }

    return api


app = create_app()
