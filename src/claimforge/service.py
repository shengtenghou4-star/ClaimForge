from __future__ import annotations

import hmac
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import APIKeyHeader

from .explainability import explain_claim
from .investigation import InvestigationPolicy, build_investigation_queue, queue_summary
from .modeling import ModelBundle, load_bundle
from .risk import risk_band, segment_performance, stress_test_portfolio
from .schemas import ClaimInput, PortfolioAnalysisRequest, PortfolioAnalysisResponse, ScoreResponse

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    path = Path(os.getenv("CLAIMFORGE_MODEL_PATH", "artifacts/model.joblib"))
    if not path.exists():
        raise FileNotFoundError(path)
    return load_bundle(path)


def require_api_key(provided: str | None = Depends(_API_KEY_HEADER)) -> None:
    expected = os.getenv("CLAIMFORGE_API_KEY")
    if expected and (provided is None or not hmac.compare_digest(provided, expected)):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


def _ready_bundle() -> ModelBundle:
    try:
        return get_bundle()
    except (FileNotFoundError, OSError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Model artifact is unavailable") from exc


def create_app() -> FastAPI:
    api = FastAPI(
        title="ClaimForge API",
        description=(
            "Fraud scoring, explainability, portfolio investigation economics, "
            "and claims stress intelligence for motor insurance."
        ),
        version="0.2.0",
    )

    @api.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.2f}"
        return response

    @api.get("/health")
    def health() -> dict[str, str | bool]:
        try:
            bundle = get_bundle()
            return {"status": "ok", "model_ready": True, "model_version": bundle.model_version}
        except (FileNotFoundError, OSError, TypeError):
            return {"status": "degraded", "model_ready": False, "model_version": "unavailable"}

    @api.get("/version")
    def version() -> dict[str, str]:
        return {"service": "claimforge", "api_version": "0.2.0"}

    @api.get("/model-card", dependencies=[Depends(require_api_key)])
    def model_card() -> dict[str, object]:
        bundle = _ready_bundle()
        return {
            "model_version": bundle.model_version,
            "created_at": bundle.created_at,
            "threshold": bundle.threshold,
            "metrics": bundle.metrics,
            "top_features": bundle.top_features,
            "intended_use": "Prioritize claims for qualified human investigation.",
            "prohibited_use": "Automatic claim denial without human review.",
        }

    @api.post("/score", response_model=ScoreResponse, dependencies=[Depends(require_api_key)])
    def score(claim: ClaimInput) -> ScoreResponse:
        bundle = _ready_bundle()
        frame = pd.DataFrame([claim.model_dump()])
        probability = float(bundle.predict_proba(frame)[0])
        expected_recovery = claim.claim_amount * probability * 0.55
        return ScoreResponse(
            fraud_probability=round(probability, 6),
            decision="review" if probability >= bundle.threshold else "clear",
            threshold=round(bundle.threshold, 6),
            risk_band=risk_band(probability),
            model_version=bundle.model_version,
            expected_recovery=round(expected_recovery, 2),
            expected_net_value=round(expected_recovery - 85.0, 2),
            reason_codes=explain_claim(frame.iloc[0]),
        )

    @api.post("/score/batch", dependencies=[Depends(require_api_key)])
    def score_batch(claims: list[ClaimInput]) -> dict[str, object]:
        if not claims or len(claims) > 5_000:
            raise HTTPException(status_code=422, detail="Batch size must be between 1 and 5000")
        bundle = _ready_bundle()
        frame = pd.DataFrame([claim.model_dump() for claim in claims])
        probabilities = bundle.predict_proba(frame)
        results = [
            {
                "fraud_probability": round(float(probability), 6),
                "decision": "review" if probability >= bundle.threshold else "clear",
                "risk_band": risk_band(float(probability)),
                "reason_codes": explain_claim(frame.iloc[index]),
            }
            for index, probability in enumerate(probabilities)
        ]
        return {"model_version": bundle.model_version, "threshold": bundle.threshold, "results": results}

    @api.post(
        "/portfolio/analyze",
        response_model=PortfolioAnalysisResponse,
        dependencies=[Depends(require_api_key)],
    )
    def analyze_portfolio(request: PortfolioAnalysisRequest) -> PortfolioAnalysisResponse:
        bundle = _ready_bundle()
        frame = pd.DataFrame([claim.model_dump() for claim in request.claims])
        probabilities = bundle.predict_proba(frame)
        policy = InvestigationPolicy(
            capacity=request.policy.capacity,
            review_cost=request.policy.review_cost,
            recovery_rate=request.policy.recovery_rate,
            minimum_probability=request.policy.minimum_probability,
        )
        queue = build_investigation_queue(frame, probabilities, policy=policy)
        summary = queue_summary(frame, probabilities, queue, recovery_rate=request.policy.recovery_rate)
        segment = segment_performance(frame, probabilities, segment="region")
        stress = stress_test_portfolio(frame, probabilities)
        top_columns = [
            "priority_rank",
            "claim_id",
            "fraud_probability",
            "claim_amount",
            "expected_recovery",
            "expected_net_value",
            "region",
            "channel",
            "reason_codes",
        ]
        top_claims = queue[top_columns].head(100).round(6).to_dict(orient="records")
        return PortfolioAnalysisResponse(
            model_version=bundle.model_version,
            threshold=round(bundle.threshold, 6),
            claims_scored=len(frame),
            review_count=int(summary["selected_claims"]),
            expected_recovery=float(summary["expected_recovery"]),
            review_cost=float(summary["review_cost"]),
            expected_net_value=float(summary["expected_net_value"]),
            expected_recovery_capture=float(summary["expected_recovery_capture"]),
            top_claims=top_claims,
            segment_summary=segment.round(6).to_dict(orient="records"),
            stress_summary=stress.round(6).to_dict(orient="records"),
        )

    return api


app = create_app()
