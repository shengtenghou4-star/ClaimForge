from __future__ import annotations

import hmac
import os
import sqlite3
import time
import uuid
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.security import APIKeyHeader

from .case_evidence import (
    EvidenceConflict,
    EvidenceIntegrityError,
    EvidenceStore,
)
from .casework import CaseNotFound, CaseStore, InvalidTransition, VersionConflict
from .explainability import explain_claim
from .investigation import InvestigationPolicy, build_investigation_queue, queue_summary
from .modeling import ModelBundle, load_bundle
from .risk import risk_band, segment_performance, stress_test_portfolio
from .schemas import (
    CaseFromScoreRequest,
    CaseImportRequest,
    CaseNoteRequest,
    CaseResponse,
    CaseStatus,
    CaseTransitionRequest,
    ClaimInput,
    PortfolioAnalysisRequest,
    PortfolioAnalysisResponse,
    ScoreResponse,
)

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def _database_path() -> str:
    return os.getenv("CLAIMFORGE_DB_PATH", "artifacts/claimforge.db")


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def authentication_ready() -> bool:
    return bool(os.getenv("CLAIMFORGE_API_KEY", "").strip()) or _truthy_env(
        "CLAIMFORGE_ALLOW_UNAUTHENTICATED"
    )


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    path = Path(os.getenv("CLAIMFORGE_MODEL_PATH", "artifacts/model.joblib"))
    if not path.exists():
        raise FileNotFoundError(path)
    return load_bundle(path)


@lru_cache(maxsize=1)
def get_case_store() -> CaseStore:
    return CaseStore(_database_path())


@lru_cache(maxsize=1)
def get_evidence_store() -> EvidenceStore:
    get_case_store()
    return EvidenceStore(_database_path())


def require_api_key(provided: str | None = Depends(_API_KEY_HEADER)) -> None:
    expected = os.getenv("CLAIMFORGE_API_KEY", "").strip()
    if not expected:
        if _truthy_env("CLAIMFORGE_ALLOW_UNAUTHENTICATED"):
            return
        raise HTTPException(
            status_code=503,
            detail=(
                "API authentication is not configured. Set CLAIMFORGE_API_KEY or explicitly "
                "enable CLAIMFORGE_ALLOW_UNAUTHENTICATED for an isolated demo."
            ),
        )
    if provided is None or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


def require_actor(
    actor: str | None = Header(default=None, alias="X-Actor-ID"),
) -> str:
    if actor is None or not actor.strip():
        raise HTTPException(status_code=400, detail="X-Actor-ID header is required")
    normalised = actor.strip()
    if len(normalised) > 120:
        raise HTTPException(status_code=400, detail="X-Actor-ID exceeds 120 characters")
    return normalised


def _ready_bundle() -> ModelBundle:
    try:
        return get_bundle()
    except (FileNotFoundError, OSError, TypeError) as exc:
        raise HTTPException(status_code=503, detail="Model artifact is unavailable") from exc


def _raise_case_error(exc: Exception) -> None:
    if isinstance(exc, (CaseNotFound, KeyError)):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(
        exc,
        (
            EvidenceConflict,
            EvidenceIntegrityError,
            InvalidTransition,
            VersionConflict,
            sqlite3.IntegrityError,
        ),
    ):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    raise exc


def _score_claim(claim: ClaimInput) -> dict[str, object]:
    bundle = _ready_bundle()
    frame = pd.DataFrame([claim.model_dump()])
    probability = float(bundle.predict_proba(frame)[0])
    expected_recovery = claim.claim_amount * probability * 0.55
    return {
        "fraud_probability": probability,
        "decision": "review" if probability >= bundle.threshold else "clear",
        "threshold": bundle.threshold,
        "risk_band": risk_band(probability),
        "model_version": bundle.model_version,
        "expected_recovery": expected_recovery,
        "expected_net_value": expected_recovery - 85.0,
        "reason_codes": explain_claim(frame.iloc[0]),
    }


def create_app() -> FastAPI:
    api = FastAPI(
        title="ClaimForge API",
        description=(
            "Fraud scoring, explainability, investigation economics, persistent case "
            "operations, append-only evidence, adjudication feedback, and portfolio risk."
        ),
        version="0.5.0",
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
            model_ready = True
            model_version = bundle.model_version
        except (FileNotFoundError, OSError, TypeError):
            model_ready = False
            model_version = "unavailable"
        try:
            get_case_store().metrics()
            integrity = get_evidence_store().integrity_report()
            operations_ready = integrity["status"] == "passed"
        except (OSError, sqlite3.Error, EvidenceIntegrityError):
            operations_ready = False
        auth_ready = authentication_ready()
        return {
            "status": "ok" if model_ready and operations_ready and auth_ready else "degraded",
            "model_ready": model_ready,
            "case_store_ready": operations_ready,
            "evidence_store_ready": operations_ready,
            "authentication_ready": auth_ready,
            "model_version": model_version,
        }

    @api.get("/version")
    def version() -> dict[str, str]:
        return {"service": "claimforge", "api_version": "0.5.0"}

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
        result = _score_claim(claim)
        return ScoreResponse.model_validate(
            {
                **result,
                "fraud_probability": round(float(result["fraud_probability"]), 6),
                "threshold": round(float(result["threshold"]), 6),
                "expected_recovery": round(float(result["expected_recovery"]), 2),
                "expected_net_value": round(float(result["expected_net_value"]), 2),
            }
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

    @api.post(
        "/cases/from-score",
        response_model=CaseResponse,
        status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def create_case_from_score(
        request: CaseFromScoreRequest,
        actor: str = Depends(require_actor),
    ) -> CaseResponse:
        result = _score_claim(request.claim)
        seed = {
            "claim_id": request.claim_id,
            "fraud_probability": result["fraud_probability"],
            "claim_amount": request.claim.claim_amount,
            "expected_net_value": result["expected_net_value"],
            "risk_band": result["risk_band"],
            "reason_codes": result["reason_codes"],
            "assignee": request.assignee,
            "priority": request.priority,
            "due_at": request.due_at,
        }
        try:
            case = get_case_store().create_case(seed, actor=actor)
            get_evidence_store().put(
                case_id=str(case["id"]),
                claim_id=request.claim_id,
                payload=request.claim.model_dump(),
                model_version=str(result["model_version"]),
                source="score-api",
            )
            return CaseResponse.model_validate(case)
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.post("/cases/import", status_code=201, dependencies=[Depends(require_api_key)])
    def import_cases(
        request: CaseImportRequest,
        actor: str = Depends(require_actor),
    ) -> dict[str, object]:
        try:
            result = get_case_store().bulk_create(
                [item.model_dump(exclude={"claim_payload", "model_version", "source"}) for item in request.cases],
                actor=actor,
                skip_duplicates=request.skip_duplicates,
            )
            by_claim = {item.claim_id: item for item in request.cases}
            evidence_created = 0
            for case in result["created"]:
                item = by_claim[str(case["claim_id"])]
                if item.claim_payload is not None:
                    get_evidence_store().put(
                        case_id=str(case["id"]),
                        claim_id=item.claim_id,
                        payload=item.claim_payload,
                        model_version=item.model_version,
                        source=item.source,
                    )
                    evidence_created += 1
            return {
                "created_count": len(result["created"]),
                "duplicate_count": len(result["duplicates"]),
                "evidence_created_count": evidence_created,
                "created": result["created"],
                "duplicates": result["duplicates"],
            }
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.get("/cases/metrics", dependencies=[Depends(require_api_key)])
    def case_metrics() -> dict[str, object]:
        return get_case_store().metrics()

    @api.get("/cases/feedback/summary", dependencies=[Depends(require_api_key)])
    def feedback_summary() -> dict[str, object]:
        return get_evidence_store().feedback_summary()

    @api.get("/cases/feedback/export", dependencies=[Depends(require_api_key)])
    def feedback_export() -> Response:
        records = get_evidence_store().feedback_records()
        if not records:
            raise HTTPException(status_code=404, detail="No strongly adjudicated evidence is available")
        csv = pd.DataFrame(records).to_csv(index=False)
        return Response(
            content=csv,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=claimforge_feedback.csv"},
        )

    @api.get("/cases", response_model=list[CaseResponse], dependencies=[Depends(require_api_key)])
    def list_cases(
        status: CaseStatus | None = None,
        assignee: str | None = None,
        risk_band_filter: str | None = Query(default=None, alias="risk_band"),
        limit: int = Query(default=100, ge=1, le=1_000),
        offset: int = Query(default=0, ge=0),
    ) -> list[CaseResponse]:
        try:
            cases = get_case_store().list_cases(
                status=status,
                assignee=assignee,
                risk_band=risk_band_filter,
                limit=limit,
                offset=offset,
            )
            return [CaseResponse.model_validate(case) for case in cases]
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.get("/cases/{case_id}/evidence", dependencies=[Depends(require_api_key)])
    def case_evidence(case_id: str) -> dict[str, object]:
        try:
            return get_evidence_store().get(case_id)
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.get(
        "/cases/{case_id}",
        response_model=CaseResponse,
        dependencies=[Depends(require_api_key)],
    )
    def get_case(case_id: str) -> CaseResponse:
        try:
            return CaseResponse.model_validate(get_case_store().get_case(case_id))
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.patch(
        "/cases/{case_id}",
        response_model=CaseResponse,
        dependencies=[Depends(require_api_key)],
    )
    def transition_case(
        case_id: str,
        request: CaseTransitionRequest,
        actor: str = Depends(require_actor),
    ) -> CaseResponse:
        try:
            case = get_case_store().transition_case(
                case_id,
                status=request.status,
                actor=actor,
                assignee=request.assignee,
                disposition=request.disposition,
                priority=request.priority,
                due_at=request.due_at,
                note=request.note,
                expected_version=request.expected_version,
            )
            return CaseResponse.model_validate(case)
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.post("/cases/{case_id}/notes", status_code=201, dependencies=[Depends(require_api_key)])
    def add_case_note(
        case_id: str,
        request: CaseNoteRequest,
        actor: str = Depends(require_actor),
    ) -> dict[str, object]:
        try:
            return get_case_store().add_note(case_id, author=actor, body=request.body)
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    @api.get("/cases/{case_id}/audit", dependencies=[Depends(require_api_key)])
    def case_audit(
        case_id: str,
        limit: int = Query(default=200, ge=1, le=1_000),
    ) -> dict[str, object]:
        try:
            events = get_case_store().audit_log(case_id, limit=limit)
            return {"case_id": case_id, "events": events}
        except Exception as exc:
            _raise_case_error(exc)
            raise AssertionError("unreachable")

    return api


app = create_app()
