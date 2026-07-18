from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Region = Literal["northeast", "midwest", "south", "west"]
Channel = Literal["agent", "direct", "partner"]
VehicleType = Literal["sedan", "suv", "truck", "luxury", "ev"]
CoverageType = Literal["liability", "collision", "comprehensive"]


class ClaimInput(BaseModel):
    policy_tenure_months: int = Field(ge=0, le=600)
    customer_age: int = Field(ge=16, le=100)
    vehicle_age: int = Field(ge=0, le=50)
    annual_premium: float = Field(gt=0, le=100_000)
    coverage_limit: float = Field(gt=0, le=5_000_000)
    deductible: float = Field(ge=0, le=50_000)
    prior_claims: int = Field(ge=0, le=50)
    days_to_report: int = Field(ge=0, le=365)
    repair_estimate: float = Field(ge=0, le=5_000_000)
    claim_amount: float = Field(gt=0, le=5_000_000)
    body_shop_distance_km: float = Field(ge=0, le=5_000)
    police_report: bool
    weekend_claim: bool
    region: Region
    channel: Channel
    vehicle_type: VehicleType
    coverage_type: CoverageType
    weather_severity: int = Field(ge=0, le=5)
    injury_count: int = Field(ge=0, le=20)
    witness_count: int = Field(ge=0, le=20)

    @model_validator(mode="after")
    def validate_financial_relationships(self) -> ClaimInput:
        if self.deductible > self.coverage_limit:
            raise ValueError("deductible cannot exceed coverage_limit")
        return self


class ReasonCode(BaseModel):
    code: str
    description: str
    evidence: str
    severity: float = Field(ge=0, le=1)


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: Literal["review", "clear"]
    threshold: float
    risk_band: Literal["low", "medium", "high", "critical"]
    model_version: str
    expected_recovery: float = 0.0
    expected_net_value: float = 0.0
    reason_codes: list[ReasonCode] = Field(default_factory=list)


class PortfolioPolicyInput(BaseModel):
    capacity: int = Field(default=500, ge=1, le=5_000)
    review_cost: float = Field(default=85.0, ge=0, le=100_000)
    recovery_rate: float = Field(default=0.55, ge=0, le=1)
    minimum_probability: float = Field(default=0.05, ge=0, le=1)


class PortfolioAnalysisRequest(BaseModel):
    claims: list[ClaimInput] = Field(min_length=1, max_length=5_000)
    policy: PortfolioPolicyInput = Field(default_factory=PortfolioPolicyInput)


class PortfolioAnalysisResponse(BaseModel):
    model_version: str
    threshold: float
    claims_scored: int
    review_count: int
    expected_recovery: float
    review_cost: float
    expected_net_value: float
    expected_recovery_capture: float
    top_claims: list[dict[str, object]]
    segment_summary: list[dict[str, object]]
    stress_summary: list[dict[str, object]]
