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


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: Literal["review", "clear"]
    threshold: float
    risk_band: Literal["low", "medium", "high", "critical"]
    model_version: str
