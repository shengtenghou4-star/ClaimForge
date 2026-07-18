from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

REGIONS: Sequence[str] = ("northeast", "midwest", "south", "west")
CHANNELS: Sequence[str] = ("agent", "direct", "partner")
VEHICLES: Sequence[str] = ("sedan", "suv", "truck", "luxury", "ev")
COVERAGES: Sequence[str] = ("liability", "collision", "comprehensive")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_claims(
    n_rows: int = 10_000,
    *,
    seed: int = 42,
    fraud_base_rate: float = 0.055,
) -> pd.DataFrame:
    """Generate a reproducible, non-trivial synthetic motor claims portfolio.

    The fraud label is sampled from a hidden nonlinear mechanism. It is deliberately
    not a single-rule toy label: suspicious reporting, claim economics, prior history,
    channel, geography, and interactions all contribute with noise.
    """
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100")
    if not 0.001 <= fraud_base_rate <= 0.4:
        raise ValueError("fraud_base_rate must be between 0.001 and 0.4")

    rng = np.random.default_rng(seed)
    idx = np.arange(n_rows)
    claim_dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 1_096, n_rows), unit="D"
    )

    customer_age = np.clip(rng.normal(43, 14, n_rows).round(), 18, 88).astype(int)
    vehicle_age = np.clip(rng.gamma(2.1, 3.0, n_rows).round(), 0, 28).astype(int)
    tenure = np.clip(rng.gamma(2.4, 20, n_rows).round(), 0, 240).astype(int)
    prior_claims = np.clip(rng.poisson(0.55, n_rows), 0, 8).astype(int)
    region = rng.choice(REGIONS, n_rows, p=[0.22, 0.21, 0.36, 0.21])
    channel = rng.choice(CHANNELS, n_rows, p=[0.48, 0.39, 0.13])
    vehicle_type = rng.choice(VEHICLES, n_rows, p=[0.36, 0.31, 0.15, 0.08, 0.10])
    coverage_type = rng.choice(COVERAGES, n_rows, p=[0.20, 0.49, 0.31])

    vehicle_factor = (
        pd.Series(vehicle_type)
        .map({"sedan": 1.0, "suv": 1.14, "truck": 1.2, "luxury": 1.85, "ev": 1.5})
        .to_numpy()
    )
    region_factor = (
        pd.Series(region)
        .map({"northeast": 1.18, "midwest": 0.90, "south": 1.03, "west": 1.24})
        .to_numpy()
    )
    coverage_factor = (
        pd.Series(coverage_type)
        .map({"liability": 0.75, "collision": 1.12, "comprehensive": 1.0})
        .to_numpy()
    )

    annual_premium = np.clip(
        560 * vehicle_factor * region_factor * coverage_factor
        + 12 * vehicle_age
        + 52 * prior_claims
        + rng.normal(0, 110, n_rows),
        240,
        6_500,
    ).round(2)
    coverage_limit = rng.choice(
        [25_000, 50_000, 100_000, 250_000, 500_000],
        n_rows,
        p=[0.12, 0.29, 0.36, 0.18, 0.05],
    ).astype(float)
    deductible = rng.choice([0, 250, 500, 1_000, 2_000], n_rows, p=[0.06, 0.12, 0.50, 0.27, 0.05])
    weather = np.clip(rng.poisson(0.7, n_rows), 0, 5).astype(int)
    weekend = rng.random(n_rows) < 0.29
    police_report = rng.random(n_rows) < (0.58 + 0.05 * (weather >= 2))
    days_to_report = np.clip(
        rng.negative_binomial(2, 0.55, n_rows)
        + rng.binomial(1, 0.08, n_rows) * rng.integers(7, 35, n_rows),
        0,
        90,
    ).astype(int)
    injury_count = np.clip(rng.poisson(0.16 + 0.10 * (coverage_type == "liability"), n_rows), 0, 6)
    witness_count = np.clip(rng.poisson(0.65, n_rows), 0, 5)

    severity = (
        rng.lognormal(mean=8.25, sigma=0.76, size=n_rows)
        * vehicle_factor
        * (1 + 0.16 * weather)
        * (1 + 0.38 * injury_count)
    )
    repair_estimate = np.clip(severity, 350, coverage_limit * 1.15).round(2)
    ordinary_gap = rng.normal(1.02, 0.12, n_rows)
    claim_amount = np.clip(repair_estimate * ordinary_gap - deductible, 100, coverage_limit).round(
        2
    )
    body_shop_distance = np.clip(rng.gamma(2.0, 7.5, n_rows), 0.2, 180).round(2)

    suspicious = rng.random(n_rows) < (fraud_base_rate * 1.35)
    claim_amount[suspicious] = np.minimum(
        coverage_limit[suspicious],
        claim_amount[suspicious] * rng.uniform(1.18, 1.75, suspicious.sum()),
    ).round(2)
    days_to_report[suspicious] += rng.integers(3, 23, suspicious.sum())
    body_shop_distance[suspicious] *= rng.uniform(1.4, 3.6, suspicious.sum())
    police_report[suspicious & (rng.random(n_rows) < 0.42)] = False

    claim_to_limit = claim_amount / coverage_limit
    estimate_gap = np.maximum(claim_amount - repair_estimate, 0) / np.maximum(repair_estimate, 1)
    linear = (
        -4.4
        + 1.35 * (days_to_report >= 10)
        + 1.0 * (body_shop_distance >= 35)
        + 1.25 * (estimate_gap >= 0.22)
        + 0.72 * (prior_claims >= 2)
        + 0.68 * (tenure <= 5)
        + 0.55 * (~police_report)
        + 0.42 * weekend
        + 0.82 * (claim_to_limit >= 0.72)
        + 0.36 * (channel == "partner")
        + 0.30 * (vehicle_type == "luxury")
        + 0.38 * ((days_to_report >= 10) & (~police_report))
        + 0.47 * ((body_shop_distance >= 35) & (estimate_gap >= 0.22))
        + rng.normal(0, 0.48, n_rows)
    )
    raw_prob = _sigmoid(linear)
    target_mean = fraud_base_rate
    scale = target_mean / max(raw_prob.mean(), 1e-6)
    fraud_probability = np.clip(raw_prob * scale, 0.001, 0.92)
    fraud_label = (rng.random(n_rows) < fraud_probability).astype(int)

    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{seed:03d}-{i:07d}" for i in idx],
            "policy_id": [f"POL-{(i * 2654435761 + seed) % 2_000_003:07d}" for i in idx],
            "claim_date": claim_dates.strftime("%Y-%m-%d"),
            "policy_tenure_months": tenure,
            "customer_age": customer_age,
            "vehicle_age": vehicle_age,
            "annual_premium": annual_premium,
            "coverage_limit": coverage_limit,
            "deductible": deductible.astype(float),
            "prior_claims": prior_claims,
            "days_to_report": days_to_report,
            "repair_estimate": repair_estimate,
            "claim_amount": claim_amount,
            "body_shop_distance_km": body_shop_distance.round(2),
            "police_report": police_report.astype(bool),
            "weekend_claim": weekend.astype(bool),
            "region": region,
            "channel": channel,
            "vehicle_type": vehicle_type,
            "coverage_type": coverage_type,
            "weather_severity": weather,
            "injury_count": injury_count.astype(int),
            "witness_count": witness_count.astype(int),
            "fraud_label": fraud_label,
        }
    )
