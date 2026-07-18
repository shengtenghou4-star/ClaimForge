from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ChainLadderResult:
    projected_triangle: pd.DataFrame
    development_factors: pd.Series
    origin_summary: pd.DataFrame
    total_latest: float
    total_ultimate: float
    total_reserve: float


def generate_paid_triangle(
    origin_periods: int = 10,
    *,
    seed: int = 42,
    start_year: int = 2017,
) -> pd.DataFrame:
    """Generate a cumulative paid-loss triangle for an offline actuarial demo."""
    if origin_periods < 4:
        raise ValueError("origin_periods must be at least 4")
    rng = np.random.default_rng(seed)
    development = np.arange(origin_periods)
    base_curve = 1 - np.exp(-0.62 * (development + 1))
    base_curve /= base_curve[-1]
    trend = 1.055 ** np.arange(origin_periods)
    ultimate = rng.lognormal(mean=14.25, sigma=0.22, size=origin_periods) * trend

    triangle = np.full((origin_periods, origin_periods), np.nan)
    for origin in range(origin_periods):
        observed_count = origin_periods - origin
        noise = np.cumprod(np.clip(rng.normal(1.0, 0.025, origin_periods), 0.94, 1.06))
        cumulative = ultimate[origin] * np.minimum.accumulate((base_curve * noise)[::-1])[::-1]
        cumulative = np.maximum.accumulate(cumulative)
        cumulative = np.minimum(cumulative, ultimate[origin])
        triangle[origin, :observed_count] = cumulative[:observed_count]

    return pd.DataFrame(
        triangle,
        index=pd.Index(range(start_year, start_year + origin_periods), name="origin_year"),
        columns=pd.Index(range(origin_periods), name="development_period"),
    )


def chain_ladder(cumulative_triangle: pd.DataFrame) -> ChainLadderResult:
    """Project a cumulative paid triangle with volume-weighted age-to-age factors."""
    if cumulative_triangle.shape[0] < 2 or cumulative_triangle.shape[1] < 2:
        raise ValueError("triangle must be at least 2x2")
    triangle = cumulative_triangle.astype(float).copy()
    if (triangle.stack() < 0).any():
        raise ValueError("triangle cannot contain negative cumulative losses")

    factors: list[float] = []
    for development in range(triangle.shape[1] - 1):
        current = triangle.iloc[:, development]
        following = triangle.iloc[:, development + 1]
        mask = current.notna() & following.notna() & current.gt(0)
        denominator = float(current[mask].sum())
        numerator = float(following[mask].sum())
        factor = numerator / denominator if denominator > 0 else 1.0
        factors.append(max(factor, 1.0))

    projected = triangle.copy()
    for row in range(projected.shape[0]):
        observed = projected.iloc[row].notna().to_numpy()
        if not observed.any():
            raise ValueError("every origin period must contain at least one observation")
        latest_position = int(np.where(observed)[0][-1])
        for development in range(latest_position, projected.shape[1] - 1):
            current = float(projected.iat[row, development])
            projected.iat[row, development + 1] = current * factors[development]

    latest_values = triangle.apply(lambda row: row.dropna().iloc[-1], axis=1).astype(float)
    ultimate_values = projected.iloc[:, -1].astype(float)
    reserve = ultimate_values - latest_values
    summary = pd.DataFrame(
        {
            "latest_paid": latest_values,
            "projected_ultimate": ultimate_values,
            "indicated_reserve": reserve,
            "percent_unpaid": reserve / ultimate_values.clip(lower=1.0),
        },
        index=triangle.index,
    )
    factor_series = pd.Series(
        factors,
        index=pd.Index(range(len(factors)), name="development_period"),
        name="age_to_age_factor",
    )
    return ChainLadderResult(
        projected_triangle=projected,
        development_factors=factor_series,
        origin_summary=summary,
        total_latest=float(latest_values.sum()),
        total_ultimate=float(ultimate_values.sum()),
        total_reserve=float(reserve.sum()),
    )
