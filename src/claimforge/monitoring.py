from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
) -> float:
    """Compute PSI using reference quantile bins with robust duplicate handling."""
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()
    if reference.empty or current.empty:
        raise ValueError("reference and current must contain numeric observations")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    rows = []
    for column in columns:
        if column not in reference or column not in current:
            continue
        psi = population_stability_index(reference[column], current[column])
        status = "stable" if psi < 0.10 else "watch" if psi < 0.25 else "action"
        rows.append({"feature": column, "psi": round(psi, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def score_drift(reference_scores: np.ndarray, current_scores: np.ndarray) -> dict[str, float | str]:
    reference = pd.Series(np.asarray(reference_scores, dtype=float))
    current = pd.Series(np.asarray(current_scores, dtype=float))
    psi = population_stability_index(reference, current)
    return {
        "score_psi": round(psi, 4),
        "reference_mean": round(float(reference.mean()), 4),
        "current_mean": round(float(current.mean()), 4),
        "status": "stable" if psi < 0.10 else "watch" if psi < 0.25 else "action",
    }
