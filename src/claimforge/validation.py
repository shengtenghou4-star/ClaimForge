from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def capacity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    fractions: Iterable[float],
) -> list[dict[str, float | int]]:
    """Measure review-queue precision, capture, and lift at fixed portfolio fractions."""
    y = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    if y.shape != probabilities.shape:
        raise ValueError("y_true and scores must have identical shapes")
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("capacity_curve expects non-empty one-dimensional arrays")
    positives = int(y.sum())
    if positives == 0:
        raise ValueError("capacity_curve requires at least one positive label")
    prevalence = float(y.mean())
    order = np.argsort(-probabilities, kind="stable")
    rows: list[dict[str, float | int]] = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError(f"capacity fraction must be in (0, 1], received {fraction}")
        capacity = max(1, int(round(len(y) * fraction)))
        selected = y[order[:capacity]]
        precision = float(selected.mean())
        rows.append(
            {
                "fraction": float(fraction),
                "capacity": capacity,
                "positives_found": int(selected.sum()),
                "precision": precision,
                "positive_capture": float(selected.sum() / positives),
                "lift_vs_random": float(precision / prevalence),
            }
        )
    return rows


def calibration_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Return equal-width calibration bins without hiding empty regions."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    y = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    if y.shape != probabilities.shape:
        raise ValueError("y_true and scores must have identical shapes")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("scores must be probabilities between zero and one")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(probabilities, edges[1:-1], right=True)
    rows: list[dict[str, float | int]] = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        rows.append(
            {
                "bin": bin_id + 1,
                "lower": float(edges[bin_id]),
                "upper": float(edges[bin_id + 1]),
                "count": count,
                "mean_score": float(probabilities[mask].mean()) if count else float("nan"),
                "observed_rate": float(y[mask].mean()) if count else float("nan"),
            }
        )
    return rows


def expected_calibration_error(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute weighted absolute calibration error over equal-width probability bins."""
    rows = calibration_table(y_true, scores, n_bins=n_bins)
    total = sum(int(row["count"]) for row in rows)
    if total == 0:
        raise ValueError("expected_calibration_error requires at least one row")
    error = 0.0
    for row in rows:
        count = int(row["count"])
        if not count:
            continue
        error += (count / total) * abs(float(row["mean_score"]) - float(row["observed_rate"]))
    return float(error)


def population_stability_index(
    reference_scores: np.ndarray,
    comparison_scores: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Measure score-distribution drift using reference quantile bins."""
    reference = np.asarray(reference_scores, dtype=float)
    comparison = np.asarray(comparison_scores, dtype=float)
    if reference.ndim != 1 or comparison.ndim != 1 or not len(reference) or not len(comparison):
        raise ValueError("PSI expects non-empty one-dimensional arrays")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        edges = np.linspace(float(reference.min()), float(reference.max()) + epsilon, n_bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cmp_counts, _ = np.histogram(comparison, bins=edges)
    ref_share = np.maximum(ref_counts / len(reference), epsilon)
    cmp_share = np.maximum(cmp_counts / len(comparison), epsilon)
    contributions = (cmp_share - ref_share) * np.log(cmp_share / ref_share)
    return {
        "psi": float(contributions.sum()),
        "bin_count": int(len(ref_counts)),
        "reference_share": ref_share.tolist(),
        "comparison_share": cmp_share.tolist(),
        "contributions": contributions.tolist(),
    }


def subgroup_diagnostics(
    groups: pd.Series,
    y_true: np.ndarray,
    scores: np.ndarray,
    selection_fraction: float = 0.10,
    min_rows: int = 50,
) -> list[dict[str, Any]]:
    """Report descriptive subgroup performance at one global fixed-capacity queue cut."""
    y = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    if len(groups) != len(y) or y.shape != probabilities.shape:
        raise ValueError("groups, labels, and scores must describe the same rows")
    if not 0 < selection_fraction <= 1:
        raise ValueError("selection_fraction must be in (0, 1]")
    capacity = max(1, int(round(len(y) * selection_fraction)))
    order = np.argsort(-probabilities, kind="stable")
    selected = np.zeros(len(y), dtype=bool)
    selected[order[:capacity]] = True
    normalized_groups = groups.astype("string").fillna("<missing>")
    rows: list[dict[str, Any]] = []
    for value in sorted(normalized_groups.unique().tolist()):
        mask = normalized_groups.eq(value).to_numpy()
        count = int(mask.sum())
        if count < min_rows:
            continue
        group_y = y[mask]
        group_scores = probabilities[mask]
        group_selected = selected[mask]
        positives = int(group_y.sum())
        negatives = int((group_y == 0).sum())
        true_positives = int(((group_y == 1) & group_selected).sum())
        false_positives = int(((group_y == 0) & group_selected).sum())
        selected_count = int(group_selected.sum())
        auc = (
            float(roc_auc_score(group_y, group_scores))
            if np.unique(group_y).size == 2
            else float("nan")
        )
        average_precision = (
            float(average_precision_score(group_y, group_scores))
            if positives
            else float("nan")
        )
        rows.append(
            {
                "group": str(value),
                "rows": count,
                "positive_rate": float(group_y.mean()),
                "mean_score": float(group_scores.mean()),
                "roc_auc": auc,
                "average_precision": average_precision,
                "selection_rate": float(selected_count / count),
                "selected_precision": float(true_positives / selected_count)
                if selected_count
                else float("nan"),
                "true_positive_rate": float(true_positives / positives) if positives else float("nan"),
                "false_positive_rate": float(false_positives / negatives)
                if negatives
                else float("nan"),
            }
        )
    return rows


def summarize_stability(values: Iterable[float]) -> dict[str, float | int]:
    """Summarize repeated fixed-design results across random seeds."""
    array = np.asarray(list(values), dtype=float)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("summarize_stability requires at least one value")
    return {
        "runs": int(len(array)),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
    }
