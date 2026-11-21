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


def label_coverage_by_period(
    periods: pd.Series,
    y_true: np.ndarray,
    quiet_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Count rows and positive labels per period and flag periods with almost no labels.

    A period is ``label_quiet`` when its positive rate is below ``quiet_ratio`` times the
    overall rate of the rows passed in. Long quiet runs suggest labels were recorded in
    batches, which makes calendar position a proxy for label recording rather than risk.
    Periods are returned in order of first appearance.
    """
    y = np.asarray(y_true, dtype=int)
    if len(periods) != len(y):
        raise ValueError("periods and labels must describe the same rows")
    if len(y) == 0:
        raise ValueError("label_coverage_by_period requires at least one row")
    if not 0 < quiet_ratio < 1:
        raise ValueError("quiet_ratio must be between zero and one")
    overall_rate = float(y.mean())
    labels = periods.astype("string").fillna("<missing>").to_numpy()
    rows: list[dict[str, Any]] = []
    for value in pd.unique(labels):
        mask = labels == value
        count = int(mask.sum())
        positives = int(y[mask].sum())
        rate = float(positives / count)
        rows.append(
            {
                "period": str(value),
                "rows": count,
                "positives": positives,
                "positive_rate": rate,
                "label_quiet": bool(rate < quiet_ratio * overall_rate),
            }
        )
    return rows


def paired_bootstrap_difference(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    fraction: float = 0.10,
    repetitions: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap the A-minus-B difference in ROC-AUC and positives found at one capacity.

    Both score vectors are resampled with the same row indices, so the interval describes
    the difference on this test set rather than two independent experiments.
    """
    y = np.asarray(y_true, dtype=int)
    first = np.asarray(scores_a, dtype=float)
    second = np.asarray(scores_b, dtype=float)
    if not (y.shape == first.shape == second.shape) or y.ndim != 1 or len(y) == 0:
        raise ValueError("labels and both score vectors must be identical non-empty 1-D arrays")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    random = np.random.default_rng(seed)
    auc_differences: list[float] = []
    found_differences: list[float] = []
    for _ in range(repetitions):
        indices = random.integers(0, len(y), len(y))
        sampled_y = y[indices]
        if np.unique(sampled_y).size < 2:
            continue
        sampled_first = first[indices]
        sampled_second = second[indices]
        auc_differences.append(
            float(roc_auc_score(sampled_y, sampled_first) - roc_auc_score(sampled_y, sampled_second))
        )
        found_first = capacity_curve(sampled_y, sampled_first, [fraction])[0]["positives_found"]
        found_second = capacity_curve(sampled_y, sampled_second, [fraction])[0]["positives_found"]
        found_differences.append(float(found_first - found_second))
    if not auc_differences:
        raise ValueError("every bootstrap sample contained a single class")
    auc_array = np.asarray(auc_differences)
    found_array = np.asarray(found_differences)
    return {
        "fraction": float(fraction),
        "repetitions": int(len(auc_array)),
        "roc_auc_difference_mean": float(auc_array.mean()),
        "roc_auc_difference_95_ci": [float(v) for v in np.percentile(auc_array, [2.5, 97.5])],
        "roc_auc_share_not_better": float((auc_array <= 0).mean()),
        "positives_found_difference_mean": float(found_array.mean()),
        "positives_found_difference_95_ci": [
            float(v) for v in np.percentile(found_array, [2.5, 97.5])
        ],
        "positives_found_share_not_better": float((found_array <= 0).mean()),
    }
