from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import run_paper_experiments as core

MONTH_NUMBER = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
SUSPECT_FIELDS = ("fault", "repnumber", "numberofsuppliments")


def logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def top_fraction_metric(
    y_true: np.ndarray,
    scores: np.ndarray,
    fraction: float,
    field: str,
) -> float:
    row = core.capacity_curve(y_true, scores, [fraction])[0]
    return float(row[field])


def paired_bootstrap_difference(
    y_true: np.ndarray,
    first_scores: np.ndarray,
    second_scores: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    repetitions: int,
    seed: int,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    first = np.asarray(first_scores, dtype=float)
    second = np.asarray(second_scores, dtype=float)
    observed = float(metric(y, first) - metric(y, second))
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(repetitions):
        indices = core.stratified_bootstrap_indices(y, rng)
        differences.append(float(metric(y[indices], first[indices]) - metric(y[indices], second[indices])))
    lower, upper = np.quantile(differences, [0.025, 0.975])
    probability_first_better = float(np.mean(np.asarray(differences) > 0))
    return {
        "difference": observed,
        "ci_low": float(lower),
        "ci_high": float(upper),
        "bootstrap_probability_first_better": probability_first_better,
    }


def add_half_year_period(frame: pd.DataFrame, year_column: str) -> tuple[pd.DataFrame, int]:
    if "MonthClaimed" not in frame.columns:
        raise ValueError("FraudOracle follow-up requires MonthClaimed")
    month_number = frame["MonthClaimed"].map(MONTH_NUMBER)
    invalid = int(month_number.isna().sum())
    dated = frame.loc[month_number.notna()].copy()
    dated["_month_number"] = month_number.loc[month_number.notna()].astype(int)
    dated["_half"] = np.where(dated["_month_number"] <= 6, 1, 2)
    dated["_period_index"] = dated[year_column].astype(int) * 2 + dated["_half"].astype(int)
    dated["_period_label"] = dated[year_column].astype(str) + "H" + dated["_half"].astype(str)
    return dated, invalid


def rolling_half_year_rows(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    columns: list[str],
    model_names: list[str],
    seed: int,
    capacity_fractions: list[float],
) -> list[dict[str, Any]]:
    dated, invalid = add_half_year_period(frame, year_column)
    test_labels = ("1995H1", "1995H2", "1996H1", "1996H2")
    rows: list[dict[str, Any]] = []
    for test_label in test_labels:
        test_period = int(dated.loc[dated["_period_label"] == test_label, "_period_index"].iloc[0])
        train = dated.loc[dated["_period_index"] < test_period].copy()
        test = dated.loc[dated["_period_index"] == test_period].copy()
        train_y = train[target_column].to_numpy(dtype=int)
        test_y = test[target_column].to_numpy(dtype=int)
        split = core.SplitData(
            train_x=train[columns].copy(),
            train_y=train_y,
            test_x=test[columns].copy(),
            test_y=test_y,
            test_frame=test,
            train_years=sorted(int(value) for value in train[year_column].unique()),
            test_year=int(test[year_column].iloc[0]),
        )
        for model_name in model_names:
            _, _, metrics = core.fit_and_score(model_name, split, seed, capacity_fractions)
            top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
            rows.append(
                {
                    "test_period": test_label,
                    "model": model_name,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "test_positives": int(test_y.sum()),
                    "test_prevalence": float(test_y.mean()),
                    "invalid_month_rows_excluded": invalid,
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "ece_equal_width_10": metrics["ece_equal_width_10"],
                    "top_10_precision": top_ten["precision"],
                    "top_10_capture": top_ten["positive_capture"],
                    "top_10_lift": top_ten["lift_vs_random"],
                    "low_positive_warning": int(test_y.sum()) < 30,
                }
            )
    return rows


def suspect_feature_sets(strict_exclusions: list[str]) -> dict[str, list[str]]:
    strict = {core.canonical(value) for value in strict_exclusions}
    sets: dict[str, list[str]] = {"strict": sorted(strict)}
    for count in range(1, len(SUSPECT_FIELDS) + 1):
        for included in combinations(SUSPECT_FIELDS, count):
            name = "plus_" + "_".join(included)
            sets[name] = sorted(strict - set(included))
    return sets


def suspect_ablation_rows(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    strict_exclusions: list[str],
    model_names: list[str],
    seed: int,
    capacity_fractions: list[float],
    confirmation_year: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature_set, exclusions in suspect_feature_sets(strict_exclusions).items():
        columns = core.feature_columns(frame, target_column, year_column, exclusions)
        split = core.make_split(
            frame,
            target_column,
            year_column,
            columns,
            confirmation_year,
        )
        for model_name in model_names:
            _, _, metrics = core.fit_and_score(model_name, split, seed, capacity_fractions)
            top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
            rows.append(
                {
                    "feature_set": feature_set,
                    "included_suspect_fields": ",".join(
                        field for field in SUSPECT_FIELDS if field not in set(exclusions)
                    ),
                    "feature_count": len(columns),
                    "model": model_name,
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "top_10_precision": top_ten["precision"],
                    "top_10_capture": top_ten["positive_capture"],
                    "top_10_lift": top_ten["lift_vs_random"],
                }
            )
    return rows


def fit_temporal_calibrators(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    columns: list[str],
    model_name: str,
    seed: int,
    selection_year: int,
    confirmation_year: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    selection = core.make_split(
        frame,
        target_column,
        year_column,
        columns,
        selection_year,
    )
    selection_model = core.build_model(model_name, selection.train_x, selection.train_y, seed)
    selection_model.fit(selection.train_x, selection.train_y)
    calibration_scores = selection_model.predict_proba(selection.test_x)[:, 1]

    sigmoid = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    sigmoid.fit(logit(calibration_scores).reshape(-1, 1), selection.test_y)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(calibration_scores, selection.test_y)

    confirmation = core.make_split(
        frame,
        target_column,
        year_column,
        columns,
        confirmation_year,
    )
    confirmation_model = core.build_model(
        model_name,
        confirmation.train_x,
        confirmation.train_y,
        seed,
    )
    confirmation_model.fit(confirmation.train_x, confirmation.train_y)
    raw = confirmation_model.predict_proba(confirmation.test_x)[:, 1]
    calibrated = {
        "uncalibrated": raw,
        "sigmoid_overtime": sigmoid.predict_proba(logit(raw).reshape(-1, 1))[:, 1],
        "isotonic_overtime": isotonic.predict(raw),
    }
    return confirmation.test_y, raw, calibrated


def calibration_rows(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    columns: list[str],
    model_names: list[str],
    seed: int,
    capacity_fractions: list[float],
    selection_year: int,
    confirmation_year: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name in model_names:
        y_true, raw, calibrated = fit_temporal_calibrators(
            frame,
            target_column,
            year_column,
            columns,
            model_name,
            seed,
            selection_year,
            confirmation_year,
        )
        raw_order = np.argsort(raw, kind="stable")
        for method, scores in calibrated.items():
            metrics = core.evaluate_scores(y_true, scores, capacity_fractions)
            top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
            order_changes = int(np.sum(np.argsort(scores, kind="stable") != raw_order))
            rows.append(
                {
                    "model": model_name,
                    "method": method,
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "log_loss": metrics["log_loss"],
                    "ece_equal_width_10": metrics["ece_equal_width_10"],
                    "ece_equal_mass_10": metrics["ece_equal_mass_10"],
                    "calibration_slope": metrics["calibration_slope"],
                    "calibration_intercept": metrics["calibration_intercept"],
                    "top_10_lift": top_ten["lift_vs_random"],
                    "ranking_order_position_changes": order_changes,
                }
            )
    return rows


def pairwise_model_rows(
    y_true: np.ndarray,
    score_map: dict[str, np.ndarray],
    repetitions: int,
    seed: int,
) -> list[dict[str, Any]]:
    metric_functions: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
        "roc_auc": lambda y, scores: float(roc_auc_score(y, scores)),
        "average_precision": lambda y, scores: float(average_precision_score(y, scores)),
        "top_10_lift": lambda y, scores: top_fraction_metric(
            y, scores, 0.10, "lift_vs_random"
        ),
    }
    rows: list[dict[str, Any]] = []
    for pair_index, (first, second) in enumerate(combinations(sorted(score_map), 2)):
        for metric_index, (metric_name, metric) in enumerate(metric_functions.items()):
            result = paired_bootstrap_difference(
                y_true,
                score_map[first],
                score_map[second],
                metric,
                repetitions,
                seed + pair_index * 100 + metric_index,
            )
            rows.append(
                {
                    "first_model": first,
                    "second_model": second,
                    "metric": metric_name,
                    **result,
                    "interval_excludes_zero": result["ci_low"] > 0 or result["ci_high"] < 0,
                }
            )
    return rows


def subgroup_point_metrics(
    groups: np.ndarray,
    y_true: np.ndarray,
    scores: np.ndarray,
    selection_fraction: float,
) -> dict[str, dict[str, float | int | None]]:
    capacity = max(1, int(round(len(y_true) * selection_fraction)))
    selected = np.zeros(len(y_true), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:capacity]] = True
    result: dict[str, dict[str, float | int | None]] = {}
    for value in sorted(pd.Series(groups, dtype="string").fillna("<missing>").unique().tolist()):
        mask = pd.Series(groups, dtype="string").fillna("<missing>").eq(value).to_numpy()
        group_y = y_true[mask]
        group_selected = selected[mask]
        positives = int(group_y.sum())
        negatives = int((group_y == 0).sum())
        selected_count = int(group_selected.sum())
        true_positive = int(((group_y == 1) & group_selected).sum())
        false_positive = int(((group_y == 0) & group_selected).sum())
        result[str(value)] = {
            "rows": int(mask.sum()),
            "positives": positives,
            "negatives": negatives,
            "selection_rate": float(selected_count / max(int(mask.sum()), 1)),
            "selected_precision": float(true_positive / selected_count) if selected_count else None,
            "true_positive_rate": float(true_positive / positives) if positives else None,
            "false_positive_rate": float(false_positive / negatives) if negatives else None,
        }
    return result


def subgroup_bootstrap_rows(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    attributes: list[str],
    repetitions: int,
    seed: int,
    selection_fraction: float = 0.10,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for attribute_index, attribute in enumerate(attributes):
        groups = frame[attribute].astype("string").fillna("<missing>").to_numpy()
        point = subgroup_point_metrics(groups, y_true, scores, selection_fraction)
        distributions: dict[str, dict[str, list[float]]] = {
            group: {
                "selection_rate": [],
                "selected_precision": [],
                "true_positive_rate": [],
                "false_positive_rate": [],
            }
            for group in point
        }
        local_rng = np.random.default_rng(rng.integers(0, 2**32 - 1) + attribute_index)
        for _ in range(repetitions):
            indices = core.stratified_bootstrap_indices(y_true, local_rng)
            sampled = subgroup_point_metrics(
                groups[indices],
                y_true[indices],
                scores[indices],
                selection_fraction,
            )
            for group, metrics in sampled.items():
                if group not in distributions:
                    continue
                for metric_name in distributions[group]:
                    value = metrics[metric_name]
                    if value is not None and math.isfinite(float(value)):
                        distributions[group][metric_name].append(float(value))
        for group, metrics in point.items():
            row: dict[str, Any] = {
                "attribute": attribute,
                "group": group,
                **metrics,
                "small_count_warning": int(metrics["positives"]) < 10
                or int(metrics["negatives"]) < 30,
            }
            for metric_name, values in distributions[group].items():
                if values:
                    lower, upper = np.quantile(values, [0.025, 0.975])
                    row[f"{metric_name}_ci_low"] = float(lower)
                    row[f"{metric_name}_ci_high"] = float(upper)
                else:
                    row[f"{metric_name}_ci_low"] = None
                    row[f"{metric_name}_ci_high"] = None
            rows.append(row)
    return rows


def run_followup(
    output_dir: Path,
    config_path: Path,
    data_manifest_path: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    protocol = core.load_protocol(config_path)
    seed = int(protocol["random_seed"])
    capacity_fractions = [float(value) for value in protocol["capacity_fractions"]]
    bootstrap_repetitions = int(protocol["bootstrap_repetitions"])

    dataset_path, provenance = core.resolve_dataset(None, output_dir / "cache" / "fraud_oracle")
    frame, target_column, year_column = core.load_and_validate(dataset_path)
    core.validate_dataset_manifest(
        data_manifest_path,
        dataset_path,
        frame,
        target_column,
        year_column,
    )
    strict_config = protocol["feature_sets"][protocol["primary_feature_set"]]
    strict_columns = core.feature_columns(
        frame,
        target_column,
        year_column,
        strict_config["exclude_canonical"],
    )

    rolling = rolling_half_year_rows(
        frame,
        target_column,
        year_column,
        strict_columns,
        list(protocol["models"]),
        seed,
        capacity_fractions,
    )
    rolling_frame = pd.DataFrame(rolling)
    rolling_frame.to_csv(tables_dir / "rolling_half_year.csv", index=False)

    suspect = suspect_ablation_rows(
        frame,
        target_column,
        year_column,
        list(strict_config["exclude_canonical"]),
        list(protocol["models"]),
        seed,
        capacity_fractions,
        int(protocol["confirmation_year"]),
    )
    suspect_frame = pd.DataFrame(suspect)
    suspect_frame.to_csv(tables_dir / "suspect_feature_ablation.csv", index=False)

    confirmation = core.make_split(
        frame,
        target_column,
        year_column,
        strict_columns,
        int(protocol["confirmation_year"]),
    )
    score_map: dict[str, np.ndarray] = {}
    for model_name in protocol["models"]:
        _, scores, _ = core.fit_and_score(
            model_name,
            confirmation,
            seed,
            capacity_fractions,
        )
        score_map[model_name] = scores
    pairwise = pairwise_model_rows(
        confirmation.test_y,
        score_map,
        bootstrap_repetitions,
        int(protocol["bootstrap_seed"]) + 10000,
    )
    pd.DataFrame(pairwise).to_csv(tables_dir / "paired_model_differences.csv", index=False)

    calibration = calibration_rows(
        frame,
        target_column,
        year_column,
        strict_columns,
        list(protocol["models"]),
        seed,
        capacity_fractions,
        int(protocol["selection_year"]),
        int(protocol["confirmation_year"]),
    )
    calibration_frame = pd.DataFrame(calibration)
    calibration_frame.to_csv(tables_dir / "temporal_calibration.csv", index=False)

    attribute_lookup = {core.canonical(column): column for column in confirmation.test_frame.columns}
    subgroup_attributes = [
        attribute_lookup[name]
        for name in ("sex", "accidentarea", "agenttype", "basepolicy")
        if name in attribute_lookup
    ]
    subgroup_models = [name for name in ("xgboost", "random_forest") if name in score_map]
    subgroup_rows: list[dict[str, Any]] = []
    for model_index, model_name in enumerate(subgroup_models):
        model_rows = subgroup_bootstrap_rows(
            confirmation.test_frame,
            confirmation.test_y,
            score_map[model_name],
            subgroup_attributes,
            min(bootstrap_repetitions, 500),
            int(protocol["bootstrap_seed"]) + 20000 + model_index * 1000,
        )
        for row in model_rows:
            row["model"] = model_name
        subgroup_rows.extend(model_rows)
    pd.DataFrame(subgroup_rows).to_csv(
        tables_dir / "subgroup_bootstrap_intervals.csv",
        index=False,
    )

    rolling_summary = (
        rolling_frame.groupby("model", as_index=False)
        .agg(
            windows=("test_period", "count"),
            mean_roc_auc=("roc_auc", "mean"),
            min_roc_auc=("roc_auc", "min"),
            mean_average_precision=("average_precision", "mean"),
            mean_top_10_lift=("top_10_lift", "mean"),
            min_top_10_lift=("top_10_lift", "min"),
        )
        .sort_values("mean_average_precision", ascending=False)
    )
    rolling_summary.to_csv(tables_dir / "rolling_model_summary.csv", index=False)

    strict_xgb = suspect_frame.loc[
        (suspect_frame["feature_set"] == "strict")
        & (suspect_frame["model"] == "xgboost")
    ].iloc[0]
    fault_xgb = suspect_frame.loc[
        (suspect_frame["feature_set"] == "plus_fault")
        & (suspect_frame["model"] == "xgboost")
    ].iloc[0]
    calibration_best = calibration_frame.sort_values("brier_score").iloc[0]

    result = {
        "analysis_status": "post-development-holdout follow-up; exploratory unless separately stated",
        "dataset_sha256": provenance.sha256,
        "rolling_windows": rolling_summary.to_dict(orient="records"),
        "fault_sensitivity_xgboost": {
            "strict_roc_auc": float(strict_xgb["roc_auc"]),
            "plus_fault_roc_auc": float(fault_xgb["roc_auc"]),
            "strict_top_10_lift": float(strict_xgb["top_10_lift"]),
            "plus_fault_top_10_lift": float(fault_xgb["top_10_lift"]),
        },
        "best_brier_calibration_row": calibration_best.to_dict(),
        "evidence_boundary": (
            "All analyses use a holdout already observed in development run 001 or repeated temporal "
            "windows. They strengthen diagnosis and uncertainty estimation but are not a new untouched "
            "confirmation experiment."
        ),
    }
    (output_dir / "followup_results.json").write_text(
        json.dumps(core.clean_json(result), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary = [
        "# ClaimForge paper follow-up summary",
        "",
        "This package is explicitly post-development-holdout analysis, not a new confirmation test.",
        "",
        f"- Strict XGBoost AUC: {strict_xgb['roc_auc']:.4f}",
        f"- XGBoost with Fault AUC: {fault_xgb['roc_auc']:.4f}",
        f"- Strict XGBoost Top-10% lift: {strict_xgb['top_10_lift']:.3f}×",
        f"- XGBoost with Fault Top-10% lift: {fault_xgb['top_10_lift']:.3f}×",
        f"- Lowest Brier row: {calibration_best['model']} / {calibration_best['method']} "
        f"({calibration_best['brier_score']:.4f})",
        "",
        "See the machine-readable tables for rolling windows, paired intervals, calibration, and subgroup uncertainty.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return core.clean_json(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ClaimForge post-audit follow-up analyses.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper_followup"))
    parser.add_argument("--config", type=Path, default=Path("paper/configs/core.yaml"))
    parser.add_argument(
        "--data-manifest",
        type=Path,
        default=Path("paper/data_manifest.json"),
    )
    arguments = parser.parse_args()
    result = run_followup(arguments.output_dir, arguments.config, arguments.data_manifest)
    print(f"results={arguments.output_dir / 'followup_results.json'}")
    print(f"fault_auc_delta={result['fault_sensitivity_xgboost']['plus_fault_roc_auc'] - result['fault_sensitivity_xgboost']['strict_roc_auc']:.6f}")


if __name__ == "__main__":
    main()
