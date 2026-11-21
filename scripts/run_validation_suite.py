from __future__ import annotations

import argparse
import json
import math
import shutil
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from claimforge.validation import (
    calibration_table,
    capacity_curve,
    expected_calibration_error,
    label_coverage_by_period,
    paired_bootstrap_difference,
    population_stability_index,
    subgroup_diagnostics,
    summarize_stability,
)
from run_external_benchmark import (
    CALENDAR_POSITION_FIELDS,
    CHAMPION_MODEL,
    CHAMPION_SELECTION,
    bootstrap_interval,
    build_gradient_boosting,
    build_models,
    build_preprocessor,
    load_and_validate,
    resolve_dataset,
    sha256_file,
)

RANDOM_SEED = 42
CAPACITY_FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
STABILITY_SEEDS = (11, 23, 42, 71, 101)
LEGACY_CHALLENGER = "extra_trees"
CALENDAR_KEPT_MODEL = "gradient_boosting_with_calendar"
LABEL_QUIET_RATIO = 0.25
REVIEW_BUDGETS = (0.01, 0.02, 0.05, 0.07, 0.10, 0.20, 0.30, 0.40, 0.50)
CEILING_REPEATS = 3
HIGH_RISK_SEGMENT = "Policy holder at fault and base policy other than liability-only."
MONTH_ORDER = {
    month: index
    for index, month in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    )
}
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/125/"
    "insurance%2Bcompany%2Bbenchmark%2Bcoil%2B2000.zip"
)
UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/125/insurance%2Bcompany%2Bbenchmark%2Bcoil%2B2000"
UCI_DOI = "10.24432/C5630S"


def download_file(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ClaimForge validation suite/2.0"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:  # noqa: S310
        destination.write_bytes(response.read())


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean_json(item) for item in value]
    if isinstance(value, tuple):
        return [clean_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


def fraud_feature_columns(frame: pd.DataFrame, target_column: str, year_column: str) -> list[str]:
    excluded = {target_column, year_column}
    for column in frame.columns:
        if column.lower().replace("_", "") == "policynumber":
            excluded.add(column)
    return [column for column in frame.columns if column not in excluded]


def evaluate_probability_model(
    model: Pipeline,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    test_y: np.ndarray,
    bootstrap_repetitions: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.fit(train_x, train_y)
    train_scores = model.predict_proba(train_x)[:, 1]
    test_scores = model.predict_proba(test_x)[:, 1]
    metrics = {
        "roc_auc": float(roc_auc_score(test_y, test_scores)),
        "roc_auc_95_ci": bootstrap_interval(
            test_y,
            test_scores,
            "roc_auc",
            bootstrap_repetitions,
        ),
        "average_precision": float(average_precision_score(test_y, test_scores)),
        "average_precision_95_ci": bootstrap_interval(
            test_y,
            test_scores,
            "average_precision",
            bootstrap_repetitions,
        ),
        "brier_score": float(brier_score_loss(test_y, test_scores)),
        "expected_calibration_error_10_bins": expected_calibration_error(
            test_y,
            test_scores,
            n_bins=10,
        ),
        "calibration_table": calibration_table(test_y, test_scores, n_bins=10),
        "capacity_curve": capacity_curve(test_y, test_scores, CAPACITY_FRACTIONS),
        "score_population_stability_vs_train": population_stability_index(
            train_scores,
            test_scores,
            n_bins=10,
        ),
    }
    return metrics, train_scores, test_scores


def expanding_temporal_validation(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    bootstrap_repetitions: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feature_columns = fraud_feature_columns(frame, target_column, year_column)
    years = sorted(int(year) for year in frame[year_column].unique())
    split_results: list[dict[str, Any]] = []
    latest_context: dict[str, Any] = {}
    for test_year in years[1:]:
        train = frame.loc[frame[year_column] < test_year].copy()
        test = frame.loc[frame[year_column] == test_year].copy()
        train_x = train[feature_columns]
        test_x = test[feature_columns]
        train_y = train[target_column].to_numpy(dtype=int)
        test_y = test[target_column].to_numpy(dtype=int)
        models: dict[str, Any] = {}
        fitted_models: dict[str, Pipeline] = {}
        score_map: dict[str, np.ndarray] = {}
        for model_name, model in build_models(train_x).items():
            metrics, _, test_scores = evaluate_probability_model(
                model,
                train_x,
                train_y,
                test_x,
                test_y,
                bootstrap_repetitions,
            )
            models[model_name] = metrics
            fitted_models[model_name] = model
            score_map[model_name] = test_scores
        split_results.append(
            {
                "train_years": sorted(int(year) for year in train[year_column].unique()),
                "test_year": test_year,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "train_positive_rate": float(train_y.mean()),
                "test_positive_rate": float(test_y.mean()),
                "models": models,
            }
        )
        if test_year == years[-1]:
            latest_context = {
                "train_x": train_x,
                "train_y": train_y,
                "test_x": test_x,
                "test_y": test_y,
                "test_frame": test,
                "fitted_models": fitted_models,
                "score_map": score_map,
                "feature_columns": feature_columns,
                "test_year": test_year,
            }
    return split_results, latest_context


def build_extra_trees(frame: pd.DataFrame, seed: int, n_estimators: int = 250) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(frame)),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=n_estimators,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def seed_stability(latest: dict[str, Any]) -> dict[str, Any]:
    auc_values: list[float] = []
    lift_values: list[float] = []
    runs: list[dict[str, float | int]] = []
    for seed in STABILITY_SEEDS:
        model = build_extra_trees(latest["train_x"], seed=seed)
        model.fit(latest["train_x"], latest["train_y"])
        scores = model.predict_proba(latest["test_x"])[:, 1]
        auc = float(roc_auc_score(latest["test_y"], scores))
        top_ten = capacity_curve(latest["test_y"], scores, [0.10])[0]
        lift = float(top_ten["lift_vs_random"])
        auc_values.append(auc)
        lift_values.append(lift)
        runs.append({"seed": seed, "roc_auc": auc, "top_10_lift": lift})
    return {
        "seeds": list(STABILITY_SEEDS),
        "runs": runs,
        "roc_auc": summarize_stability(auc_values),
        "top_10_lift": summarize_stability(lift_values),
    }


def missingness_stress(
    latest: dict[str, Any],
    model_name: str = LEGACY_CHALLENGER,
) -> list[dict[str, float]]:
    model = latest["fitted_models"][model_name]
    test_x = latest["test_x"]
    test_y = latest["test_y"]
    random = np.random.default_rng(RANDOM_SEED)
    results: list[dict[str, float]] = []
    for missing_fraction in (0.0, 0.05, 0.10, 0.20):
        stressed = test_x.copy()
        if missing_fraction:
            mask = random.random(stressed.shape) < missing_fraction
            for column_index, column in enumerate(stressed.columns):
                stressed.loc[mask[:, column_index], column] = np.nan
        scores = model.predict_proba(stressed)[:, 1]
        top_ten = capacity_curve(test_y, scores, [0.10])[0]
        results.append(
            {
                "missing_fraction": missing_fraction,
                "roc_auc": float(roc_auc_score(test_y, scores)),
                "average_precision": float(average_precision_score(test_y, scores)),
                "top_10_capture": float(top_ten["positive_capture"]),
                "top_10_lift": float(top_ten["lift_vs_random"]),
            }
        )
    return results


def fraud_subgroups(
    latest: dict[str, Any],
    model_name: str = LEGACY_CHALLENGER,
) -> dict[str, list[dict[str, Any]]]:
    frame = latest["test_frame"]
    scores = latest["score_map"][model_name]
    y_true = latest["test_y"]
    lookup = {column.lower(): column for column in frame.columns}
    diagnostics: dict[str, list[dict[str, Any]]] = {}
    for candidate in ("Sex", "AccidentArea", "AgentType", "Fault", "BasePolicy"):
        actual = lookup.get(candidate.lower())
        if actual is None:
            continue
        diagnostics[actual] = subgroup_diagnostics(
            frame[actual],
            y_true,
            scores,
            selection_fraction=0.10,
            min_rows=50,
        )
    return diagnostics


def month_column_name(frame: pd.DataFrame) -> str:
    lookup = {column.lower(): column for column in frame.columns}
    if "month" not in lookup:
        raise ValueError("The label-coverage diagnostic requires the accident Month field")
    return lookup["month"]


def motor_label_coverage(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
) -> dict[str, Any]:
    """Tabulate fraud labels by accident year and month and flag months with almost none."""
    month_column = month_column_name(frame)
    years: dict[str, Any] = {}
    monthly_rates: dict[int, dict[str, float]] = {}
    for year in sorted(int(value) for value in frame[year_column].unique()):
        subset = frame.loc[frame[year_column] == year]
        order = subset[month_column].map(MONTH_ORDER).to_numpy()
        ordered = subset.iloc[np.argsort(order, kind="stable")]
        rows = label_coverage_by_period(
            ordered[month_column],
            ordered[target_column].to_numpy(dtype=int),
            quiet_ratio=LABEL_QUIET_RATIO,
        )
        quiet = [row for row in rows if row["label_quiet"]]
        active = [row for row in rows if not row["label_quiet"]]
        years[str(year)] = {
            "months": rows,
            "quiet_months": [row["period"] for row in quiet],
            "quiet_rows": sum(row["rows"] for row in quiet),
            "quiet_positives": sum(row["positives"] for row in quiet),
            "active_rows": sum(row["rows"] for row in active),
            "active_positives": sum(row["positives"] for row in active),
        }
        monthly_rates[year] = {row["period"]: row["positive_rate"] for row in rows}
    rate_frame = pd.DataFrame(monthly_rates)
    ordered_years = sorted(monthly_rates)
    correlations = {
        f"{earlier}_vs_{later}": float(rate_frame[earlier].corr(rate_frame[later]))
        for earlier, later in zip(ordered_years[:-1], ordered_years[1:], strict=True)
    }
    return {
        "quiet_ratio": LABEL_QUIET_RATIO,
        "definition": (
            "A month is label-quiet when its fraud-label rate is below one quarter of "
            "that year's overall rate."
        ),
        "years": years,
        "monthly_rate_correlation_between_consecutive_years": correlations,
        "scope": (
            "Descriptive dataset diagnostic. The public file does not say why labels "
            "cluster in blocks."
        ),
    }


def calendar_diagnostics(latest: dict[str, Any], coverage: dict[str, Any]) -> dict[str, Any]:
    """Show how calendar fields steer the final-holdout queue into label-quiet months."""
    test_frame = latest["test_frame"]
    test_y = latest["test_y"]
    quiet_months = coverage["years"][str(latest["test_year"])]["quiet_months"]
    quiet = test_frame[month_column_name(test_frame)].isin(quiet_months).to_numpy()
    calendar_kept = build_gradient_boosting(latest["train_x"], keep_calendar=True)
    calendar_kept.fit(latest["train_x"], latest["train_y"])
    score_map = {
        LEGACY_CHALLENGER: latest["score_map"][LEGACY_CHALLENGER],
        CALENDAR_KEPT_MODEL: calendar_kept.predict_proba(latest["test_x"])[:, 1],
        CHAMPION_MODEL: latest["score_map"][CHAMPION_MODEL],
    }
    capacity = max(1, int(round(len(test_y) * 0.10)))
    models: dict[str, Any] = {}
    for name, scores in score_map.items():
        selected = np.argsort(-scores, kind="stable")[:capacity]
        selected_active = ~quiet[selected]
        active_top_ten = capacity_curve(test_y[~quiet], scores[~quiet], [0.10])[0]
        models[name] = {
            "roc_auc": float(roc_auc_score(test_y, scores)),
            "top_10_positives_found": int(test_y[selected].sum()),
            "top_10_slots_in_label_quiet_months": int(quiet[selected].sum()),
            "top_10_precision_in_label_active_months": float(
                test_y[selected][selected_active].mean()
            ),
            "label_active_months_only": {
                "roc_auc": float(roc_auc_score(test_y[~quiet], scores[~quiet])),
                "average_precision": float(
                    average_precision_score(test_y[~quiet], scores[~quiet])
                ),
                "top_10_capacity": int(active_top_ten["capacity"]),
                "top_10_positives_found": int(active_top_ten["positives_found"]),
                "top_10_lift_vs_random": float(active_top_ten["lift_vs_random"]),
            },
        }
    return {
        "test_year": latest["test_year"],
        "label_quiet_months": list(quiet_months),
        "label_quiet_rows": int(quiet.sum()),
        "label_quiet_positives": int(test_y[quiet].sum()),
        "label_active_rows": int((~quiet).sum()),
        "label_active_positives": int(test_y[~quiet].sum()),
        "top_10_capacity": capacity,
        "quiet_slots_expected_if_calendar_blind": float(capacity * quiet.mean()),
        "models": models,
        "scope": (
            "Descriptive attribution. Quiet months are identified from holdout labels, so "
            "label-active figures are not an untouched test result."
        ),
    }


def random_split_diagnostic(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
) -> dict[str, Any]:
    """Score the same learner on random splits, with and without the fields that reveal label blocks."""
    base_columns = fraud_feature_columns(frame, target_column, year_column)
    with_time = frame[[*base_columns, year_column]].copy()
    with_time[year_column] = with_time[year_column].astype(str)
    without_time = frame[base_columns]
    # The champion's fields plus one label saying which year-month the claim belongs to.
    with_block = without_time.assign(
        claim_year_month=frame[year_column].astype(str) + "-" + frame[month_column_name(frame)]
    )
    target = frame[target_column].to_numpy(dtype=int)
    splitter = StratifiedShuffleSplit(n_splits=5, test_size=0.30, random_state=RANDOM_SEED)
    kept: dict[str, list[float]] = {"roc_auc": [], "top_10_lift": []}
    removed: dict[str, list[float]] = {"roc_auc": [], "top_10_lift": []}
    block: dict[str, list[float]] = {"roc_auc": [], "top_10_lift": []}
    for train_index, test_index in splitter.split(with_time, target):
        for store, features, keep_calendar in (
            (kept, with_time, True),
            (removed, without_time, False),
            (block, with_block, False),
        ):
            model = build_gradient_boosting(features.iloc[train_index], keep_calendar=keep_calendar)
            model.fit(features.iloc[train_index], target[train_index])
            scores = model.predict_proba(features.iloc[test_index])[:, 1]
            top_ten = capacity_curve(target[test_index], scores, [0.10])[0]
            store["roc_auc"].append(float(roc_auc_score(target[test_index], scores)))
            store["top_10_lift"].append(float(top_ten["lift_vs_random"]))
    return {
        "splits": 5,
        "test_size": 0.30,
        "features": "All fields including Year and calendar position; PolicyNumber removed.",
        "roc_auc": summarize_stability(kept["roc_auc"]),
        "top_10_lift": summarize_stability(kept["top_10_lift"]),
        "without_calendar_or_year": {
            "features": "Champion fields only: no Year and no calendar position.",
            "roc_auc": summarize_stability(removed["roc_auc"]),
            "top_10_lift": summarize_stability(removed["top_10_lift"]),
            "scope": (
                "Same-distribution result with no label-block leak. Training and test rows "
                "come from the same years, so it is not a forward-looking test."
            ),
        },
        "with_one_year_month_field": {
            "features": "Champion fields plus a single year-month label.",
            "roc_auc": summarize_stability(block["roc_auc"]),
            "top_10_lift": summarize_stability(block["top_10_lift"]),
            "scope": (
                "Leak demonstration: one field that names the label block is enough to "
                "inflate random-split scores."
            ),
        },
        "scope": (
            "Methodology diagnostic only. Random splits let a model learn which year-month "
            "blocks carry labels; these scores are not ClaimForge results."
        ),
    }


def high_risk_segment(frame: pd.DataFrame) -> np.ndarray:
    """Claims where the policy holder is at fault and the policy covers their own vehicle."""
    lookup = {column.lower(): column for column in frame.columns}
    fault = frame[lookup["fault"]].astype(str).str.strip().str.lower()
    base_policy = frame[lookup["basepolicy"]].astype(str).str.strip().str.lower()
    return ((fault == "policy holder") & (base_policy != "liability")).to_numpy()


def ranking_summary(y_true: np.ndarray, scores: np.ndarray, focus: np.ndarray) -> dict[str, float]:
    top_ten = capacity_curve(y_true, scores, [0.10])[0]
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "top_10_lift": float(top_ten["lift_vs_random"]),
        "focus_roc_auc": float(roc_auc_score(y_true[focus], scores[focus])),
    }


def signal_ceiling_diagnostics(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    coverage: dict[str, Any],
) -> dict[str, Any]:
    """Measure how much ranking signal the non-calendar fields hold in each year.

    Same-year cross-validation removes drift and gives the model that year's own labels, so
    it bounds what a forward-looking model could reach. ``focus`` rows are high-risk-segment
    claims in months that carry labels; ranking inside them shows what is left once the
    coarse segment has been recognised.
    """
    feature_columns = fraud_feature_columns(frame, target_column, year_column)
    month_column = month_column_name(frame)
    years: dict[str, Any] = {}
    for year in sorted(int(value) for value in frame[year_column].unique()):
        subset = frame.loc[frame[year_column] == year]
        features = subset[feature_columns]
        target = subset[target_column].to_numpy(dtype=int)
        segment = high_risk_segment(subset)
        quiet_months = coverage["years"][str(year)]["quiet_months"]
        focus = segment & ~subset[month_column].isin(quiet_months).to_numpy()
        repeats: list[dict[str, float]] = []
        for repeat in range(CEILING_REPEATS):
            out_of_fold = np.zeros(len(subset))
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=repeat)
            for train_index, test_index in splitter.split(features, target):
                model = build_gradient_boosting(features.iloc[train_index])
                model.fit(features.iloc[train_index], target[train_index])
                out_of_fold[test_index] = model.predict_proba(features.iloc[test_index])[:, 1]
            repeats.append(ranking_summary(target, out_of_fold, focus))
        entry: dict[str, Any] = {
            "rows": int(len(subset)),
            "positives": int(target.sum()),
            "segment_share_of_rows": float(segment.mean()),
            "segment_share_of_positives": float(target[segment].sum() / target.sum()),
            "focus_rows": int(focus.sum()),
            "focus_positive_rate": float(target[focus].mean()),
            "same_year_cross_validation": {
                key: float(np.mean([row[key] for row in repeats])) for key in repeats[0]
            },
        }
        earlier = frame.loc[frame[year_column] < year]
        if len(earlier):
            model = build_gradient_boosting(earlier[feature_columns])
            model.fit(earlier[feature_columns], earlier[target_column].to_numpy(dtype=int))
            forward = model.predict_proba(features)[:, 1]
            entry["forward_from_earlier_years"] = {
                **ranking_summary(target, forward, focus),
                "review_budget_curve": capacity_curve(target, forward, REVIEW_BUDGETS),
            }
        years[str(year)] = entry
    return {
        "model": CHAMPION_MODEL,
        "segment": HIGH_RISK_SEGMENT,
        "focus_definition": "High-risk-segment claims outside that year's label-quiet months.",
        "same_year_folds": 5,
        "same_year_repeats": CEILING_REPEATS,
        "years": years,
        "scope": (
            "Ceiling diagnostic. Same-year figures use that year's own labels and are not "
            "forward-looking results."
        ),
    }


def champion_diagnostics(latest: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": CHAMPION_MODEL,
        "selection": CHAMPION_SELECTION,
        "calendar_position_fields_excluded": list(CALENDAR_POSITION_FIELDS),
        "development_year_note": (
            "1995 informed the specification, so the 1994-to-1995 row is a development "
            "result for this model. Only 1996 is an untouched holdout."
        ),
        "seed_note": (
            "The specification has no random component; repeated seeds give identical scores."
        ),
        "missingness_stress": missingness_stress(latest, CHAMPION_MODEL),
        "subgroup_diagnostics": fraud_subgroups(latest, CHAMPION_MODEL),
        "paired_bootstrap_vs_extra_trees": paired_bootstrap_difference(
            latest["test_y"],
            latest["score_map"][CHAMPION_MODEL],
            latest["score_map"][LEGACY_CHALLENGER],
            fraction=0.10,
            repetitions=1000,
            seed=RANDOM_SEED,
        ),
    }


def locate_case_insensitive(root: Path, file_name: str) -> Path:
    matches = [path for path in root.rglob("*") if path.is_file() and path.name.lower() == file_name.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {file_name} in UCI archive, found {len(matches)}")
    return matches[0]


def resolve_coil_dataset(cache_dir: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "coil2000.zip"
    if not archive.exists():
        download_file(UCI_DATASET_URL, archive)
    extract_dir = cache_dir / "coil2000"
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True)
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(extract_dir)
    train_path = locate_case_insensitive(extract_dir, "ticdata2000.txt")
    test_path = locate_case_insensitive(extract_dir, "ticeval2000.txt")
    target_path = locate_case_insensitive(extract_dir, "tictgts2000.txt")
    train = pd.read_csv(train_path, sep=r"\s+", header=None)
    test_x = pd.read_csv(test_path, sep=r"\s+", header=None)
    test_y_frame = pd.read_csv(target_path, sep=r"\s+", header=None)
    if train.shape != (5_822, 86):
        raise ValueError(f"Expected COIL train shape (5822, 86), received {train.shape}")
    if test_x.shape != (4_000, 85):
        raise ValueError(f"Expected COIL test shape (4000, 85), received {test_x.shape}")
    if test_y_frame.shape != (4_000, 1):
        raise ValueError(f"Expected COIL target shape (4000, 1), received {test_y_frame.shape}")
    train_x = train.iloc[:, :-1].copy()
    train_y = train.iloc[:, -1].to_numpy(dtype=int)
    test_y = test_y_frame.iloc[:, 0].to_numpy(dtype=int)
    if set(np.unique(train_y)) != {0, 1} or set(np.unique(test_y)) != {0, 1}:
        raise ValueError("COIL target files must contain both binary classes")
    provenance = {
        "dataset": "Insurance Company Benchmark (COIL 2000)",
        "dataset_page": UCI_DATASET_PAGE,
        "download_url": UCI_DATASET_URL,
        "doi": UCI_DOI,
        "license_name": "CC BY 4.0",
        "archive_sha256": sha256_file(archive),
        "real_world_business_problem": True,
        "target": "CARAVAN mobile-home policy ownership",
    }
    return train_x, train_y, test_x, test_y, provenance


def build_coil_models() -> dict[str, Pipeline]:
    return {
        "balanced_logistic": Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3_000,
                        random_state=RANDOM_SEED,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            steps=[
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def run_coil_benchmark(cache_dir: Path, bootstrap_repetitions: int) -> tuple[dict[str, Any], pd.DataFrame]:
    train_x, train_y, test_x, test_y, provenance = resolve_coil_dataset(cache_dir)
    models: dict[str, Any] = {}
    predictions = pd.DataFrame({"source_row": np.arange(len(test_y)), "target": test_y})
    for model_name, model in build_coil_models().items():
        metrics, _, scores = evaluate_probability_model(
            model,
            train_x,
            train_y,
            test_x,
            test_y,
            bootstrap_repetitions,
        )
        models[model_name] = metrics
        predictions[f"{model_name}_score"] = scores
    return (
        {
            "provenance": provenance,
            "dataset": {
                "train_rows": int(len(train_x)),
                "test_rows": int(len(test_x)),
                "features": int(train_x.shape[1]),
                "train_positive_rate": float(train_y.mean()),
                "test_positive_rate": float(test_y.mean()),
            },
            "method": {
                "official_train_test_split": True,
                "test_set_tuning": False,
                "resampling": False,
                "fixed_models": ["balanced_logistic", "extra_trees"],
            },
            "models": models,
            "scope": "Cross-domain insurance ranking benchmark; the target is policy ownership, not fraud.",
        },
        predictions,
    )


def render_report(results: dict[str, Any]) -> str:
    motor = results["motor_claims"]
    latest = motor["temporal_splits"][-1]
    motor_best_name, motor_best = max(
        latest["models"].items(),
        key=lambda item: item[1]["roc_auc"],
    )
    motor_top_ten = next(
        row for row in motor_best["capacity_curve"] if row["fraction"] == 0.10
    )
    calendar = motor["calendar_diagnostics"]
    ceiling = motor["signal_ceiling"]["years"][str(calendar["test_year"])]
    coil = results["coil_2000"]
    coil_best_name, coil_best = max(
        coil["models"].items(),
        key=lambda item: item[1]["roc_auc"],
    )
    coil_top_ten = next(
        row for row in coil_best["capacity_curve"] if row["fraction"] == 0.10
    )
    lines = [
        "# ClaimForge Expanded External Validation",
        "",
        "> Public benchmark evidence, not a carrier pilot, production certification, or fairness approval.",
        "",
        "## Evidence added",
        "",
        "- expanding-window motor-claims tests across every available future year;",
        "- bootstrap uncertainty, probability calibration, score drift, and full capacity curves;",
        "- random-seed stability, missing-data stress, and descriptive subgroup diagnostics;",
        "- an official held-out insurance-domain benchmark from UCI COIL 2000.",
        "",
        "## Motor-claims fraud benchmark",
        "",
        f"- Latest split: train {latest['train_years']}; test {latest['test_year']}",
        f"- Best fixed model: **{motor_best_name.replace('_', ' ').title()}**",
        f"- ROC-AUC: **{motor_best['roc_auc']:.3f}**",
        f"- PR-AUC: **{motor_best['average_precision']:.3f}**",
        f"- Top-10% capture: **{motor_top_ten['positive_capture']:.1%}**",
        f"- Top-10% lift: **{motor_top_ten['lift_vs_random']:.2f}×**",
        f"- Extra Trees five-seed AUC range: **{motor['robustness']['seed_stability']['roc_auc']['min']:.3f}–{motor['robustness']['seed_stability']['roc_auc']['max']:.3f}**",
        f"- {motor['champion']['selection']}",
        "",
        "## Label coverage and calendar fields",
        "",
        f"- Label-quiet months in {calendar['test_year']}: {', '.join(calendar['label_quiet_months'])} — **{calendar['label_quiet_positives']} fraud labels in {calendar['label_quiet_rows']:,} claims**",
        f"- Top-10% queue slots spent in those months: Extra Trees **{calendar['models'][LEGACY_CHALLENGER]['top_10_slots_in_label_quiet_months']}**, gradient boosting without calendar fields **{calendar['models'][CHAMPION_MODEL]['top_10_slots_in_label_quiet_months']}** of {calendar['top_10_capacity']}",
        f"- Random 70/30 split with Year and calendar fields kept: mean ROC-AUC **{motor['random_split_diagnostic']['roc_auc']['mean']:.3f}** — a methodology diagnostic, not a ClaimForge result",
        f"- Same-year ceiling for {calendar['test_year']}: top-10% lift **{ceiling['same_year_cross_validation']['top_10_lift']:.2f}×**; ROC-AUC inside the high-risk segment **{ceiling['same_year_cross_validation']['focus_roc_auc']:.3f}** same-year and **{ceiling['forward_from_earlier_years']['focus_roc_auc']:.3f}** forward",
        "",
        "## UCI COIL 2000 cross-domain insurance benchmark",
        "",
        f"- Official split: {coil['dataset']['train_rows']:,} train / {coil['dataset']['test_rows']:,} test",
        f"- Best fixed model: **{coil_best_name.replace('_', ' ').title()}**",
        f"- ROC-AUC: **{coil_best['roc_auc']:.3f}**",
        f"- PR-AUC: **{coil_best['average_precision']:.3f}**",
        f"- Top-10% target capture: **{coil_top_ten['positive_capture']:.1%}**",
        f"- Top-10% lift: **{coil_top_ten['lift_vs_random']:.2f}×**",
        "",
        "COIL 2000 tests ranking discipline on a real insurance marketing problem. It does not independently validate fraud detection because its target is caravan-policy ownership.",
        "",
        "## Boundaries",
        "",
        "- Historical public data can show reproducibility and ranking generalization, not modern carrier ROI.",
        "- Subgroup tables are diagnostics, not a finding of fairness or legal compliance.",
        "- Missingness stress is simulated and does not reproduce every production data failure.",
        "- Dollar value still requires approved carrier claim amounts, review costs, recoveries, and delayed outcomes.",
        "",
        f"Generated at `{results['generated_at']}`.",
    ]
    return "\n".join(lines) + "\n"


def run_motor_validation(
    output_dir: Path,
    bootstrap_repetitions: int,
    motor_dataset_path: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    motor_path, motor_provenance = resolve_dataset(
        motor_dataset_path,
        output_dir / "cache" / "fraud_oracle",
    )
    motor_frame, target_column, year_column = load_and_validate(motor_path)
    temporal_splits, latest = expanding_temporal_validation(
        motor_frame,
        target_column,
        year_column,
        bootstrap_repetitions,
    )
    robustness = {
        "seed_stability": seed_stability(latest),
        "missingness_stress": missingness_stress(latest),
        "subgroup_diagnostics": fraud_subgroups(latest),
        "subgroup_scope": "Descriptive diagnostics at one global top-10% queue cut; not fairness certification.",
    }
    motor_predictions = pd.DataFrame(
        {
            "source_row": latest["test_frame"].index,
            "year": latest["test_frame"][year_column].to_numpy(),
            "fraud_label": latest["test_y"],
            **{
                f"{name}_score": scores
                for name, scores in latest["score_map"].items()
            },
        }
    )
    motor_predictions.to_csv(output_dir / "motor_latest_predictions.csv", index=False)
    coverage = motor_label_coverage(motor_frame, target_column, year_column)
    return {
        "provenance": motor_provenance.__dict__,
        "dataset": {
            "rows": int(len(motor_frame)),
            "columns": int(motor_frame.shape[1]),
            "positive_rows": int(motor_frame[target_column].sum()),
            "positive_rate": float(motor_frame[target_column].mean()),
            "years": sorted(int(year) for year in motor_frame[year_column].unique()),
            "feature_count": len(fraud_feature_columns(motor_frame, target_column, year_column)),
        },
        "temporal_splits": temporal_splits,
        "robustness": robustness,
        "champion": champion_diagnostics(latest),
        "label_coverage": coverage,
        "calendar_diagnostics": calendar_diagnostics(latest, coverage),
        "random_split_diagnostic": random_split_diagnostic(
            motor_frame,
            target_column,
            year_column,
        ),
        "signal_ceiling": signal_ceiling_diagnostics(
            motor_frame,
            target_column,
            year_column,
            coverage,
        ),
    }


def run_suite(
    output_dir: Path,
    bootstrap_repetitions: int,
    motor_dataset_path: Path | None = None,
) -> dict[str, Any]:
    motor_results = run_motor_validation(output_dir, bootstrap_repetitions, motor_dataset_path)
    coil_results, coil_predictions = run_coil_benchmark(
        output_dir / "cache" / "coil_2000",
        bootstrap_repetitions,
    )
    coil_predictions.to_csv(output_dir / "coil_holdout_predictions.csv", index=False)
    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "validation_version": "2.1",
        "motor_claims": motor_results,
        "coil_2000": coil_results,
        "method": {
            "bootstrap_repetitions": bootstrap_repetitions,
            "capacity_fractions": list(CAPACITY_FRACTIONS),
            "random_seed": RANDOM_SEED,
            "test_set_tuning": False,
            "resampling": False,
            "champion_selection": CHAMPION_SELECTION,
        },
    }
    cleaned = clean_json(results)
    (output_dir / "validation_results.json").write_text(
        json.dumps(cleaned, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "validation_report.md").write_text(
        render_report(cleaned),
        encoding="utf-8",
    )
    return cleaned


def validate_gates(results: dict[str, Any]) -> None:
    motor_splits = results["motor_claims"]["temporal_splits"]
    if len(motor_splits) < 2:
        raise RuntimeError("Expected at least two expanding-window motor-claims tests")
    latest = motor_splits[-1]
    motor_best = max(model["roc_auc"] for model in latest["models"].values())
    motor_lift = max(
        next(row for row in model["capacity_curve"] if row["fraction"] == 0.10)[
            "lift_vs_random"
        ]
        for model in latest["models"].values()
    )
    coil = results["coil_2000"]
    coil_best = max(model["roc_auc"] for model in coil["models"].values())
    coil_lift = max(
        next(row for row in model["capacity_curve"] if row["fraction"] == 0.10)[
            "lift_vs_random"
        ]
        for model in coil["models"].values()
    )
    if motor_best < 0.70:
        raise RuntimeError(f"Motor benchmark AUC gate failed: {motor_best:.3f}")
    if motor_lift < 1.70:
        raise RuntimeError(f"Motor benchmark lift gate failed: {motor_lift:.3f}")
    if coil_best < 0.60:
        raise RuntimeError(f"COIL benchmark AUC gate failed: {coil_best:.3f}")
    if coil_lift < 1.20:
        raise RuntimeError(f"COIL benchmark lift gate failed: {coil_lift:.3f}")
    stability = results["motor_claims"]["robustness"]["seed_stability"]["roc_auc"]
    if stability["min"] < 0.70 or stability["std"] > 0.02:
        raise RuntimeError(f"Motor seed-stability gate failed: {stability}")
    champion = latest["models"][CHAMPION_MODEL]
    champion_lift = next(
        row for row in champion["capacity_curve"] if row["fraction"] == 0.10
    )["lift_vs_random"]
    if champion["roc_auc"] < 0.76:
        raise RuntimeError(f"Champion AUC gate failed: {champion['roc_auc']:.3f}")
    if champion_lift < 2.20:
        raise RuntimeError(f"Champion lift gate failed: {champion_lift:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expanded ClaimForge external validation.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/validation_suite"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=200)
    parser.add_argument(
        "--motor-dataset-path",
        type=Path,
        help="Local fraud_oracle.csv; accepted only if its SHA-256 matches the pinned digest.",
    )
    arguments = parser.parse_args()
    results = run_suite(
        arguments.output_dir,
        arguments.bootstrap_repetitions,
        arguments.motor_dataset_path,
    )
    validate_gates(results)
    latest = results["motor_claims"]["temporal_splits"][-1]
    motor_best_name, motor_best = max(
        latest["models"].items(),
        key=lambda item: item[1]["roc_auc"],
    )
    coil_best_name, coil_best = max(
        results["coil_2000"]["models"].items(),
        key=lambda item: item[1]["roc_auc"],
    )
    print(f"motor_best_model={motor_best_name}")
    print(f"motor_best_auc={motor_best['roc_auc']:.6f}")
    print(f"coil_best_model={coil_best_name}")
    print(f"coil_best_auc={coil_best['roc_auc']:.6f}")
    print(f"report={arguments.output_dir / 'validation_report.md'}")


if __name__ == "__main__":
    main()
