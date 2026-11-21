from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from claimforge.validation import capacity_curve, expected_calibration_error, population_stability_index
from run_external_benchmark import load_and_validate, resolve_dataset, sha256_file
from run_validation_suite import resolve_coil_dataset


TARGET_CANONICALS = {"fraudfoundp", "fraudfound", "fraud", "isfraud", "fraudindicator"}
SUSPECT_FEATURES: dict[str, tuple[str, str]] = {
    "policynumber": ("identifier", "claim/policy identifier; excluded from every model"),
    "year": ("split_only", "chronological split field; excluded from every model"),
    "repnumber": ("post_intake", "operational representative assignment may encode workflow policy"),
    "numberofsuppliments": (
        "post_intake",
        "repair supplements can arise after initial investigation referral",
    ),
    "numberofsupplements": (
        "post_intake",
        "repair supplements can arise after initial investigation referral",
    ),
    "fault": ("uncertain", "fault attribution may be revised after investigation"),
}
TARGETED_MISSING_CANONICALS = (
    "basepolicy",
    "policytype",
    "vehiclecategory",
    "agenttype",
    "accidentarea",
    "policereportfiled",
)


@dataclass(frozen=True)
class SplitData:
    train_x: pd.DataFrame
    train_y: np.ndarray
    test_x: pd.DataFrame
    test_y: np.ndarray
    test_frame: pd.DataFrame
    train_years: list[int]
    test_year: int


def canonical(name: str) -> str:
    return "".join(character.lower() for character in str(name) if character.isalnum())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    return value


def git_commit() -> str:
    configured = os.environ.get("GITHUB_SHA")
    if configured:
        return configured
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_protocol(config_path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_status") not in {"development", "frozen"}:
        raise ValueError("protocol_status must be development or frozen")
    if protocol.get("confirmation_year") == protocol.get("selection_year"):
        raise ValueError("selection and confirmation years must differ")
    return protocol


def validate_dataset_manifest(
    manifest_path: Path,
    fraud_path: Path,
    fraud_frame: pd.DataFrame,
    target_column: str,
    year_column: str,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["datasets"]["fraud_oracle"]
    actual_hash = sha256_file(fraud_path)
    checks = {
        "sha256": actual_hash == expected["sha256"],
        "rows": len(fraud_frame) == expected["expected_rows"],
        "columns": fraud_frame.shape[1] == expected["expected_columns_after_unnamed_drop"],
        "positive_rows": int(fraud_frame[target_column].sum()) == expected["expected_positive_rows"],
        "years": sorted(int(value) for value in fraud_frame[year_column].unique())
        == expected["expected_years"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"FraudOracle manifest validation failed: {failed}")
    return {"checks": checks, "sha256": actual_hash}


def feature_manifest(frame: pd.DataFrame, target_column: str, year_column: str) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for column in frame.columns:
        normalized = canonical(column)
        if column == target_column or normalized in TARGET_CANONICALS:
            availability, reason = "target", "outcome label; never a feature"
        elif column == year_column:
            availability, reason = SUSPECT_FEATURES["year"]
        elif normalized in SUSPECT_FEATURES:
            availability, reason = SUSPECT_FEATURES[normalized]
        else:
            availability = "intake_candidate"
            reason = "not identified as a downstream field; retained subject to dataset documentation"
        rows.append(
            {
                "column": str(column),
                "canonical": normalized,
                "availability": availability,
                "reason": reason,
            }
        )
    result = pd.DataFrame(rows)
    if result["canonical"].duplicated().any():
        duplicates = result.loc[result["canonical"].duplicated(keep=False), "column"].tolist()
        raise ValueError(f"Canonicalized feature names are not unique: {duplicates}")
    return result


def feature_columns(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    excluded_canonical: Iterable[str],
) -> list[str]:
    excluded = {canonical(item) for item in excluded_canonical}
    excluded.update(TARGET_CANONICALS)
    excluded.add(canonical(target_column))
    excluded.add(canonical(year_column))
    columns = [column for column in frame.columns if canonical(column) not in excluded]
    if not columns:
        raise ValueError("Feature set is empty")
    return columns


def make_split(
    frame: pd.DataFrame,
    target_column: str,
    year_column: str,
    columns: list[str],
    test_year: int,
) -> SplitData:
    train = frame.loc[frame[year_column] < test_year].copy()
    test = frame.loc[frame[year_column] == test_year].copy()
    if train.empty or test.empty:
        raise ValueError(f"Empty temporal split for test year {test_year}")
    train_y = train[target_column].to_numpy(dtype=int)
    test_y = test[target_column].to_numpy(dtype=int)
    if np.unique(train_y).size != 2 or np.unique(test_y).size != 2:
        raise ValueError(f"Both classes are required in train/test for {test_year}")
    return SplitData(
        train_x=train[columns].copy(),
        train_y=train_y,
        test_x=test[columns].copy(),
        test_y=test_y,
        test_frame=test,
        train_years=sorted(int(value) for value in train[year_column].unique()),
        test_year=test_year,
    )


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in frame.columns if column not in numeric]
    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=True),
            ),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipeline, numeric), ("categorical", categorical_pipeline, categorical)],
        sparse_threshold=1.0,
    )


def build_model(name: str, frame: pd.DataFrame, y: np.ndarray, seed: int) -> Pipeline:
    positive = max(int(y.sum()), 1)
    negative = max(int(len(y) - y.sum()), 1)
    if name == "logistic_regression":
        estimator: Any = LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            solver="liblinear",
            random_state=seed,
        )
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "xgboost":
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=negative / positive,
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
            verbosity=-1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", build_preprocessor(frame)), ("model", estimator)])


def adaptive_ece(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> float:
    order = np.argsort(scores, kind="stable")
    chunks = np.array_split(order, n_bins)
    total = len(y_true)
    return float(
        sum(
            (len(chunk) / total)
            * abs(float(scores[chunk].mean()) - float(y_true[chunk].mean()))
            for chunk in chunks
            if len(chunk)
        )
    )


def calibration_slope_intercept(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    model.fit(logits, y_true)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def evaluate_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    capacity_fractions: Iterable[float],
) -> dict[str, Any]:
    slope, intercept = calibration_slope_intercept(y_true, scores)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
        "log_loss": float(log_loss(y_true, np.clip(scores, 1e-9, 1 - 1e-9))),
        "ece_equal_width_10": float(expected_calibration_error(y_true, scores, n_bins=10)),
        "ece_equal_mass_10": adaptive_ece(y_true, scores, n_bins=10),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "capacity": capacity_curve(y_true, scores, capacity_fractions),
    }


def stratified_bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    sampled_positive = rng.choice(positive, size=len(positive), replace=True)
    sampled_negative = rng.choice(negative, size=len(negative), replace=True)
    combined = np.concatenate([sampled_positive, sampled_negative])
    rng.shuffle(combined)
    return combined


def bootstrap_intervals(
    y_true: np.ndarray,
    scores: np.ndarray,
    capacity_fractions: list[float],
    repetitions: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {"roc_auc": [], "average_precision": [], "brier_score": []}
    for fraction in capacity_fractions:
        values[f"precision_at_{fraction:g}"] = []
        values[f"capture_at_{fraction:g}"] = []
        values[f"lift_at_{fraction:g}"] = []
    for _ in range(repetitions):
        indices = stratified_bootstrap_indices(y_true, rng)
        sample_y = y_true[indices]
        sample_scores = scores[indices]
        values["roc_auc"].append(float(roc_auc_score(sample_y, sample_scores)))
        values["average_precision"].append(float(average_precision_score(sample_y, sample_scores)))
        values["brier_score"].append(float(brier_score_loss(sample_y, sample_scores)))
        for row in capacity_curve(sample_y, sample_scores, capacity_fractions):
            suffix = f"{float(row['fraction']):g}"
            values[f"precision_at_{suffix}"].append(float(row["precision"]))
            values[f"capture_at_{suffix}"].append(float(row["positive_capture"]))
            values[f"lift_at_{suffix}"].append(float(row["lift_vs_random"]))
    return {
        metric: [float(value) for value in np.quantile(metric_values, [0.025, 0.975])]
        for metric, metric_values in values.items()
    }


def fit_and_score(
    model_name: str,
    split: SplitData,
    seed: int,
    capacity_fractions: list[float],
) -> tuple[Pipeline, np.ndarray, dict[str, Any]]:
    model = build_model(model_name, split.train_x, split.train_y, seed)
    model.fit(split.train_x, split.train_y)
    scores = model.predict_proba(split.test_x)[:, 1]
    return model, scores, evaluate_scores(split.test_y, scores, capacity_fractions)


def flatten_model_metrics(model_name: str, stage: str, split: SplitData, metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": stage,
        "model": model_name,
        "train_years": ",".join(str(year) for year in split.train_years),
        "test_year": split.test_year,
        "train_rows": len(split.train_x),
        "test_rows": len(split.test_x),
        "test_prevalence": float(split.test_y.mean()),
        **{key: value for key, value in metrics.items() if key != "capacity"},
    }


def writable_copy(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.columns:
        if pd.api.types.is_numeric_dtype(result[column]) or pd.api.types.is_bool_dtype(result[column]):
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
        else:
            result[column] = result[column].astype(object)
    return result


def apply_missingness(
    frame: pd.DataFrame,
    fraction: float,
    mechanism: str,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stressed = writable_copy(frame)
    if mechanism == "mcar":
        mask = rng.random(stressed.shape) < fraction
        for index, column in enumerate(stressed.columns):
            stressed.loc[mask[:, index], column] = np.nan
    elif mechanism == "block":
        count = max(1, int(round(len(stressed.columns) * fraction)))
        columns = rng.choice(stressed.columns.to_numpy(), size=count, replace=False)
        stressed.loc[:, columns] = np.nan
    elif mechanism == "targeted":
        lookup = {canonical(column): column for column in stressed.columns}
        targets = [lookup[item] for item in TARGETED_MISSING_CANONICALS if item in lookup]
        if not targets:
            targets = list(stressed.columns[: min(3, len(stressed.columns))])
        for column in targets:
            mask = rng.random(len(stressed)) < fraction
            stressed.loc[mask, column] = np.nan
    else:
        raise ValueError(mechanism)
    return stressed


def apply_noise(
    train: pd.DataFrame,
    test: pd.DataFrame,
    level: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stressed = test.copy()
    numeric = train.select_dtypes(include=["number", "bool"]).columns
    categorical = [column for column in train.columns if column not in numeric]
    for column in numeric:
        train_values = pd.to_numeric(train[column], errors="coerce").astype(float)
        test_values = pd.to_numeric(stressed[column], errors="coerce").astype(float)
        scale = float(train_values.std(ddof=0))
        if scale > 0:
            stressed[column] = test_values + rng.normal(0.0, level * scale, len(stressed))
    for column in categorical:
        values = train[column].dropna().to_numpy()
        if not len(values):
            continue
        mask = rng.random(len(stressed)) < level
        replacement = rng.choice(values, size=int(mask.sum()), replace=True)
        stressed.loc[mask, column] = replacement
    return stressed


def apply_numeric_shift(
    train: pd.DataFrame,
    test: pd.DataFrame,
    standard_deviations: float,
) -> pd.DataFrame:
    stressed = test.copy()
    numeric = train.select_dtypes(include=["number", "bool"]).columns
    for column in numeric:
        train_values = pd.to_numeric(train[column], errors="coerce").astype(float)
        test_values = pd.to_numeric(stressed[column], errors="coerce").astype(float)
        scale = float(train_values.std(ddof=0))
        stressed[column] = test_values + standard_deviations * scale
    return stressed


def prevalence_sample(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_prevalence: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(y_true == 1)
    negative = np.flatnonzero(y_true == 0)
    current = float(y_true.mean())
    if target_prevalence < current:
        desired_positive = max(1, int(round(len(negative) * target_prevalence / (1 - target_prevalence))))
        selected_positive = rng.choice(positive, size=min(desired_positive, len(positive)), replace=False)
        selected = np.concatenate([selected_positive, negative])
    else:
        desired_negative = max(1, int(round(len(positive) * (1 - target_prevalence) / target_prevalence)))
        selected_negative = rng.choice(negative, size=min(desired_negative, len(negative)), replace=False)
        selected = np.concatenate([positive, selected_negative])
    rng.shuffle(selected)
    return y_true[selected], scores[selected]


def economic_sensitivity(
    y_true: np.ndarray,
    scores: np.ndarray,
    fractions: list[float],
    review_costs: list[float],
    recovery_rates: list[float],
    correlations: list[float],
    seed: int,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped))
    standardized = (logit - logit.mean()) / max(logit.std(ddof=0), 1e-9)
    base_amount = np.exp(rng.normal(np.log(8000), 0.8, len(scores)))
    rows: list[dict[str, Any]] = []
    for correlation in correlations:
        amount = np.clip(base_amount * np.exp(correlation * standardized), 500, 100000)
        for recovery_rate in recovery_rates:
            for review_cost in review_costs:
                expected_net = scores * amount * recovery_rate - review_cost
                for fraction in fractions:
                    capacity = max(1, int(round(len(scores) * fraction)))
                    probability_selected = np.argsort(-scores, kind="stable")[:capacity]
                    eligible = np.flatnonzero(expected_net > 0)
                    ranked = eligible[np.argsort(-expected_net[eligible], kind="stable")]
                    value_selected = ranked[:capacity]
                    for strategy, selected in (
                        ("probability_ranking", probability_selected),
                        ("expected_value_ranking", value_selected),
                    ):
                        selected_labels = y_true[selected]
                        realized = float((amount[selected] * selected_labels * recovery_rate).sum())
                        spend = float(len(selected) * review_cost)
                        rows.append(
                            {
                                "amount_risk_correlation": correlation,
                                "recovery_rate": recovery_rate,
                                "review_cost": review_cost,
                                "fraction": fraction,
                                "strategy": strategy,
                                "selected": int(len(selected)),
                                "frauds_found": int(selected_labels.sum()),
                                "precision": float(selected_labels.mean()) if len(selected) else 0.0,
                                "realized_recovery": realized,
                                "review_spend": spend,
                                "semi_synthetic_net_value": realized - spend,
                            }
                        )
    return rows


def subgroup_rows(
    frame: pd.DataFrame,
    y_true: np.ndarray,
    scores: np.ndarray,
    selection_fraction: float = 0.10,
) -> list[dict[str, Any]]:
    lookup = {canonical(column): column for column in frame.columns}
    candidates = ("sex", "accidentarea", "agenttype", "fault", "basepolicy")
    capacity = max(1, int(round(len(y_true) * selection_fraction)))
    selected = np.zeros(len(y_true), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:capacity]] = True
    rows: list[dict[str, Any]] = []
    for canonical_name in candidates:
        column = lookup.get(canonical_name)
        if column is None:
            continue
        groups = frame[column].astype("string").fillna("<missing>")
        for value in sorted(groups.unique().tolist()):
            mask = groups.eq(value).to_numpy()
            group_y = y_true[mask]
            group_selected = selected[mask]
            positives = int(group_y.sum())
            negatives = int((group_y == 0).sum())
            selected_count = int(group_selected.sum())
            true_positive = int(((group_y == 1) & group_selected).sum())
            false_positive = int(((group_y == 0) & group_selected).sum())
            rows.append(
                {
                    "attribute": column,
                    "group": str(value),
                    "rows": int(mask.sum()),
                    "positives": positives,
                    "negatives": negatives,
                    "suppressed_for_small_counts": positives < 10 or negatives < 30,
                    "prevalence": float(group_y.mean()) if len(group_y) else None,
                    "selection_rate": float(selected_count / max(int(mask.sum()), 1)),
                    "selected_precision": float(true_positive / selected_count)
                    if selected_count
                    else None,
                    "true_positive_rate": float(true_positive / positives) if positives else None,
                    "false_positive_rate": float(false_positive / negatives) if negatives else None,
                }
            )
    return rows


def render_figures(
    output_dir: Path,
    y_true: np.ndarray,
    score_map: dict[str, np.ndarray],
    capacity_fractions: list[float],
    primary_model: str,
    missingness: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(figsize=(6.4, 4.8))
    for name, scores in score_map.items():
        false_positive, true_positive, _ = roc_curve(y_true, scores)
        plt.plot(false_positive, true_positive, label=f"{name} ({roc_auc_score(y_true, scores):.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="random")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Confirmation-year ROC curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    figure.savefig(figures / "confirmation_roc.pdf", bbox_inches="tight")
    figure.savefig(figures / "confirmation_roc.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure = plt.figure(figsize=(6.4, 4.8))
    prevalence = float(y_true.mean())
    for name, scores in score_map.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        plt.plot(recall, precision, label=f"{name} ({average_precision_score(y_true, scores):.3f})")
    plt.axhline(prevalence, linestyle="--", label=f"prevalence ({prevalence:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Confirmation-year precision-recall curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    figure.savefig(figures / "confirmation_pr.pdf", bbox_inches="tight")
    figure.savefig(figures / "confirmation_pr.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    figure = plt.figure(figsize=(6.4, 4.8))
    for name, scores in score_map.items():
        curve = capacity_curve(y_true, scores, capacity_fractions)
        plt.plot(
            [float(row["fraction"]) for row in curve],
            [float(row["lift_vs_random"]) for row in curve],
            marker="o",
            label=name,
        )
    plt.axhline(1.0, linestyle="--")
    plt.xlabel("Reviewed fraction")
    plt.ylabel("Lift versus random")
    plt.title("Investigation budget curve")
    plt.legend(fontsize=8)
    plt.tight_layout()
    figure.savefig(figures / "capacity_lift.pdf", bbox_inches="tight")
    figure.savefig(figures / "capacity_lift.png", dpi=300, bbox_inches="tight")
    plt.close(figure)

    selected_missing = missingness.loc[
        (missingness["model"] == primary_model) & (missingness["mechanism"] == "mcar")
    ].sort_values("missing_fraction")
    if not selected_missing.empty:
        figure = plt.figure(figsize=(6.4, 4.8))
        plt.plot(selected_missing["missing_fraction"], selected_missing["roc_auc"], marker="o")
        plt.xlabel("Missing cell fraction")
        plt.ylabel("ROC-AUC")
        plt.title(f"MCAR stress: {primary_model}")
        plt.tight_layout()
        figure.savefig(figures / "missingness_robustness.pdf", bbox_inches="tight")
        figure.savefig(figures / "missingness_robustness.png", dpi=300, bbox_inches="tight")
        plt.close(figure)


def run_experiments(
    output_dir: Path,
    config_path: Path,
    manifest_path: Path,
    requirements_path: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(config_path)
    capacity_fractions = [float(value) for value in protocol["capacity_fractions"]]
    seed = int(protocol["random_seed"])

    fraud_path, provenance = resolve_dataset(None, output_dir / "cache" / "fraud_oracle")
    frame, target_column, year_column = load_and_validate(fraud_path)
    manifest_check = validate_dataset_manifest(
        manifest_path, fraud_path, frame, target_column, year_column
    )
    manifest_frame = feature_manifest(frame, target_column, year_column)
    manifest_frame.to_csv(tables_dir / "feature_availability_manifest.csv", index=False)

    policy_overlap = 0
    policy_column = next((column for column in frame.columns if canonical(column) == "policynumber"), None)
    if policy_column is not None:
        early = set(frame.loc[frame[year_column] < protocol["confirmation_year"], policy_column])
        future = set(frame.loc[frame[year_column] == protocol["confirmation_year"], policy_column])
        policy_overlap = len(early & future)
        if policy_overlap:
            raise RuntimeError(f"PolicyNumber overlap across confirmation split: {policy_overlap}")

    primary_feature_config = protocol["feature_sets"][protocol["primary_feature_set"]]
    primary_columns = feature_columns(
        frame,
        target_column,
        year_column,
        primary_feature_config["exclude_canonical"],
    )
    selection_split = make_split(
        frame,
        target_column,
        year_column,
        primary_columns,
        int(protocol["selection_year"]),
    )
    confirmation_split = make_split(
        frame,
        target_column,
        year_column,
        primary_columns,
        int(protocol["confirmation_year"]),
    )

    selection_rows: list[dict[str, Any]] = []
    selection_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        _, _, metrics = fit_and_score(model_name, selection_split, seed, capacity_fractions)
        selection_metrics[model_name] = metrics
        selection_rows.append(flatten_model_metrics(model_name, "selection", selection_split, metrics))
    selection_rows.sort(
        key=lambda row: (row[protocol["selection_metric"]], row["roc_auc"], row["model"]),
        reverse=True,
    )
    primary_model = str(selection_rows[0]["model"])
    pd.DataFrame(selection_rows).to_csv(tables_dir / "model_selection.csv", index=False)

    confirmation_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    score_map: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Pipeline] = {}
    confirmation_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        model, scores, metrics = fit_and_score(
            model_name, confirmation_split, seed, capacity_fractions
        )
        fitted_models[model_name] = model
        score_map[model_name] = scores
        confirmation_metrics[model_name] = metrics
        row = flatten_model_metrics(model_name, "confirmation", confirmation_split, metrics)
        row["preselected_primary"] = model_name == primary_model
        confirmation_rows.append(row)
        for capacity in metrics["capacity"]:
            capacity_rows.append(
                {
                    "model": model_name,
                    "preselected_primary": model_name == primary_model,
                    **capacity,
                }
            )
    confirmation_frame = pd.DataFrame(confirmation_rows)
    confirmation_frame.to_csv(tables_dir / "confirmation_metrics.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(tables_dir / "confirmation_capacity.csv", index=False)

    primary_scores = score_map[primary_model]
    primary_intervals = bootstrap_intervals(
        confirmation_split.test_y,
        primary_scores,
        capacity_fractions,
        int(protocol["bootstrap_repetitions"]),
        int(protocol["bootstrap_seed"]),
    )

    feature_ablation_rows: list[dict[str, Any]] = []
    for feature_set_name, feature_config in protocol["feature_sets"].items():
        columns = feature_columns(
            frame,
            target_column,
            year_column,
            feature_config["exclude_canonical"],
        )
        split = make_split(
            frame,
            target_column,
            year_column,
            columns,
            int(protocol["confirmation_year"]),
        )
        _, _, metrics = fit_and_score(primary_model, split, seed, capacity_fractions)
        top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
        feature_ablation_rows.append(
            {
                "feature_set": feature_set_name,
                "feature_count": len(columns),
                "model": primary_model,
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "brier_score": metrics["brier_score"],
                "top_10_precision": top_ten["precision"],
                "top_10_capture": top_ten["positive_capture"],
                "top_10_lift": top_ten["lift_vs_random"],
            }
        )
    pd.DataFrame(feature_ablation_rows).to_csv(tables_dir / "feature_set_ablation.csv", index=False)

    seed_rows: list[dict[str, Any]] = []
    for training_seed in protocol["training_seeds"]:
        _, scores, metrics = fit_and_score(
            primary_model, confirmation_split, int(training_seed), capacity_fractions
        )
        top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
        seed_rows.append(
            {
                "model": primary_model,
                "seed": int(training_seed),
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "top_10_lift": top_ten["lift_vs_random"],
            }
        )
    pd.DataFrame(seed_rows).to_csv(tables_dir / "seed_stability.csv", index=False)

    primary_pipeline = fitted_models[primary_model]
    stress = protocol["stress_tests"]
    missing_rows: list[dict[str, Any]] = []
    for mechanism in stress["missing_mechanisms"]:
        for fraction in [0.0, *stress["missing_fractions"]]:
            repeats = [seed] if fraction == 0 else protocol["training_seeds"]
            for repeat_seed in repeats:
                stressed = (
                    confirmation_split.test_x
                    if fraction == 0
                    else apply_missingness(
                        confirmation_split.test_x,
                        float(fraction),
                        str(mechanism),
                        int(repeat_seed),
                    )
                )
                scores = primary_pipeline.predict_proba(stressed)[:, 1]
                metrics = evaluate_scores(
                    confirmation_split.test_y, scores, capacity_fractions
                )
                top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
                missing_rows.append(
                    {
                        "model": primary_model,
                        "mechanism": mechanism,
                        "missing_fraction": float(fraction),
                        "seed": int(repeat_seed),
                        "roc_auc": metrics["roc_auc"],
                        "average_precision": metrics["average_precision"],
                        "brier_score": metrics["brier_score"],
                        "top_10_lift": top_ten["lift_vs_random"],
                    }
                )
    missing_frame = pd.DataFrame(missing_rows)
    missing_frame.to_csv(tables_dir / "missingness_stress.csv", index=False)

    noise_rows: list[dict[str, Any]] = []
    for level in [0.0, *stress["noise_levels"]]:
        repeats = [seed] if level == 0 else protocol["training_seeds"]
        for repeat_seed in repeats:
            stressed = (
                confirmation_split.test_x
                if level == 0
                else apply_noise(
                    confirmation_split.train_x,
                    confirmation_split.test_x,
                    float(level),
                    int(repeat_seed),
                )
            )
            scores = primary_pipeline.predict_proba(stressed)[:, 1]
            metrics = evaluate_scores(confirmation_split.test_y, scores, capacity_fractions)
            top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
            noise_rows.append(
                {
                    "model": primary_model,
                    "noise_level": float(level),
                    "seed": int(repeat_seed),
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "top_10_lift": top_ten["lift_vs_random"],
                }
            )
    pd.DataFrame(noise_rows).to_csv(tables_dir / "noise_stress.csv", index=False)

    feature_shift_rows: list[dict[str, Any]] = []
    for shift in [0.0, *stress["numeric_shift_standard_deviations"]]:
        stressed = (
            confirmation_split.test_x
            if shift == 0
            else apply_numeric_shift(
                confirmation_split.train_x,
                confirmation_split.test_x,
                float(shift),
            )
        )
        scores = primary_pipeline.predict_proba(stressed)[:, 1]
        metrics = evaluate_scores(confirmation_split.test_y, scores, capacity_fractions)
        feature_shift_rows.append(
            {
                "model": primary_model,
                "numeric_shift_sd": float(shift),
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "brier_score": metrics["brier_score"],
                "score_psi_vs_unshifted": population_stability_index(primary_scores, scores)["psi"],
            }
        )
    pd.DataFrame(feature_shift_rows).to_csv(tables_dir / "feature_shift_stress.csv", index=False)

    class_drift_rows: list[dict[str, Any]] = []
    for target_prevalence in stress["target_prevalences"]:
        for repeat_seed in protocol["training_seeds"]:
            sampled_y, sampled_scores = prevalence_sample(
                confirmation_split.test_y,
                primary_scores,
                float(target_prevalence),
                int(repeat_seed),
            )
            metrics = evaluate_scores(sampled_y, sampled_scores, capacity_fractions)
            top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
            class_drift_rows.append(
                {
                    "model": primary_model,
                    "target_prevalence": float(target_prevalence),
                    "realized_prevalence": float(sampled_y.mean()),
                    "seed": int(repeat_seed),
                    "rows": len(sampled_y),
                    "roc_auc": metrics["roc_auc"],
                    "average_precision": metrics["average_precision"],
                    "brier_score": metrics["brier_score"],
                    "top_10_lift": top_ten["lift_vs_random"],
                }
            )
    pd.DataFrame(class_drift_rows).to_csv(tables_dir / "class_drift_stress.csv", index=False)

    economic = protocol["economic_sensitivity"]
    economic_rows = economic_sensitivity(
        confirmation_split.test_y,
        primary_scores,
        capacity_fractions,
        [float(value) for value in economic["review_costs"]],
        [float(value) for value in economic["recovery_rates"]],
        [float(value) for value in economic["amount_risk_correlations"]],
        int(economic["amount_seed"]),
    )
    pd.DataFrame(economic_rows).to_csv(tables_dir / "semi_synthetic_economics.csv", index=False)

    subgroup = subgroup_rows(
        confirmation_split.test_frame,
        confirmation_split.test_y,
        primary_scores,
    )
    pd.DataFrame(subgroup).to_csv(tables_dir / "subgroup_diagnostics.csv", index=False)

    coil_train_x, coil_train_y, coil_test_x, coil_test_y, coil_provenance = resolve_coil_dataset(
        output_dir / "cache" / "coil_2000"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_coil = manifest["datasets"]["coil_2000"]
    if coil_provenance["archive_sha256"] != expected_coil["archive_sha256"]:
        raise RuntimeError("COIL archive checksum differs from paper data manifest")
    coil_rows: list[dict[str, Any]] = []
    for model_name in protocol["models"]:
        coil_split = SplitData(
            train_x=coil_train_x,
            train_y=coil_train_y,
            test_x=coil_test_x,
            test_y=coil_test_y,
            test_frame=coil_test_x,
            train_years=[],
            test_year=2000,
        )
        _, _, metrics = fit_and_score(model_name, coil_split, seed, capacity_fractions)
        top_ten = next(row for row in metrics["capacity"] if row["fraction"] == 0.10)
        top_twenty = next(row for row in metrics["capacity"] if row["fraction"] == 0.20)
        coil_rows.append(
            {
                "model": model_name,
                "fraud_selected_primary": model_name == primary_model,
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "brier_score": metrics["brier_score"],
                "top_10_found": top_ten["positives_found"],
                "top_10_lift": top_ten["lift_vs_random"],
                "top_20_found": top_twenty["positives_found"],
                "top_20_lift": top_twenty["lift_vs_random"],
            }
        )
    pd.DataFrame(coil_rows).to_csv(tables_dir / "coil_cross_task.csv", index=False)

    predictions = pd.DataFrame(
        {
            "source_row": confirmation_split.test_frame.index,
            "year": confirmation_split.test_year,
            "target": confirmation_split.test_y,
            **{f"{name}_score": scores for name, scores in score_map.items()},
        }
    )
    predictions.to_csv(output_dir / "confirmation_predictions.csv", index=False)

    render_figures(
        output_dir,
        confirmation_split.test_y,
        score_map,
        capacity_fractions,
        primary_model,
        missing_frame,
    )

    run_manifest = {
        "experiment_id": protocol["experiment_id"],
        "protocol_status": protocol["protocol_status"],
        "generated_at": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config_sha256": file_sha256(config_path),
        "data_manifest_sha256": file_sha256(manifest_path),
        "requirements_sha256": file_sha256(requirements_path),
        "fraud_dataset_sha256": manifest_check["sha256"],
        "coil_archive_sha256": coil_provenance["archive_sha256"],
        "policy_overlap_across_confirmation_split": policy_overlap,
        "primary_feature_set": protocol["primary_feature_set"],
        "primary_feature_count": len(primary_columns),
        "primary_model_selected_on_1995": primary_model,
        "confirmation_year": int(protocol["confirmation_year"]),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(clean_json(run_manifest), indent=2, sort_keys=True), encoding="utf-8"
    )

    results = {
        "run_manifest": run_manifest,
        "provenance": provenance.__dict__,
        "selection": {
            "year": selection_split.test_year,
            "metric": protocol["selection_metric"],
            "primary_model": primary_model,
            "models": selection_metrics,
        },
        "confirmation": {
            "year": confirmation_split.test_year,
            "primary_model": primary_model,
            "models": confirmation_metrics,
            "primary_bootstrap_95_ci": primary_intervals,
        },
        "evidence_boundaries": {
            "real_data_supports": "predictive ranking and fixed-capacity investigation yield",
            "economic_results": "semi-synthetic sensitivity analysis only",
            "coil_2000": "cross-task insurance ranking, not fraud validation",
            "subgroups": "descriptive diagnostics, not fairness certification",
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(clean_json(results), indent=2, sort_keys=True), encoding="utf-8"
    )

    primary_confirmation = confirmation_metrics[primary_model]
    top_ten = next(
        row for row in primary_confirmation["capacity"] if row["fraction"] == 0.10
    )
    summary = [
        "# ClaimForge paper experiment summary",
        "",
        f"- Protocol: `{protocol['experiment_id']}` ({protocol['protocol_status']})",
        f"- Model selected using 1994→1995 average precision: **{primary_model}**",
        f"- Untouched confirmation: train 1994–1995, test 1996",
        f"- Confirmation ROC-AUC: **{primary_confirmation['roc_auc']:.4f}**",
        f"- Confirmation average precision: **{primary_confirmation['average_precision']:.4f}**",
        f"- Top-10% positives found: **{top_ten['positives_found']}**",
        f"- Top-10% lift: **{top_ten['lift_vs_random']:.3f}×**",
        "",
        "Economic outputs are semi-synthetic sensitivity results and are not realized carrier value.",
        "COIL 2000 is a cross-task ranking benchmark and is not external fraud validation.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return clean_json(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ClaimForge paper experiment protocol.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper"))
    parser.add_argument("--config", type=Path, default=Path("paper/configs/core.yaml"))
    parser.add_argument("--data-manifest", type=Path, default=Path("paper/data_manifest.json"))
    parser.add_argument(
        "--requirements", type=Path, default=Path("paper/requirements-paper.txt")
    )
    arguments = parser.parse_args()
    results = run_experiments(
        arguments.output_dir,
        arguments.config,
        arguments.data_manifest,
        arguments.requirements,
    )
    primary = results["confirmation"]["primary_model"]
    metrics = results["confirmation"]["models"][primary]
    print(f"primary_model={primary}")
    print(f"confirmation_roc_auc={metrics['roc_auc']:.6f}")
    print(f"confirmation_average_precision={metrics['average_precision']:.6f}")
    print(f"results={arguments.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
