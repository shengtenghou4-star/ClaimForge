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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from claimforge.validation import (
    calibration_table,
    capacity_curve,
    expected_calibration_error,
    population_stability_index,
    subgroup_diagnostics,
    summarize_stability,
)
from run_external_benchmark import (
    bootstrap_interval,
    build_models,
    build_preprocessor,
    load_and_validate,
    resolve_dataset,
    sha256_file,
)

RANDOM_SEED = 42
CAPACITY_FRACTIONS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
STABILITY_SEEDS = (11, 23, 42, 71, 101)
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


def missingness_stress(latest: dict[str, Any]) -> list[dict[str, float]]:
    model = latest["fitted_models"]["extra_trees"]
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


def fraud_subgroups(latest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    frame = latest["test_frame"]
    scores = latest["score_map"]["extra_trees"]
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
        f"- Five-seed AUC range: **{motor['robustness']['seed_stability']['roc_auc']['min']:.3f}–{motor['robustness']['seed_stability']['roc_auc']['max']:.3f}**",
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


def run_suite(output_dir: Path, bootstrap_repetitions: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    motor_path, motor_provenance = resolve_dataset(None, output_dir / "cache" / "fraud_oracle")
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
    coil_results, coil_predictions = run_coil_benchmark(
        output_dir / "cache" / "coil_2000",
        bootstrap_repetitions,
    )
    coil_predictions.to_csv(output_dir / "coil_holdout_predictions.csv", index=False)
    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "validation_version": "2.0",
        "motor_claims": {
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
        },
        "coil_2000": coil_results,
        "method": {
            "bootstrap_repetitions": bootstrap_repetitions,
            "capacity_fractions": list(CAPACITY_FRACTIONS),
            "random_seed": RANDOM_SEED,
            "test_set_tuning": False,
            "resampling": False,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run expanded ClaimForge external validation.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/validation_suite"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=200)
    arguments = parser.parse_args()
    results = run_suite(arguments.output_dir, arguments.bootstrap_repetitions)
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
