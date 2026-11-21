from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

FIGSHARE_ARTICLE_ID = 24994233
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
EXPECTED_ROWS = 15_420
EXPECTED_COLUMNS = 33
EXPECTED_FRAUD_ROWS = 923
EXPECTED_SHA256 = "8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baebb5ccfa9a6"
EXPECTED_MD5 = "b8e601d515792e8fa1b8780b932ce433"
PINNED_DOI = "10.6084/m9.figshare.24994233.v1"
PINNED_ARTICLE_URL = "https://figshare.com/articles/dataset/fraud_oracle_csv/24994233"
PINNED_DOWNLOAD_URL = "https://ndownloader.figshare.com/files/44033394"
RANDOM_SEED = 42

# Accident and claim month, week-of-month and weekday. In this file fraud labels arrive in
# contiguous multi-month blocks that move from year to year, so these fields describe when
# labels were recorded rather than which claims are fraudulent. See docs/VALIDATION_SUITE.md.
CALENDAR_POSITION_FIELDS = (
    "Month",
    "WeekOfMonth",
    "DayOfWeek",
    "DayOfWeekClaimed",
    "MonthClaimed",
    "WeekOfMonthClaimed",
)
CHAMPION_MODEL = "gradient_boosting_no_calendar"
CHAMPION_SELECTION = (
    "Specification chosen on 1994-1995 chronological development folds and frozen before "
    "the 1996 holdout was scored."
)


@dataclass(frozen=True)
class DatasetProvenance:
    article_id: int
    article_url: str
    api_url: str
    doi: str
    title: str
    license_name: str
    file_name: str
    download_url: str
    declared_md5: str | None
    sha256: str


def request_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ClaimForge external benchmark/1.0"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        return json.load(response)


def download_file(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ClaimForge external benchmark/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        destination.write_bytes(response.read())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_local_dataset(dataset_path: Path) -> tuple[Path, DatasetProvenance]:
    """Use a local copy without network access; accept it only if the checksum matches."""
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    digest = sha256_file(dataset_path)
    if digest != EXPECTED_SHA256:
        raise ValueError(
            f"{dataset_path} has SHA-256 {digest}, expected {EXPECTED_SHA256}. "
            "Different line endings or a trailing newline change the digest."
        )
    provenance = DatasetProvenance(
        article_id=FIGSHARE_ARTICLE_ID,
        article_url=PINNED_ARTICLE_URL,
        api_url=FIGSHARE_API_URL,
        doi=PINNED_DOI,
        title="fraud_oracle.csv",
        license_name="CC BY 4.0",
        file_name=dataset_path.name,
        download_url=PINNED_DOWNLOAD_URL,
        declared_md5=EXPECTED_MD5,
        sha256=digest,
    )
    return dataset_path, provenance


def resolve_dataset(dataset_path: Path | None, cache_dir: Path) -> tuple[Path, DatasetProvenance]:
    if dataset_path is not None:
        return resolve_local_dataset(dataset_path)
    metadata = request_json(FIGSHARE_API_URL)
    files = metadata.get("files") or []
    candidates = [item for item in files if str(item.get("name", "")).lower().endswith(".csv")]
    if not candidates:
        raise RuntimeError("Figshare article does not expose a CSV file")
    selected = candidates[0]
    cache_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = cache_dir / str(selected["name"])
    download_file(str(selected["download_url"]), resolved_path)

    provenance = DatasetProvenance(
        article_id=FIGSHARE_ARTICLE_ID,
        article_url=str(metadata.get("url_public_html") or f"https://figshare.com/articles/dataset/{FIGSHARE_ARTICLE_ID}"),
        api_url=FIGSHARE_API_URL,
        doi=str(metadata.get("doi") or PINNED_DOI),
        title=str(metadata.get("title") or "fraud_oracle.csv"),
        license_name=str((metadata.get("license") or {}).get("name") or "CC BY 4.0"),
        file_name=resolved_path.name,
        download_url=str(selected["download_url"]),
        declared_md5=selected.get("computed_md5") or selected.get("md5"),
        sha256=sha256_file(resolved_path),
    )
    return resolved_path, provenance


def load_and_validate(path: Path) -> tuple[pd.DataFrame, str, str]:
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    unnamed = [column for column in frame.columns if column.lower().startswith("unnamed:")]
    if unnamed:
        frame = frame.drop(columns=unnamed)

    target_candidates = {
        "fraudfound_p",
        "fraudfound",
        "fraud",
        "isfraud",
        "fraud_indicator",
    }
    target_column = next(
        (column for column in frame.columns if column.lower().replace(" ", "_") in target_candidates),
        None,
    )
    if target_column is None:
        raise ValueError(f"No supported fraud target found. Columns: {list(frame.columns)}")

    year_column = next((column for column in frame.columns if column.lower() == "year"), None)
    if year_column is None:
        raise ValueError("The benchmark requires the historical Year field for a temporal holdout")

    target = frame[target_column]
    if not pd.api.types.is_numeric_dtype(target):
        normalized = target.astype(str).str.strip().str.lower()
        mapping = {
            "1": 1,
            "yes": 1,
            "true": 1,
            "fraud": 1,
            "fraudulent": 1,
            "0": 0,
            "no": 0,
            "false": 0,
            "legitimate": 0,
            "genuine": 0,
        }
        converted = normalized.map(mapping)
        if converted.isna().any():
            raise ValueError(f"Unsupported target values: {sorted(normalized.unique())}")
        frame[target_column] = converted.astype(int)
    else:
        frame[target_column] = pd.to_numeric(target, errors="raise").astype(int)

    frame[year_column] = pd.to_numeric(frame[year_column], errors="raise").astype(int)
    row_count, column_count = frame.shape
    positive_count = int(frame[target_column].sum())
    if row_count != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, received {row_count:,}")
    if column_count != EXPECTED_COLUMNS:
        raise ValueError(f"Expected {EXPECTED_COLUMNS} columns, received {column_count}")
    if positive_count != EXPECTED_FRAUD_ROWS:
        raise ValueError(f"Expected {EXPECTED_FRAUD_ROWS} fraud rows, received {positive_count}")
    if set(frame[target_column].unique()) != {0, 1}:
        raise ValueError("Fraud target must contain both binary classes")
    return frame, target_column, year_column


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in frame.columns if column not in numeric_columns]
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=3,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        sparse_threshold=1.0,
    )


def is_calendar_position_field(column: str) -> bool:
    return column.lower() in {name.lower() for name in CALENDAR_POSITION_FIELDS}


def build_gradient_boosting(frame: pd.DataFrame, keep_calendar: bool = False) -> Pipeline:
    """Gradient boosting on native categoricals; calendar-position fields are dropped by default.

    The pipeline accepts the same raw feature frame as the other models and removes the
    calendar fields itself, so callers cannot leak them in by accident. Missing cells are
    passed through to the learner, which handles them natively.
    """
    columns = [
        column
        for column in frame.columns
        if keep_calendar or not is_calendar_position_field(column)
    ]
    numeric_columns = frame[columns].select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in columns if column not in numeric_columns]
    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                categorical_columns,
            ),
            ("numeric", "passthrough", numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.02,
                    max_iter=300,
                    max_depth=3,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    categorical_features=list(range(len(categorical_columns))),
                    early_stopping=False,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def build_models(frame: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "balanced_logistic": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(frame)),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2_000,
                        random_state=RANDOM_SEED,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            steps=[
                ("preprocess", build_preprocessor(frame)),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        CHAMPION_MODEL: build_gradient_boosting(frame),
    }


def bootstrap_interval(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric: str,
    repetitions: int,
) -> list[float]:
    random = np.random.default_rng(RANDOM_SEED)
    values: list[float] = []
    for _ in range(repetitions):
        indices = random.integers(0, len(y_true), len(y_true))
        sampled_y = y_true[indices]
        if np.unique(sampled_y).size < 2:
            continue
        sampled_scores = scores[indices]
        if metric == "roc_auc":
            value = roc_auc_score(sampled_y, sampled_scores)
        elif metric == "average_precision":
            value = average_precision_score(sampled_y, sampled_scores)
        else:
            raise ValueError(metric)
        values.append(float(value))
    if not values:
        return [math.nan, math.nan]
    lower, upper = np.percentile(values, [2.5, 97.5])
    return [float(lower), float(upper)]


def capacity_metrics(y_true: np.ndarray, scores: np.ndarray, fraction: float) -> dict[str, float | int]:
    capacity = max(1, int(round(len(y_true) * fraction)))
    selected = np.argsort(-scores, kind="stable")[:capacity]
    selected_y = y_true[selected]
    prevalence = float(y_true.mean())
    precision = float(selected_y.mean())
    capture = float(selected_y.sum() / y_true.sum())
    return {
        "fraction": fraction,
        "capacity": capacity,
        "fraud_found": int(selected_y.sum()),
        "precision": precision,
        "fraud_capture": capture,
        "lift_vs_random": float(precision / prevalence),
    }


def evaluate_model(
    model: Pipeline,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    test_y: np.ndarray,
    bootstrap_repetitions: int,
) -> tuple[dict[str, Any], np.ndarray]:
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, 1]
    labels = (scores >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(test_y, scores))
    average_precision = float(average_precision_score(test_y, scores))
    results = {
        "roc_auc": roc_auc,
        "roc_auc_95_ci": bootstrap_interval(test_y, scores, "roc_auc", bootstrap_repetitions),
        "average_precision": average_precision,
        "average_precision_95_ci": bootstrap_interval(
            test_y,
            scores,
            "average_precision",
            bootstrap_repetitions,
        ),
        "brier_score": float(brier_score_loss(test_y, scores)),
        "threshold_0_5": {
            "precision": float(precision_score(test_y, labels, zero_division=0)),
            "recall": float(recall_score(test_y, labels, zero_division=0)),
            "f1": float(f1_score(test_y, labels, zero_division=0)),
        },
        "capacity_metrics": [
            capacity_metrics(test_y, scores, fraction)
            for fraction in (0.05, 0.10, 0.20)
        ],
    }
    return results, scores


def render_markdown(results: dict[str, Any]) -> str:
    provenance = results["provenance"]
    split = results["split"]
    lines = [
        "# External Motor-Claims Benchmark",
        "",
        "> This is a public historical benchmark, not a carrier pilot and not proof of current production lift.",
        "",
        "## Dataset and provenance",
        "",
        f"- Dataset: **{provenance['title']}**",
        f"- Figshare article: `{provenance['article_id']}`",
        f"- DOI: `{provenance['doi']}`",
        f"- Declared license: **{provenance['license_name']}**",
        f"- Downloaded file: `{provenance['file_name']}`",
        f"- SHA-256: `{provenance['sha256']}`",
        f"- Shape: **{results['dataset']['rows']:,} rows × {results['dataset']['columns']} columns**",
        f"- Fraud labels: **{results['dataset']['fraud_rows']:,} ({results['dataset']['fraud_rate']:.2%})**",
        "",
        "The public release is commonly described as the Angoss KnowledgeSEEKER `carclaims` / FraudOracle automobile-insurance dataset. It covers historical claims from 1994–1996. ClaimForge records the public release and checksum but does not represent it as freshly sourced carrier data.",
        "",
        "## Evaluation design",
        "",
        f"- Train: years {', '.join(str(year) for year in split['train_years'])} — {split['train_rows']:,} claims",
        f"- Test: year {split['test_year']} — {split['test_rows']:,} claims",
        "- `PolicyNumber` is removed as an identifier; `Year` is used only to define the holdout and is not a model feature.",
        "- Models and capacity cuts are fixed before viewing test labels; no resampling or test-set tuning is used.",
        "- The gradient-boosting model excludes the six calendar-position fields. Its specification was chosen on 1994–1995 chronological folds and frozen before 1996 was scored.",
        "- Confidence intervals use deterministic non-parametric bootstrap resampling.",
        "",
        "## Results",
        "",
        "| Model | ROC-AUC | 95% CI | PR-AUC | 95% CI | Brier | Top 10% precision | Top 10% fraud capture | Lift vs random |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, model in results["models"].items():
        top_ten = next(item for item in model["capacity_metrics"] if item["fraction"] == 0.10)
        lines.append(
            "| {name} | {auc:.3f} | {auc_low:.3f}–{auc_high:.3f} | {ap:.3f} | {ap_low:.3f}–{ap_high:.3f} | {brier:.3f} | {precision:.1%} | {capture:.1%} | {lift:.2f}× |".format(
                name=name.replace("_", " ").title(),
                auc=model["roc_auc"],
                auc_low=model["roc_auc_95_ci"][0],
                auc_high=model["roc_auc_95_ci"][1],
                ap=model["average_precision"],
                ap_low=model["average_precision_95_ci"][0],
                ap_high=model["average_precision_95_ci"][1],
                brier=model["brier_score"],
                precision=top_ten["precision"],
                capture=top_ten["fraud_capture"],
                lift=top_ten["lift_vs_random"],
            )
        )
    lines.extend(
        [
            "",
            "## What this does and does not establish",
            "",
            "This benchmark establishes that the ClaimForge evaluation discipline can ingest a separately published insurance dataset, preserve provenance, enforce a true future-year holdout, compare transparent and nonlinear baselines, report uncertainty, and evaluate a constrained review queue under class imbalance.",
            "",
            "It does **not** establish dollar value because the public file has no reliable claim-payment or recovery amount suitable for ClaimForge economics. It also does not remove selective-label bias, establish fairness, or demonstrate transfer to a modern carrier portfolio. Those require an approved carrier pilot with claim amounts, investigation costs, delayed outcomes, and governance review.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python scripts/run_external_benchmark.py --output-dir artifacts/external_benchmark",
            "```",
            "",
            f"Generated at `{results['generated_at']}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_benchmark(
    output_dir: Path,
    dataset_path: Path | None,
    bootstrap_repetitions: int,
    minimum_auc: float,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path, provenance = resolve_dataset(dataset_path, output_dir / "cache")
    frame, target_column, year_column = load_and_validate(resolved_path)

    latest_year = int(frame[year_column].max())
    train_mask = frame[year_column] < latest_year
    test_mask = frame[year_column] == latest_year
    train = frame.loc[train_mask].copy()
    test = frame.loc[test_mask].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test partition")

    feature_drop = [target_column, year_column]
    for candidate in frame.columns:
        if candidate.lower().replace("_", "") == "policynumber":
            feature_drop.append(candidate)
    feature_columns = [column for column in frame.columns if column not in set(feature_drop)]
    train_x = train[feature_columns]
    test_x = test[feature_columns]
    train_y = train[target_column].to_numpy(dtype=int)
    test_y = test[target_column].to_numpy(dtype=int)

    model_results: dict[str, Any] = {}
    predictions = pd.DataFrame(
        {
            "source_row": test.index,
            "year": test[year_column].to_numpy(),
            "fraud_label": test_y,
        }
    )
    for model_name, model in build_models(train_x).items():
        metrics, scores = evaluate_model(
            model,
            train_x,
            train_y,
            test_x,
            test_y,
            bootstrap_repetitions,
        )
        model_results[model_name] = metrics
        predictions[f"{model_name}_score"] = scores

    best_auc = max(model["roc_auc"] for model in model_results.values())
    if best_auc < minimum_auc:
        raise RuntimeError(
            f"External benchmark failed minimum ROC-AUC gate: {best_auc:.3f} < {minimum_auc:.3f}"
        )

    results: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark_version": "1.0",
        "provenance": provenance.__dict__,
        "dataset": {
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "fraud_rows": int(frame[target_column].sum()),
            "fraud_rate": float(frame[target_column].mean()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "missing_cells": int(frame.isna().sum().sum()),
            "target_column": target_column,
            "year_column": year_column,
            "feature_count_after_identifier_removal": len(feature_columns),
        },
        "split": {
            "train_years": sorted(int(year) for year in train[year_column].unique()),
            "test_year": latest_year,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_fraud_rate": float(train_y.mean()),
            "test_fraud_rate": float(test_y.mean()),
        },
        "method": {
            "random_seed": RANDOM_SEED,
            "bootstrap_repetitions": bootstrap_repetitions,
            "minimum_auc_gate": minimum_auc,
            "identifier_fields_removed": sorted(set(feature_drop) - {target_column, year_column}),
            "champion_model": CHAMPION_MODEL,
            "champion_selection": CHAMPION_SELECTION,
            "calendar_position_fields_excluded_from_champion": list(CALENDAR_POSITION_FIELDS),
            "test_set_tuning": False,
            "resampling": False,
        },
        "models": model_results,
        "limitations": [
            "Historical 1994–1996 public benchmark, not a modern carrier portfolio.",
            "Public release provenance is secondary to the original Angoss source.",
            "No reliable claim amount or recovery field is used, so no dollar-value claim is made.",
            "A future-year holdout does not prove transfer across carriers, products, or jurisdictions.",
            "Protected-class and subgroup review is outside this benchmark and remains required.",
        ],
    }
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "benchmark_report.md").write_text(
        render_markdown(results),
        encoding="utf-8",
    )
    predictions.to_csv(output_dir / "holdout_predictions.csv", index=False)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ClaimForge against a separately published public motor-claims fraud benchmark."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/external_benchmark"))
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--bootstrap-repetitions", type=int, default=300)
    parser.add_argument("--minimum-auc", type=float, default=0.60)
    arguments = parser.parse_args()
    results = run_benchmark(
        output_dir=arguments.output_dir,
        dataset_path=arguments.dataset_path,
        bootstrap_repetitions=arguments.bootstrap_repetitions,
        minimum_auc=arguments.minimum_auc,
    )
    best_name, best = max(results["models"].items(), key=lambda item: item[1]["roc_auc"])
    print(f"dataset_rows={results['dataset']['rows']}")
    print(f"test_year={results['split']['test_year']}")
    print(f"best_model={best_name}")
    print(f"best_roc_auc={best['roc_auc']:.6f}")
    print(f"report={arguments.output_dir / 'benchmark_report.md'}")


if __name__ == "__main__":
    main()
