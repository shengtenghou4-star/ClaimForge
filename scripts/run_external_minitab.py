from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

import run_paper_experiments as core


def normalized_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def download_source(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "ClaimForge-paper/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        destination.write_bytes(response.read())


def load_protocol(path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(path.read_text(encoding="utf-8"))
    if protocol.get("protocol_status") != "prespecified_after_metadata_audit":
        raise ValueError("Minitab external protocol must preserve its audit disclosure")
    return protocol


def load_and_clean(path: Path, protocol: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = protocol["source"]
    actual_hash = core.file_sha256(path)
    if actual_hash != source["sha256"]:
        raise RuntimeError(f"Source SHA-256 mismatch: expected {source['sha256']}, got {actual_hash}")
    raw = pd.read_csv(path)
    if raw.shape != (int(source["expected_rows"]), int(source["expected_columns"])):
        raise RuntimeError(f"Unexpected source shape: {raw.shape}")
    raw = raw.rename(columns={column: normalized_column(column) for column in raw.columns})
    if raw.columns.duplicated().any():
        raise RuntimeError("Column normalization produced duplicates")

    cleaning = protocol["cleaning"]
    frame = raw.replace(cleaning["missing_marker"], np.nan).copy()
    target_column = cleaning["target_column"]
    date_column = cleaning["date_column"]
    frame["_target"] = frame[target_column].map(
        {cleaning["positive_label"]: 1, "N": 0}
    )
    frame["_claim_date"] = pd.to_datetime(frame[date_column], errors="coerce")
    missing_target = int(frame["_target"].isna().sum())
    invalid_date = int(frame["_claim_date"].isna().sum())
    if cleaning["drop_missing_target"]:
        frame = frame.loc[frame["_target"].notna()].copy()
    if cleaning["drop_invalid_date"]:
        frame = frame.loc[frame["_claim_date"].notna()].copy()
    frame["_target"] = frame["_target"].astype(int)

    for column in cleaning["cast_as_numeric"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in cleaning["cast_as_categorical"]:
        frame[column] = frame[column].astype("string")
    if cleaning["require_unique_claim_number"] and frame["claim_number"].duplicated().any():
        raise RuntimeError("claim_number is not unique after cleaning")

    duplicate_rows = int(frame.drop(columns=["_target", "_claim_date"]).duplicated().sum())
    provenance = {
        "sha256": actual_hash,
        "source_rows": len(raw),
        "source_columns": raw.shape[1],
        "missing_target_rows": missing_target,
        "invalid_date_rows": invalid_date,
        "analysis_rows": len(frame),
        "analysis_positives": int(frame["_target"].sum()),
        "analysis_prevalence": float(frame["_target"].mean()),
        "duplicate_rows": duplicate_rows,
        "first_date": str(frame["_claim_date"].min().date()),
        "last_date": str(frame["_claim_date"].max().date()),
    }
    return frame, provenance


def date_range(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end)
    return frame.loc[
        frame["_claim_date"].between(start_date, end_date, inclusive="both")
    ].sort_values(["_claim_date", "claim_number"], kind="stable")


def split_frames(
    frame: pd.DataFrame, protocol: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    split = protocol["split"]
    train = date_range(frame, split["train_start"], split["train_end"])
    selection = date_range(frame, split["selection_start"], split["selection_end"])
    test = date_range(frame, split["test_start"], split["test_end"])
    for name, part in (("train", train), ("selection", selection), ("test", test)):
        if part.empty or part["_target"].nunique() != 2:
            raise RuntimeError(f"{name} split is empty or lacks both classes")
    if train["_claim_date"].max() >= selection["_claim_date"].min():
        raise RuntimeError("Train and selection periods overlap")
    if selection["_claim_date"].max() >= test["_claim_date"].min():
        raise RuntimeError("Selection and test periods overlap")
    metadata: dict[str, Any] = {}
    for name, part in (("train", train), ("selection", selection), ("test", test)):
        metadata[name] = {
            "rows": len(part),
            "positives": int(part["_target"].sum()),
            "prevalence": float(part["_target"].mean()),
            "first_date": str(part["_claim_date"].min().date()),
            "last_date": str(part["_claim_date"].max().date()),
        }
    return train, selection, test, metadata


def select_features(frame: pd.DataFrame, exclusions: list[str]) -> list[str]:
    excluded = {normalized_column(column) for column in exclusions}
    excluded.update({"_target", "_claim_date"})
    columns = [
        column
        for column in frame.columns
        if column not in excluded and not column.startswith("_")
    ]
    if not columns:
        raise ValueError("External Minitab feature set is empty")
    return columns


def fit_score(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    seed: int,
    capacities: list[float],
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    train_x = train[columns].copy()
    train_y = train["_target"].to_numpy(dtype=int)
    model = core.build_model(model_name, train_x, train_y, seed)
    model.fit(train_x, train_y)
    scores = model.predict_proba(test[columns])[:, 1]
    metrics = core.evaluate_scores(test["_target"].to_numpy(dtype=int), scores, capacities)
    return model, scores, metrics


def flat_metric_row(
    model_name: str,
    stage: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "stage": stage,
        "model": model_name,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_positives": int(test["_target"].sum()),
        "test_prevalence": float(test["_target"].mean()),
        **{key: value for key, value in metrics.items() if key != "capacity"},
    }


def logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def calibration_scores(
    selection_y: np.ndarray,
    selection_scores: np.ndarray,
    test_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    sigmoid = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    sigmoid.fit(logit(selection_scores).reshape(-1, 1), selection_y)
    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(selection_scores, selection_y)
    return {
        "none": test_scores,
        "sigmoid": sigmoid.predict_proba(logit(test_scores).reshape(-1, 1))[:, 1],
        "isotonic": isotonic.predict(test_scores),
    }


def economic_rows(
    test: pd.DataFrame,
    scores: np.ndarray,
    capacities: list[float],
    review_costs: list[float],
    recovery_rates: list[float],
    amount_column: str,
) -> list[dict[str, Any]]:
    labels = test["_target"].to_numpy(dtype=int)
    amounts = pd.to_numeric(test[amount_column], errors="coerce").fillna(0).to_numpy(dtype=float)
    amounts = np.clip(amounts, 0, None)
    rows: list[dict[str, Any]] = []
    for review_cost in review_costs:
        for recovery_rate in recovery_rates:
            expected_net = scores * amounts * recovery_rate - review_cost
            for fraction in capacities:
                capacity = max(1, int(round(len(test) * fraction)))
                probability_selected = np.argsort(-scores, kind="stable")[:capacity]
                value_selected = np.argsort(-expected_net, kind="stable")[:capacity]
                for strategy, selected in (
                    ("probability_ranking", probability_selected),
                    ("amount_aware_expected_value", value_selected),
                ):
                    selected_labels = labels[selected]
                    recovery = float((amounts[selected] * selected_labels * recovery_rate).sum())
                    spend = float(capacity * review_cost)
                    rows.append(
                        {
                            "review_cost": review_cost,
                            "recovery_rate": recovery_rate,
                            "fraction": fraction,
                            "strategy": strategy,
                            "selected": capacity,
                            "frauds_found": int(selected_labels.sum()),
                            "precision": float(selected_labels.mean()),
                            "illustrative_recovery": recovery,
                            "review_spend": spend,
                            "illustrative_net_value": recovery - spend,
                        }
                    )
    return rows


def subgroup_rows(
    test: pd.DataFrame,
    scores: np.ndarray,
    attributes: list[str],
    fraction: float = 0.10,
) -> list[dict[str, Any]]:
    labels = test["_target"].to_numpy(dtype=int)
    capacity = max(1, int(round(len(test) * fraction)))
    selected = np.zeros(len(test), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:capacity]] = True
    rows: list[dict[str, Any]] = []
    for attribute in attributes:
        groups = test[attribute].astype("string").fillna("<missing>")
        for group in sorted(groups.unique().tolist()):
            mask = groups.eq(group).to_numpy()
            group_y = labels[mask]
            group_selected = selected[mask]
            positives = int(group_y.sum())
            negatives = int((group_y == 0).sum())
            selected_count = int(group_selected.sum())
            true_positive = int(((group_y == 1) & group_selected).sum())
            false_positive = int(((group_y == 0) & group_selected).sum())
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(group),
                    "rows": int(mask.sum()),
                    "positives": positives,
                    "negatives": negatives,
                    "small_count_warning": positives < 20 or negatives < 50,
                    "prevalence": float(group_y.mean()),
                    "selection_rate": float(selected_count / max(int(mask.sum()), 1)),
                    "selected_precision": float(true_positive / selected_count)
                    if selected_count
                    else None,
                    "true_positive_rate": float(true_positive / positives) if positives else None,
                    "false_positive_rate": float(false_positive / negatives) if negatives else None,
                }
            )
    return rows


def run_external(
    output_dir: Path,
    protocol_path: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(protocol_path)
    source_path = cache_dir / "insurance_fraud_data.csv"
    download_source(protocol["source"]["csv_url"], source_path)
    frame, provenance = load_and_clean(source_path, protocol)
    train, selection, test, split_metadata = split_frames(frame, protocol)
    development = pd.concat([train, selection], axis=0).sort_values(
        ["_claim_date", "claim_number"], kind="stable"
    )
    seed = int(protocol["random_seed"])
    capacities = [float(value) for value in protocol["capacity_fractions"]]
    primary_feature_name = next(
        name for name, settings in protocol["feature_sets"].items() if settings["role"] == "primary"
    )
    primary_columns = select_features(
        frame, list(protocol["feature_sets"][primary_feature_name]["exclude"])
    )

    selection_rows: list[dict[str, Any]] = []
    selection_scores: dict[str, np.ndarray] = {}
    selection_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        _, scores, metrics = fit_score(
            model_name, train, selection, primary_columns, seed, capacities
        )
        selection_scores[model_name] = scores
        selection_metrics[model_name] = metrics
        selection_rows.append(flat_metric_row(model_name, "selection", train, selection, metrics))
    selection_rows.sort(
        key=lambda row: (
            row[protocol["split"]["selection_metric"]],
            row["roc_auc"],
            row["model"],
        ),
        reverse=True,
    )
    selected_model = str(selection_rows[0]["model"])
    pd.DataFrame(selection_rows).to_csv(tables_dir / "model_selection.csv", index=False)

    test_rows: list[dict[str, Any]] = []
    capacity_rows: list[dict[str, Any]] = []
    test_scores: dict[str, np.ndarray] = {}
    test_metrics: dict[str, dict[str, Any]] = {}
    for model_name in protocol["models"]:
        _, scores, metrics = fit_score(
            model_name, development, test, primary_columns, seed, capacities
        )
        test_scores[model_name] = scores
        test_metrics[model_name] = metrics
        row = flat_metric_row(model_name, "external_test", development, test, metrics)
        row["preselected_primary"] = model_name == selected_model
        test_rows.append(row)
        for capacity in metrics["capacity"]:
            capacity_rows.append(
                {
                    "model": model_name,
                    "preselected_primary": model_name == selected_model,
                    **capacity,
                }
            )
    pd.DataFrame(test_rows).to_csv(tables_dir / "test_metrics.csv", index=False)
    pd.DataFrame(capacity_rows).to_csv(tables_dir / "test_capacity.csv", index=False)

    selected_scores = test_scores[selected_model]
    intervals = core.bootstrap_intervals(
        test["_target"].to_numpy(dtype=int),
        selected_scores,
        capacities,
        int(protocol["bootstrap_repetitions"]),
        int(protocol["bootstrap_seed"]),
    )

    feature_rows: list[dict[str, Any]] = []
    for feature_name, settings in protocol["feature_sets"].items():
        columns = select_features(frame, list(settings["exclude"]))
        _, _, metrics = fit_score(
            selected_model, development, test, columns, seed, capacities
        )
        top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
        feature_rows.append(
            {
                "feature_set": feature_name,
                "role": settings["role"],
                "feature_count": len(columns),
                "model": selected_model,
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "brier_score": metrics["brier_score"],
                "top_10_lift": top_ten["lift_vs_random"],
                "top_10_found": top_ten["positives_found"],
            }
        )
    pd.DataFrame(feature_rows).to_csv(tables_dir / "feature_timing_sensitivity.csv", index=False)

    calibrated = calibration_scores(
        selection["_target"].to_numpy(dtype=int),
        selection_scores[selected_model],
        selected_scores,
    )
    calibration_rows: list[dict[str, Any]] = []
    for method, scores in calibrated.items():
        metrics = core.evaluate_scores(test["_target"].to_numpy(dtype=int), scores, capacities)
        top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
        calibration_rows.append(
            {
                "method": method,
                **{key: value for key, value in metrics.items() if key != "capacity"},
                "top_10_lift": top_ten["lift_vs_random"],
            }
        )
    pd.DataFrame(calibration_rows).to_csv(tables_dir / "calibration.csv", index=False)

    seed_rows: list[dict[str, Any]] = []
    for training_seed in protocol["training_seeds"]:
        _, _, metrics = fit_score(
            selected_model,
            development,
            test,
            primary_columns,
            int(training_seed),
            capacities,
        )
        top_ten = next(item for item in metrics["capacity"] if item["fraction"] == 0.10)
        seed_rows.append(
            {
                "model": selected_model,
                "seed": int(training_seed),
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
                "top_10_lift": top_ten["lift_vs_random"],
            }
        )
    pd.DataFrame(seed_rows).to_csv(tables_dir / "seed_stability.csv", index=False)

    economic = protocol["economic_sensitivity"]
    pd.DataFrame(
        economic_rows(
            test,
            selected_scores,
            capacities,
            [float(value) for value in economic["review_costs"]],
            [float(value) for value in economic["recovery_rates"]],
            economic["amount_column"],
        )
    ).to_csv(tables_dir / "illustrative_economics.csv", index=False)
    pd.DataFrame(
        subgroup_rows(test, selected_scores, list(protocol["subgroup_attributes"]))
    ).to_csv(tables_dir / "subgroup_diagnostics.csv", index=False)

    predictions = pd.DataFrame(
        {
            "claim_number": test["claim_number"].to_numpy(),
            "claim_date": test["_claim_date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "target": test["_target"].to_numpy(dtype=int),
            **{f"{name}_score": scores for name, scores in test_scores.items()},
        }
    )
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    selected_metrics = test_metrics[selected_model]
    top_ten = next(item for item in selected_metrics["capacity"] if item["fraction"] == 0.10)
    results = {
        "experiment_id": protocol["experiment_id"],
        "protocol_status": protocol["protocol_status"],
        "protocol_sha256": core.file_sha256(protocol_path),
        "provenance": provenance,
        "split": split_metadata,
        "primary_feature_set": primary_feature_name,
        "primary_feature_count": len(primary_columns),
        "selected_model": selected_model,
        "selection_metrics": selection_metrics,
        "test_metrics": test_metrics,
        "selected_model_bootstrap_95_ci": intervals,
        "selected_model_top_10": top_ten,
        "evidence_boundaries": {
            "dataset": "Minitab vendor demonstration fraud-target dataset with undocumented provenance",
            "protocol": "prespecified after metadata audit and before predictive fitting",
            "not_supported": [
                "blind preregistration",
                "real-carrier external validation",
                "realized insurer ROI",
            ],
        },
    }
    (output_dir / "results.json").write_text(
        json.dumps(core.clean_json(results), indent=2, sort_keys=True), encoding="utf-8"
    )
    summary = [
        "# Minitab external fraud-target replication",
        "",
        f"- Selected model: **{selected_model}**",
        f"- Test ROC-AUC: **{selected_metrics['roc_auc']:.4f}**",
        f"- Test average precision: **{selected_metrics['average_precision']:.4f}**",
        f"- Test prevalence: **{float(test['_target'].mean()):.4f}**",
        f"- Top-10% positives found: **{top_ten['positives_found']}**",
        f"- Top-10% lift: **{top_ten['lift_vs_random']:.3f}×**",
        "",
        "The protocol was fixed after metadata inspection but before model fitting.",
        "The provider describes this as a demonstration dataset and documents no carrier provenance.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return core.clean_json(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Minitab fraud-target external protocol.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/external_minitab"))
    parser.add_argument(
        "--protocol", type=Path, default=Path("paper/configs/external_minitab.yaml")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".cache/claimforge/external_minitab")
    )
    arguments = parser.parse_args()
    results = run_external(arguments.output_dir, arguments.protocol, arguments.cache_dir)
    selected = results["selected_model"]
    metrics = results["test_metrics"][selected]
    print(f"selected_model={selected}")
    print(f"test_roc_auc={metrics['roc_auc']:.6f}")
    print(f"test_average_precision={metrics['average_precision']:.6f}")
    print(f"results={arguments.output_dir / 'results.json'}")


if __name__ == "__main__":
    main()
