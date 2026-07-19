from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from run_external_benchmark import load_and_validate, resolve_dataset
from run_paper_experiments import (
    build_model,
    capacity_curve,
    clean_json,
    evaluate_scores,
    feature_columns,
    make_split,
    stratified_bootstrap_indices,
)


def top_lift(y_true: np.ndarray, scores: np.ndarray, fraction: float = 0.10) -> float:
    return float(capacity_curve(y_true, scores, [fraction])[0]["lift_vs_random"])


def metric_functions() -> dict[str, Callable[[np.ndarray, np.ndarray], float]]:
    return {
        "roc_auc": lambda y, score: float(roc_auc_score(y, score)),
        "average_precision": lambda y, score: float(average_precision_score(y, score)),
        "top_10_lift": lambda y, score: top_lift(y, score, 0.10),
    }


def paired_bootstrap_difference(
    y_true: np.ndarray,
    challenger: np.ndarray,
    reference: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for metric_name, metric in metric_functions().items():
        observed = metric(y_true, challenger) - metric(y_true, reference)
        values: list[float] = []
        for _ in range(repetitions):
            indices = stratified_bootstrap_indices(y_true, rng)
            values.append(
                metric(y_true[indices], challenger[indices])
                - metric(y_true[indices], reference[indices])
            )
        array = np.asarray(values, dtype=float)
        lower, upper = np.quantile(array, [0.025, 0.975])
        probability_nonpositive = float((np.sum(array <= 0) + 1) / (len(array) + 1))
        probability_nonnegative = float((np.sum(array >= 0) + 1) / (len(array) + 1))
        output[metric_name] = {
            "challenger_minus_reference": observed,
            "bootstrap_95_ci": [float(lower), float(upper)],
            "two_sided_empirical_p": min(
                1.0, 2.0 * min(probability_nonpositive, probability_nonnegative)
            ),
        }
    return output


def permutation_null(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {}
    for metric_name, metric in metric_functions().items():
        observed = metric(y_true, scores)
        null = np.asarray(
            [metric(rng.permutation(y_true), scores) for _ in range(repetitions)], dtype=float
        )
        output[metric_name] = {
            "observed": observed,
            "null_mean": float(null.mean()),
            "null_95_interval": [float(value) for value in np.quantile(null, [0.025, 0.975])],
            "one_sided_empirical_p": float((np.sum(null >= observed) + 1) / (len(null) + 1)),
            "permutations": repetitions,
        }
    return output


def platt_fit(y_true: np.ndarray, scores: np.ndarray) -> LogisticRegression:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=3000)
    model.fit(logits, y_true)
    return model


def platt_predict(model: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    return model.predict_proba(logits)[:, 1]


def calibration_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": float(brier_score_loss(y_true, scores)),
        "log_loss": float(log_loss(y_true, np.clip(scores, 1e-9, 1 - 1e-9))),
    }


def fault_summary(frame: pd.DataFrame, target_column: str, year_column: str) -> list[dict[str, Any]]:
    fault_column = next(column for column in frame.columns if column.lower() == "fault")
    rows: list[dict[str, Any]] = []
    for year, year_frame in frame.groupby(year_column, sort=True):
        counts = pd.crosstab(year_frame[fault_column], year_frame[target_column])
        holder_positive = float(counts.loc["Policy Holder", 1])
        holder_negative = float(counts.loc["Policy Holder", 0])
        third_positive = float(counts.loc["Third Party", 1])
        third_negative = float(counts.loc["Third Party", 0])
        odds_ratio = ((holder_positive + 0.5) * (third_negative + 0.5)) / (
            (holder_negative + 0.5) * (third_positive + 0.5)
        )
        for group, group_frame in year_frame.groupby(fault_column, sort=True):
            rows.append(
                {
                    "year": int(year),
                    "fault": str(group),
                    "rows": int(len(group_frame)),
                    "frauds": int(group_frame[target_column].sum()),
                    "fraud_rate": float(group_frame[target_column].mean()),
                    "policy_holder_vs_third_party_odds_ratio": float(odds_ratio),
                }
            )
    return rows


def render_reliability_plot(
    output_dir: Path,
    y_true: np.ndarray,
    score_map: dict[str, np.ndarray],
) -> None:
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(6.4, 4.8))
    edges = np.linspace(0, 1, 11)
    for name, scores in score_map.items():
        bins = np.digitize(scores, edges[1:-1], right=True)
        predicted: list[float] = []
        observed: list[float] = []
        for bin_id in range(10):
            mask = bins == bin_id
            if not mask.any():
                continue
            predicted.append(float(scores[mask].mean()))
            observed.append(float(y_true[mask].mean()))
        plt.plot(predicted, observed, marker="o", label=name)
    plt.plot([0, 1], [0, 1], linestyle="--", label="perfect")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed event rate")
    plt.title("Prospective calibration track: 1995 calibration, 1996 test")
    plt.legend(fontsize=8)
    plt.tight_layout()
    figure.savefig(output_dir / "figures" / "prospective_calibration.pdf", bbox_inches="tight")
    figure.savefig(output_dir / "figures" / "prospective_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def run_extensions(output_dir: Path, config_path: Path) -> dict[str, Any]:
    protocol = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    results = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    primary_model = str(results["selection"]["primary_model"])
    repetitions = int(protocol.get("extensions", {}).get("paired_bootstrap_repetitions", 2000))
    permutations = int(protocol.get("extensions", {}).get("null_permutations", 5000))
    bootstrap_seed = int(protocol["bootstrap_seed"]) + 97
    random_seed = int(protocol["random_seed"])
    capacity_fractions = [float(value) for value in protocol["capacity_fractions"]]

    dataset_path, _ = resolve_dataset(None, output_dir / "cache" / "fraud_oracle")
    frame, target_column, year_column = load_and_validate(dataset_path)
    target = frame[target_column].to_numpy(dtype=int)

    tables = output_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    feature_predictions = pd.DataFrame(
        {
            "source_row": frame.loc[frame[year_column] == protocol["confirmation_year"]].index,
            "target": frame.loc[
                frame[year_column] == protocol["confirmation_year"], target_column
            ].to_numpy(dtype=int),
        }
    )
    feature_results: dict[str, dict[str, Any]] = {}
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
        model = build_model(primary_model, split.train_x, split.train_y, random_seed)
        model.fit(split.train_x, split.train_y)
        scores = model.predict_proba(split.test_x)[:, 1]
        feature_predictions[f"{feature_set_name}_score"] = scores
        feature_results[feature_set_name] = evaluate_scores(
            split.test_y, scores, capacity_fractions
        )
    feature_predictions.to_csv(tables / "feature_set_predictions.csv", index=False)

    confirmation_y = feature_predictions["target"].to_numpy(dtype=int)
    strict_scores = feature_predictions["strict_intake_score"].to_numpy(dtype=float)
    broad_scores = feature_predictions["broad_preinvestigation_score"].to_numpy(dtype=float)
    timing_difference = paired_bootstrap_difference(
        confirmation_y,
        broad_scores,
        strict_scores,
        repetitions=repetitions,
        seed=bootstrap_seed,
    )

    confirmation_predictions = pd.read_csv(output_dir / "confirmation_predictions.csv")
    model_comparisons: dict[str, Any] = {}
    primary_scores = confirmation_predictions[f"{primary_model}_score"].to_numpy(dtype=float)
    for column in confirmation_predictions.columns:
        if not column.endswith("_score") or column == f"{primary_model}_score":
            continue
        reference_name = column.removesuffix("_score")
        model_comparisons[f"{primary_model}_vs_{reference_name}"] = paired_bootstrap_difference(
            confirmation_y,
            primary_scores,
            confirmation_predictions[column].to_numpy(dtype=float),
            repetitions=repetitions,
            seed=bootstrap_seed + len(model_comparisons) + 1,
        )

    strict_config = protocol["feature_sets"][protocol["primary_feature_set"]]
    strict_columns = feature_columns(
        frame,
        target_column,
        year_column,
        strict_config["exclude_canonical"],
    )
    calibration_fit = make_split(frame, target_column, year_column, strict_columns, 1995)
    calibration_test = make_split(frame, target_column, year_column, strict_columns, 1996)
    base_model = build_model(
        primary_model, calibration_fit.train_x, calibration_fit.train_y, random_seed
    )
    base_model.fit(calibration_fit.train_x, calibration_fit.train_y)
    calibration_scores = base_model.predict_proba(calibration_fit.test_x)[:, 1]
    prospective_raw_scores = base_model.predict_proba(calibration_test.test_x)[:, 1]

    platt = platt_fit(calibration_fit.test_y, calibration_scores)
    prospective_platt_scores = platt_predict(platt, prospective_raw_scores)
    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    isotonic.fit(calibration_scores, calibration_fit.test_y)
    prospective_isotonic_scores = isotonic.predict(prospective_raw_scores)
    calibration_rows = []
    calibration_score_map = {
        "uncalibrated": prospective_raw_scores,
        "platt": prospective_platt_scores,
        "isotonic": prospective_isotonic_scores,
    }
    for method, scores in calibration_score_map.items():
        calibration_rows.append(
            {
                "method": method,
                "base_train_year": 1994,
                "calibration_year": 1995,
                "test_year": 1996,
                **calibration_metrics(calibration_test.test_y, scores),
            }
        )
    pd.DataFrame(calibration_rows).to_csv(
        tables / "prospective_calibration.csv", index=False
    )
    render_reliability_plot(output_dir, calibration_test.test_y, calibration_score_map)

    fault_rows = fault_summary(frame, target_column, year_column)
    pd.DataFrame(fault_rows).to_csv(tables / "fault_timing_diagnostic.csv", index=False)

    null_control = permutation_null(
        confirmation_y,
        strict_scores,
        repetitions=permutations,
        seed=bootstrap_seed + 100,
    )

    extension_results = {
        "primary_model": primary_model,
        "feature_set_metrics": feature_results,
        "broad_minus_strict_paired_inference": timing_difference,
        "confirmation_model_paired_inference": model_comparisons,
        "strict_model_permutation_null": null_control,
        "prospective_calibration": calibration_rows,
        "fault_documentation_status": {
            "decision": "exclude from primary intake-only analysis",
            "reason": "public documentation identifies the responsible party but does not establish when the field becomes stable relative to investigation referral",
        },
        "method": {
            "paired_bootstrap_repetitions": repetitions,
            "null_permutations": permutations,
            "paired_bootstrap_is_stratified": True,
            "calibration_base_train_year": 1994,
            "calibration_fit_year": 1995,
            "calibration_test_year": 1996,
        },
    }
    (output_dir / "extension_results.json").write_text(
        json.dumps(clean_json(extension_results), indent=2, sort_keys=True), encoding="utf-8"
    )

    observed_auc_delta = timing_difference["roc_auc"]["challenger_minus_reference"]
    observed_ap_delta = timing_difference["average_precision"]["challenger_minus_reference"]
    summary = [
        "# ClaimForge paper extension summary",
        "",
        f"- Primary model selected before confirmation: **{primary_model}**",
        f"- Broad-minus-strict ROC-AUC difference: **{observed_auc_delta:+.4f}**",
        f"- Broad-minus-strict average-precision difference: **{observed_ap_delta:+.4f}**",
        f"- Fault remains excluded from the primary analysis because its stabilization time is undocumented.",
        f"- Paired bootstrap repetitions: **{repetitions:,}**",
        f"- Permutation-null repetitions: **{permutations:,}**",
        "",
        "The calibration track trains on 1994, fits calibration on 1995, and evaluates on 1996 without reusing the test labels.",
    ]
    (output_dir / "extension_summary.md").write_text(
        "\n".join(summary) + "\n", encoding="utf-8"
    )
    return clean_json(extension_results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ClaimForge paper inference extensions.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper"))
    parser.add_argument("--config", type=Path, default=Path("paper/configs/core.yaml"))
    arguments = parser.parse_args()
    results = run_extensions(arguments.output_dir, arguments.config)
    delta = results["broad_minus_strict_paired_inference"]["roc_auc"]
    print(f"broad_minus_strict_auc={delta['challenger_minus_reference']:.6f}")
    print(f"broad_minus_strict_auc_ci={delta['bootstrap_95_ci']}")
    print(f"results={arguments.output_dir / 'extension_results.json'}")


if __name__ == "__main__":
    main()
