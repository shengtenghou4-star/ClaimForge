from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def copy_core_figure(core: Path, out: Path, source: str, target: str) -> None:
    for ext in ("png", "pdf"):
        src = core / "figures" / f"{source}.{ext}"
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, out / f"{target}.{ext}")


def protocol_figure(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.axis("off")
    labels = [
        "Freeze decision\ntime + features",
        "Select on\nearlier period",
        "Evaluate on\nlater period",
        "Audit budgets,\ncalibration, shift",
        "Audit external\nartifacts",
    ]
    xs = np.linspace(0.08, 0.92, len(labels))
    for idx, (x, label) in enumerate(zip(xs, labels, strict=True)):
        ax.text(
            x,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "black"},
            transform=ax.transAxes,
        )
        if idx < len(labels) - 1:
            ax.annotate(
                "",
                xy=(xs[idx + 1] - 0.075, 0.5),
                xytext=(x + 0.075, 0.5),
                xycoords=ax.transAxes,
                arrowprops={"arrowstyle": "->", "linewidth": 1.3},
            )
    ax.text(
        0.5,
        0.12,
        "Chronological splitting is necessary but not sufficient",
        ha="center",
        fontsize=10,
        transform=ax.transAxes,
    )
    save(fig, out, "protocol")


def feature_timing(core: Path, out: Path) -> None:
    frame = pd.read_csv(core / "tables" / "feature_set_ablation.csv")
    if "model" in frame.columns:
        frame = frame[frame["model"].str.lower().eq("xgboost")]
    order = ["strict_intake", "broad_preinvestigation", "all_non_identifier"]
    lookup = frame.set_index("feature_set")
    vals = [float(lookup.loc[name, "roc_auc"]) for name in order]
    labels = ["Strict intake", "+ Fault", "All non-ID"]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.bar(labels, vals)
    ax.set_ylim(0.55, 0.80)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Feature-timing sensitivity")
    for i, value in enumerate(vals):
        ax.text(i, value + 0.004, f"{value:.3f}", ha="center", fontsize=9)
    save(fig, out, "feature_timing_auc")


def rolling_lift(followup: Path, out: Path) -> None:
    frame = pd.read_csv(followup / "tables" / "rolling_half_year.csv")
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    periods = ["1995H1", "1995H2", "1996H1", "1996H2"]
    for model in ["random_forest", "xgboost", "lightgbm"]:
        part = frame[frame["model"].eq(model)].set_index("test_period").loc[periods]
        ax.plot(periods, part["top_10_lift"], marker="o", label=model.replace("_", " ").title())
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_ylabel("Lift at 10% budget")
    ax.set_title("Rolling half-year queue yield")
    ax.legend(fontsize=8)
    save(fig, out, "rolling_lift")


def missingness(core: Path, out: Path) -> None:
    frame = pd.read_csv(core / "tables" / "missingness_stress.csv")
    fraction = "missing_fraction"
    fig, ax = plt.subplots(figsize=(5.7, 3.5))
    for mechanism in ["mcar", "block", "targeted"]:
        part = frame[frame["mechanism"].eq(mechanism)]
        agg = part.groupby(fraction)["roc_auc"].agg(["mean", "min", "max"]).reset_index()
        x = agg[fraction].to_numpy() * 100
        ax.plot(x, agg["mean"], marker="o", label=mechanism.upper())
        ax.fill_between(x, agg["min"], agg["max"], alpha=0.16)
    ax.set_xlabel("Missing entries (%)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Repeated missing-data stress tests")
    ax.legend(fontsize=8)
    save(fig, out, "missingness_auc")


def artifact_collapse(vehicle: Path, out: Path) -> None:
    frame = pd.read_csv(vehicle / "artifact_audit" / "model_metrics_before_after.csv")
    models = ["logistic_regression", "xgboost", "lightgbm"]
    frame = frame.set_index("model").loc[models]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(x - width / 2, frame["full_top_10_lift"], width, label="Frozen full test")
    ax.bar(
        x + width / 2,
        frame["cleaned_top_10_lift"],
        width,
        label="After sentinel removal",
    )
    ax.axhline(1.0, linestyle="--", linewidth=1)
    ax.set_xticks(x, ["Logistic", "XGBoost", "LightGBM"])
    ax.set_ylabel("Lift at 10% budget")
    ax.set_title("Synthetic benchmark artifact collapse")
    ax.legend(fontsize=8)
    save(fig, out, "artifact_collapse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build publication figures from verified workflow artifacts."
    )
    parser.add_argument("--core-dir", type=Path, required=True)
    parser.add_argument("--followup-dir", type=Path, required=True)
    parser.add_argument("--vehicle-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("paper/manuscript/figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    copy_core_figure(args.core_dir, args.output_dir, "confirmation_roc", "confirmation_roc")
    copy_core_figure(args.core_dir, args.output_dir, "confirmation_pr", "confirmation_pr")
    copy_core_figure(args.core_dir, args.output_dir, "capacity_lift", "budget_lift")
    copy_core_figure(args.core_dir, args.output_dir, "prospective_calibration", "calibration")
    protocol_figure(args.output_dir)
    feature_timing(args.core_dir, args.output_dir)
    rolling_lift(args.followup_dir, args.output_dir)
    missingness(args.core_dir, args.output_dir)
    artifact_collapse(args.vehicle_dir, args.output_dir)
    print(f"Wrote manuscript figures to {args.output_dir}")


if __name__ == "__main__":
    main()
