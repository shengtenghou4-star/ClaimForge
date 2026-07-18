from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer

from .backtest_reporting import write_backtest_report
from .backtesting import BacktestPolicy, run_temporal_backtest
from .config import load_config
from .data import generate_claims
from .decisioning import DecisionPolicy, calibration_table, capacity_frontier, lift_table
from .governance import build_model_manifest, evaluate_data_quality, write_json_artifact
from .investigation import build_investigation_queue, queue_summary
from .modeling import load_bundle, save_bundle, train_model
from .reporting import write_executive_report
from .reserving import chain_ladder, generate_paid_triangle
from .risk import segment_performance, stress_test_portfolio

app = typer.Typer(no_args_is_help=True, help="ClaimForge insurance risk intelligence CLI")


@app.command()
def generate(
    output: Path = typer.Option(Path("data/generated/claims.csv"), "--output", "-o"),
    rows: int = typer.Option(12_000, min=100),
    seed: int = 42,
    fraud_rate: float = typer.Option(0.055, min=0.001, max=0.4),
) -> None:
    """Generate a realistic synthetic motor-claims dataset."""
    frame = generate_claims(rows, seed=seed, fraud_base_rate=fraud_rate)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    typer.echo(
        f"Wrote {len(frame):,} claims to {output} "
        f"(fraud rate={frame.fraud_label.mean():.2%})"
    )


@app.command()
def train(
    data: Path = typer.Option(Path("data/generated/claims.csv"), exists=True),
    output: Path = typer.Option(Path("artifacts/model.joblib")),
    config: Path | None = typer.Option(Path("config/default.yaml")),
) -> None:
    """Train, cost-tune, evaluate, refit, and persist the fraud model."""
    settings = load_config(config if config and config.exists() else None)
    frame = pd.read_csv(data)
    bundle = train_model(frame, config=settings.training, seed=settings.seed)
    save_bundle(bundle, output)
    typer.echo(json.dumps(bundle.metrics, indent=2))
    typer.echo(f"Saved model bundle to {output}")


@app.command()
def score(
    claim_json: Path = typer.Argument(..., exists=True),
    model: Path = typer.Option(Path("artifacts/model.joblib"), exists=True),
) -> None:
    """Score one claim from a JSON object."""
    payload = json.loads(claim_json.read_text(encoding="utf-8"))
    bundle = load_bundle(model)
    probability = float(bundle.predict_proba(pd.DataFrame([payload]))[0])
    response = {
        "fraud_probability": round(probability, 6),
        "threshold": bundle.threshold,
        "decision": "review" if probability >= bundle.threshold else "clear",
    }
    typer.echo(json.dumps(response, indent=2))


@app.command()
def report(
    data: Path = typer.Option(Path("artifacts/scored_claims.csv"), exists=True),
    model: Path = typer.Option(Path("artifacts/model.joblib"), exists=True),
    output: Path = typer.Option(Path("artifacts/executive_report.html")),
    review_cost: float = typer.Option(85.0, min=0),
    recovery_rate: float = typer.Option(0.55, min=0, max=1),
) -> None:
    """Build a self-contained executive HTML report from scored claims."""
    frame = pd.read_csv(data)
    bundle = load_bundle(model)
    policy = DecisionPolicy(review_cost=review_cost, recovery_rate=recovery_rate)
    destination = write_executive_report(frame, bundle, output, policy=policy)
    typer.echo(f"Executive report written to {destination}")


@app.command("quality-gate")
def quality_gate(
    data: Path = typer.Option(Path("data/generated/claims.csv"), exists=True),
) -> None:
    """Validate an incoming claims file against the portable data contract."""
    result = evaluate_data_quality(pd.read_csv(data))
    typer.echo(json.dumps(result, indent=2))
    if result["status"] != "passed":
        raise typer.Exit(code=2)


@app.command()
def backtest(
    data: Path = typer.Option(Path("data/generated/claims.csv"), exists=True),
    output_dir: Path = typer.Option(Path("artifacts/backtest")),
    capacity: int = typer.Option(200, min=1),
    review_cost: float = typer.Option(85.0, min=0),
    recovery_rate: float = typer.Option(0.55, min=0, max=1),
    seed: int = 42,
) -> None:
    """Run an out-of-time value backtest against operational baselines."""
    frame = pd.read_csv(data)
    policy = BacktestPolicy(
        capacity=capacity,
        review_cost=review_cost,
        recovery_rate=recovery_rate,
    )
    result = run_temporal_backtest(frame, policy=policy, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.strategy_summary.to_csv(output_dir / "strategy_summary.csv", index=False)
    result.scored_holdout.to_csv(output_dir / "scored_holdout.csv", index=False)
    write_backtest_report(result, output_dir / "backtest_report.html")
    metadata = {
        "cutoff_date": result.cutoff_date,
        "train_rows": result.train_rows,
        "holdout_rows": result.holdout_rows,
        "holdout_metrics": result.holdout_metrics,
        "policy": result.policy,
    }
    write_json_artifact(metadata, output_dir / "backtest_metrics.json")
    typer.echo(json.dumps(metadata, indent=2))
    typer.echo(f"Backtest package written to {output_dir}")


@app.command()
def demo(
    rows: int = typer.Option(12_000, min=1000),
    seed: int = 42,
    output_dir: Path = Path("artifacts"),
) -> None:
    """Run the complete pipeline and export a pilot-ready delivery package."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = generate_claims(rows, seed=seed)
    bundle = train_model(frame, seed=seed)
    probabilities = bundle.predict_proba(frame)
    scored = frame.assign(fraud_probability=probabilities)

    save_bundle(bundle, output_dir / "model.joblib")
    scored.to_csv(output_dir / "scored_claims.csv", index=False)
    stress_test_portfolio(frame, probabilities).to_csv(
        output_dir / "stress_test.csv", index=False
    )
    segment_performance(frame, probabilities).to_csv(
        output_dir / "segment_report.csv", index=False
    )
    queue = build_investigation_queue(frame, probabilities)
    queue.to_csv(output_dir / "investigation_queue.csv", index=False)
    reserve_result = chain_ladder(generate_paid_triangle(seed=seed))
    reserve_result.origin_summary.to_csv(output_dir / "reserve_summary.csv")

    lift_table(
        frame["fraud_label"], probabilities, claim_amounts=frame["claim_amount"]
    ).to_csv(output_dir / "lift_table.csv", index=False)
    calibration_table(frame["fraud_label"], probabilities).to_csv(
        output_dir / "calibration_table.csv", index=False
    )
    capacity_frontier(frame, probabilities).to_csv(
        output_dir / "capacity_frontier.csv", index=False
    )

    backtest_policy = BacktestPolicy(capacity=min(200, max(25, rows // 20)))
    backtest_result = run_temporal_backtest(
        frame,
        policy=backtest_policy,
        seed=seed,
    )
    backtest_result.strategy_summary.to_csv(
        output_dir / "backtest_summary.csv", index=False
    )
    backtest_result.scored_holdout.to_csv(
        output_dir / "backtest_holdout.csv", index=False
    )
    write_backtest_report(backtest_result, output_dir / "backtest_report.html")
    write_json_artifact(
        {
            "cutoff_date": backtest_result.cutoff_date,
            "train_rows": backtest_result.train_rows,
            "holdout_rows": backtest_result.holdout_rows,
            "holdout_metrics": backtest_result.holdout_metrics,
            "policy": backtest_result.policy,
        },
        output_dir / "backtest_metrics.json",
    )

    write_executive_report(scored, bundle, output_dir / "executive_report.html")
    write_json_artifact(
        build_model_manifest(bundle, frame), output_dir / "model_manifest.json"
    )

    delivery_package = [
        "executive_report.html",
        "backtest_report.html",
        "model_manifest.json",
        "capacity_frontier.csv",
        "lift_table.csv",
        "calibration_table.csv",
        "backtest_summary.csv",
        "backtest_metrics.json",
    ]
    summary = {
        "model_metrics": bundle.metrics,
        "investigation": queue_summary(frame, probabilities, queue),
        "out_of_time_backtest": backtest_result.holdout_metrics,
        "reserving": {
            "total_latest": round(reserve_result.total_latest, 2),
            "total_ultimate": round(reserve_result.total_ultimate, 2),
            "total_reserve": round(reserve_result.total_reserve, 2),
        },
        "delivery_package": delivery_package,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    typer.echo(f"Pilot-ready demo package written to {output_dir}")


if __name__ == "__main__":
    app()
