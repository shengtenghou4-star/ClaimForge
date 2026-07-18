from __future__ import annotations

import json
from pathlib import Path

from claimforge.data import generate_claims
from claimforge.investigation import build_investigation_queue, queue_summary
from claimforge.modeling import save_bundle, train_model
from claimforge.reserving import chain_ladder, generate_paid_triangle
from claimforge.risk import segment_performance, stress_test_portfolio


def main() -> None:
    output_dir = Path("artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = generate_claims(12_000, seed=42)
    bundle = train_model(frame, seed=42)
    probabilities = bundle.predict_proba(frame)
    scored = frame.assign(fraud_probability=probabilities)
    save_bundle(bundle, output_dir / "model.joblib")
    scored.to_csv(output_dir / "scored_claims.csv", index=False)
    stress_test_portfolio(frame, probabilities).to_csv(output_dir / "stress_test.csv", index=False)
    segment_performance(frame, probabilities).to_csv(output_dir / "segment_report.csv", index=False)
    queue = build_investigation_queue(frame, probabilities)
    queue.to_csv(output_dir / "investigation_queue.csv", index=False)
    reserve = chain_ladder(generate_paid_triangle(seed=42))
    reserve.origin_summary.to_csv(output_dir / "reserve_summary.csv")
    summary = {
        "model_metrics": bundle.metrics,
        "investigation": queue_summary(frame, probabilities, queue),
        "reserving": {
            "total_latest": round(reserve.total_latest, 2),
            "total_ultimate": round(reserve.total_ultimate, 2),
            "total_reserve": round(reserve.total_reserve, 2),
        },
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ClaimForge demo complete: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
