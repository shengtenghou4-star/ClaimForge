from __future__ import annotations

from claimforge.reporting import build_executive_report, write_executive_report


def test_executive_report_is_self_contained(claims_frame, model_bundle, tmp_path):
    probabilities = model_bundle.predict_proba(claims_frame)
    scored = claims_frame.assign(fraud_probability=probabilities)
    html = build_executive_report(scored, model_bundle)
    assert "Executive summary" in html
    assert "Investigation queue" in html
    assert "Stress testing" in html
    assert "Governance and delivery readiness" in html
    assert "<svg" in html
    assert model_bundle.model_version in html

    path = write_executive_report(scored, model_bundle, tmp_path / "report.html")
    assert path.exists()
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")
