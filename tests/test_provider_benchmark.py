from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from claimforge import provider_benchmark as pb

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_provider_benchmark.py"


def synthetic_tables(providers: int = 200, seed: int = 3) -> dict[str, pd.DataFrame]:
    """Small tables with the public files' columns; fraud providers bill more inpatient care."""
    random = np.random.default_rng(seed)
    provider_ids = [f"PRV{50000 + index}" for index in range(providers)]
    fraud = random.random(providers) < 0.25
    labels = pd.DataFrame(
        {"Provider": provider_ids, "PotentialFraud": np.where(fraud, "Yes", "No")}
    )
    beneficiary_ids = [f"BENE{10000 + index}" for index in range(600)]
    beneficiaries = pd.DataFrame(
        {
            "BeneID": beneficiary_ids,
            "DOB": [f"{random.integers(1, 13)}/1/{random.integers(1920, 1950)}" for _ in range(600)],
            "DOD": np.where(random.random(600) < 0.05, "12/1/2009", None),
            "Gender": random.integers(1, 3, 600),
            "Race": random.integers(1, 4, 600),
            "RenalDiseaseIndicator": np.where(random.random(600) < 0.1, "Y", "0"),
            "State": random.integers(1, 5, 600),
            "County": random.integers(1, 30, 600),
            "NoOfMonths_PartACov": np.where(random.random(600) < 0.1, 6, 12),
            "NoOfMonths_PartBCov": 12,
            "IPAnnualReimbursementAmt": random.integers(0, 20000, 600),
            "IPAnnualDeductibleAmt": 0,
            "OPAnnualReimbursementAmt": random.integers(0, 3000, 600),
            "OPAnnualDeductibleAmt": 0,
        }
    )
    for column in pb.CHRONIC_COLUMNS:
        beneficiaries[column] = random.integers(1, 3, 600)

    def claims(inpatient: bool) -> pd.DataFrame:
        rows = []
        for index, provider in enumerate(provider_ids):
            mean = (6 if fraud[index] else 1) if inpatient else (25 if fraud[index] else 10)
            for _ in range(int(random.poisson(mean))):
                start = random.integers(1, 11)
                length = random.integers(1, 9) if inpatient else 1
                row = {
                    "BeneID": random.choice(beneficiary_ids),
                    "ClaimID": f"CLM{len(rows)}{int(inpatient)}{index}",
                    "ClaimStartDt": f"{start}/{random.integers(1, 20)}/2009",
                    "ClaimEndDt": f"{start}/{random.integers(20, 28)}/2009",
                    "Provider": provider,
                    "InscClaimAmtReimbursed": int(random.integers(1000, 30000))
                    if inpatient
                    else int(random.integers(10, 900)),
                    "AttendingPhysician": f"PHY{random.integers(1, 80)}",
                    "OperatingPhysician": f"PHY{random.integers(1, 80)}"
                    if random.random() < 0.4
                    else None,
                    "OtherPhysician": None,
                    "ClmAdmitDiagnosisCode": "7866" if random.random() < 0.5 else None,
                    "DeductibleAmtPaid": 1068.0 if inpatient else 0.0,
                    "ClmDiagnosisCode_1": str(random.integers(100, 140)),
                    "ClmDiagnosisCode_2": str(random.integers(100, 140)),
                    "ClmProcedureCode_1": float(random.integers(1, 9)) if inpatient else None,
                }
                if inpatient:
                    row["AdmissionDt"] = row["ClaimStartDt"]
                    row["DischargeDt"] = f"{start}/{20 + int(length)}/2009"
                    row["DiagnosisGroupCode"] = str(random.integers(100, 120))
                rows.append(row)
        frame = pd.DataFrame(rows)
        for column in [*pb.DIAGNOSIS_COLUMNS, *pb.PROCEDURE_COLUMNS]:
            if column not in frame:
                frame[column] = None
        return frame

    return {
        pb.LABEL_FILE: labels,
        pb.BENEFICIARY_FILE: beneficiaries,
        pb.INPATIENT_FILE: claims(True),
        pb.OUTPATIENT_FILE: claims(False),
    }


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("provider_data")
    for name, frame in synthetic_tables().items():
        frame.to_csv(directory / name, index=False)
    return directory


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_provider_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_features_are_one_row_per_provider_and_order_free(data_dir: Path) -> None:
    target, beneficiaries, claims = pb.load_tables(data_dir)
    features = pb.provider_features(claims, beneficiaries, target.index)
    assert list(features.index) == list(target.index)
    assert features.shape[1] == 70
    assert set(pb.FEATURE_LABELS) == set(features.columns)
    assert not any("female" in column or "race" in column for column in features.columns)
    size = pb.size_columns(features.columns)
    assert len(size) == 15
    assert not features[size].isna().any().any()
    shuffled = claims.sample(frac=1.0, random_state=9).reset_index(drop=True)
    again = pb.provider_features(shuffled, beneficiaries, target.index)
    assert np.allclose(features.to_numpy(), again.to_numpy(), equal_nan=True)


def test_provider_without_claims_gets_zero_size(data_dir: Path) -> None:
    target, beneficiaries, claims = pb.load_tables(data_dir)
    providers = pd.Index([*target.index, "PRV99999"])
    features = pb.provider_features(claims, beneficiaries, providers)
    assert features.loc["PRV99999", pb.size_columns(features.columns)].eq(0).all()


def test_format_value_uses_reviewer_units() -> None:
    assert pb.format_value("rate_inpatient_share", 0.384) == "38%"
    assert pb.format_value("rate_inpatient_share", 0.042) == "4.2%"
    assert pb.format_value("size_total_reimbursed", 123456.7) == "$123,457"
    assert pb.format_value("size_claims", 1203.0) == "1,203"
    assert pb.format_value("rate_claim_days_max", 22.0) == "22 days"
    assert pb.format_value("rate_stay_days_mean", 5.25) == "5.2 days"
    assert pb.format_value("rate_claims_per_beneficiary", float("nan")) == "n/a"


def test_size_bands_and_peer_reference() -> None:
    size = np.arange(1, 101, dtype=float)
    edges = pb.size_band_edges(size, bands=4)
    bands = pb.assign_size_band(size, edges)
    assert np.bincount(bands).tolist() == [25, 25, 25, 25]
    frame = pd.DataFrame({pb.SIZE_RULE_FEATURE: size, "rate_x": np.r_[np.zeros(50), np.ones(50)]})
    target = np.r_[np.zeros(90, dtype=int), np.ones(10, dtype=int)]
    frame.loc[90:, "rate_x"] = 99.0
    reference = pb.peer_reference(frame, target, edges)
    assert reference.shape == (4, 2)
    assert reference[3, 1] == 1.0
    assert reference[0, 1] == 0.0


class _StepModel:
    """Score rises with one feature only; used to check the reason logic exactly."""

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        score = np.clip(frame["rate_signal"].to_numpy() / 10.0, 0, 1)
        return np.c_[1 - score, score]


def test_review_reasons_name_the_feature_that_moves_the_score() -> None:
    rows = pd.DataFrame(
        {pb.SIZE_RULE_FEATURE: [50.0, 50.0], "rate_signal": [9.0, 1.0], "rate_noise": [7.0, 3.0]},
        index=["PRV1", "PRV2"],
    )
    edges = np.array([100.0])
    reference = np.array([[50.0, 1.0, 5.0], [50.0, 1.0, 5.0]])
    explained = pb.review_reasons(_StepModel(), rows, reference, edges)
    assert explained[0]["provider"] == "PRV1"
    assert [item["feature"] for item in explained[0]["reasons"]] == ["rate_signal"]
    assert explained[0]["reasons"][0]["score_drop"] == pytest.approx(0.8)
    assert explained[1]["reasons"] == []
    summary = pb.summarize_reasons(
        explained, np.array([1, 0]), np.array([False, True]), np.array([0, 1])
    )
    assert summary["added_beyond_size_rule"] == 1 and summary["added_fraud_labelled"] == 1
    assert summary["dropped_from_size_rule"] == 2 and summary["dropped_fraud_labelled"] == 1
    assert summary["examples_added_beyond_size_rule"][0]["provider"] == "PRV1"


def test_split_is_disjoint_complete_and_stratified() -> None:
    target = pd.Series([1] * 50 + [0] * 450)
    development, holdout = pb.split_providers(target)
    assert len(np.intersect1d(development, holdout)) == 0
    assert len(development) + len(holdout) == 500
    assert target.iloc[holdout].sum() == 15
    assert np.array_equal(development, np.sort(development))


def test_capacity_curve_counts_found_positives() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.arange(10, 0, -1, dtype=float)
    row = pb.capacity_curve(y, scores, [0.2])[0]
    assert row["capacity"] == 2 and row["positives_found"] == 1
    assert row["lift_vs_random"] == pytest.approx(2.5)


def test_within_band_auc_ignores_ordering_across_bands() -> None:
    size = np.arange(100, dtype=float)
    y = np.tile([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], 10)
    assert pb.within_band_auc(y, size, size) == pytest.approx(1.0)
    constant_within = np.repeat(np.arange(10, dtype=float), 10)
    assert pb.within_band_auc(y, constant_within, size) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        pb.within_band_auc(np.zeros(100, dtype=int), size, size)


def test_checksums_ignore_carriage_returns_and_reject_changes(tmp_path: Path) -> None:
    unix, windows = tmp_path / "unix.csv", tmp_path / "windows.csv"
    unix.write_bytes(b"a,b\n1,2\n")
    windows.write_bytes(b"a,b\r\n1,2\r\n")
    assert pb.normalized_sha256(unix) == pb.normalized_sha256(windows)
    expected = {"unix.csv": pb.normalized_sha256(unix)}
    assert pb.verify_files(tmp_path, expected) == expected
    with pytest.raises(FileNotFoundError):
        pb.verify_files(tmp_path, {"missing.csv": "0"})
    with pytest.raises(ValueError, match="SHA-256"):
        pb.verify_files(tmp_path, {"unix.csv": "0" * 64})
    with pytest.raises(FileNotFoundError):
        pb.run_benchmark(tmp_path)
    (tmp_path / pb.LABEL_FILE).write_text("Provider,PotentialFraud\nPRV1,Yes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        pb.run_benchmark(tmp_path)


def test_end_to_end_run_and_report(data_dir: Path, script) -> None:
    results = pb.run_benchmark(data_dir, bootstrap_repetitions=30, verify_checksums=False)
    models = results["holdout"]["models"]
    assert set(models) == set(pb.COMPARISONS)
    assert results["method"]["holdout_providers"] == 60
    assert results["method"]["test_set_tuning"] is False
    assert results["method"]["forward_in_time"] is False
    curve = models[pb.CHAMPION]["capacity_curve"]
    assert [row["fraction"] for row in curve] == list(pb.REVIEW_BUDGETS)
    assert models[pb.CHAMPION]["roc_auc"] > 0.6
    assert results["holdout"]["paired_bootstrap_champion_vs_size_rule"]["repetitions"] <= 30
    reasons = results["holdout"]["review_reasons"]
    assert reasons["queue"] == 6
    assert reasons["added_beyond_size_rule"] == reasons["dropped_from_size_rule"]
    assert results["method"]["excluded_patient_demographics"] == ["patient sex", "patient race"]
    report = script.render_report(results)
    assert "Within-band ROC-AUC" in report
    assert "not a future period" in report
    assert "not documented" in report


def test_gates_reject_weak_results(script) -> None:
    def model(auc: float, lift: float, band: float) -> dict:
        return {
            "roc_auc": auc,
            "within_size_band_roc_auc": band,
            "capacity_curve": [{"fraction": 0.10, "lift_vs_random": lift}],
        }

    good = {
        "holdout": {
            "models": {pb.CHAMPION: model(0.957, 7.5, 0.81), pb.SIZE_RULE: model(0.944, 6.7, 0.65)}
        }
    }
    script.validate_gates(good)
    weak = {
        "holdout": {
            "models": {pb.CHAMPION: model(0.90, 6.0, 0.70), pb.SIZE_RULE: model(0.944, 6.7, 0.65)}
        }
    }
    with pytest.raises(RuntimeError, match="gates failed"):
        script.validate_gates(weak)
