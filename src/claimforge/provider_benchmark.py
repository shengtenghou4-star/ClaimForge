"""Provider-level fraud ranking on a public Medicare-style claims dataset.

The dataset has one fraud label per provider ("PotentialFraud") and the provider's inpatient
and outpatient claims for one benefit year. Claims are aggregated into label-free provider
features, providers are split once into development and holdout sets, and the model
specification is fixed on the development set before the holdout is scored.

Because the claims cover a single year, the holdout is a set of unseen providers, not a
future period. A one-line rule that ranks providers by total reimbursement is reported next
to the model, together with a within-size-band ROC-AUC that only compares providers of
similar billing size.

Patient sex and race are deliberately not used: ranking providers for investigation on the
demographics of the patients they serve is not defensible, whatever it does to accuracy.
"""

from __future__ import annotations

import hashlib
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

LABEL_FILE = "Train-1542865627584.csv"
BENEFICIARY_FILE = "Train_Beneficiarydata-1542865627584.csv"
INPATIENT_FILE = "Train_Inpatientdata-1542865627584.csv"
OUTPATIENT_FILE = "Train_Outpatientdata-1542865627584.csv"

# SHA-256 of each file after carriage returns are removed, so CRLF and LF copies match.
EXPECTED_SHA256 = {
    LABEL_FILE: "82fe8dd3f551a1cce64a38581ab77dff3ee8924aa10f57c6c13d309c6b68675e",
    BENEFICIARY_FILE: "0831d47bca91183c2a61f2001a64c62de8e2ccfe8e1303047fa1eb6cec7c4a3c",
    INPATIENT_FILE: "f8661492eb11bfd464952521b9422fcd3d6da38a7680e4eab7344fd0d0eb2838",
    OUTPATIENT_FILE: "51b39ca75fce65a5da5f9ac8f51cc53f5ad6ef26089e3fa76b9878c1ed36ec28",
}
SOURCE_URL = (
    "https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis"
)
PUBLIC_MIRRORS = (
    "https://github.com/Ieshu/Healthcare-Fraud-Detection",
    "https://github.com/kMajumder-Hub/Project-Healthcare_Fraud_Detection",
)

RANDOM_SEED = 42
HOLDOUT_FRACTION = 0.30
SIZE_BANDS = 10
REVIEW_BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50)
SIZE_RULE_FEATURE = "size_total_reimbursed"
MODEL_PARAMETERS: dict[str, Any] = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "max_iter": 200,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": RANDOM_SEED,
}
CHAMPION = "gradient_boosting_all_features"
SIZE_RULE = "rank_by_total_reimbursed"
COMPARISONS = (SIZE_RULE, "gradient_boosting_size_features", "logistic_all_features", CHAMPION)

DIAGNOSIS_COLUMNS = [f"ClmDiagnosisCode_{index}" for index in range(1, 11)]
PROCEDURE_COLUMNS = [f"ClmProcedureCode_{index}" for index in range(1, 7)]
CHRONIC_COLUMNS = [
    "ChronicCond_Alzheimer",
    "ChronicCond_Heartfailure",
    "ChronicCond_KidneyDisease",
    "ChronicCond_Cancer",
    "ChronicCond_ObstrPulmonary",
    "ChronicCond_Depression",
    "ChronicCond_Diabetes",
    "ChronicCond_IschemicHeart",
    "ChronicCond_Osteoporasis",
    "ChronicCond_rheumatoidarthritis",
    "ChronicCond_stroke",
]


def normalized_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r", b"")).hexdigest()


def verify_files(data_dir: Path, expected: dict[str, str] = EXPECTED_SHA256) -> dict[str, str]:
    """Return each file's digest; raise if a file is missing or differs from the pinned copy."""
    digests: dict[str, str] = {}
    for name, digest in expected.items():
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(path)
        actual = normalized_sha256(path)
        if actual != digest:
            raise ValueError(f"{name} has SHA-256 {actual}, expected {digest}")
        digests[name] = actual
    return digests


def load_tables(data_dir: Path) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Read the provider labels, beneficiaries, and the combined inpatient/outpatient claims."""
    labels = pd.read_csv(data_dir / LABEL_FILE)
    target = (labels.set_index("Provider")["PotentialFraud"] == "Yes").astype(int)
    if target.index.has_duplicates:
        raise ValueError("Provider labels must be unique")
    beneficiaries = pd.read_csv(data_dir / BENEFICIARY_FILE)
    inpatient = pd.read_csv(data_dir / INPATIENT_FILE, low_memory=False)
    outpatient = pd.read_csv(data_dir / OUTPATIENT_FILE, low_memory=False)
    inpatient["is_inpatient"] = 1
    outpatient["is_inpatient"] = 0
    claims = pd.concat([inpatient, outpatient], ignore_index=True, sort=False)
    return target, beneficiaries, claims


def _dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="%m/%d/%Y", errors="coerce")


def _prepare_claims(claims: pd.DataFrame, beneficiaries: pd.DataFrame) -> pd.DataFrame:
    frame = claims.copy()
    for column in ("ClaimStartDt", "ClaimEndDt", "AdmissionDt", "DischargeDt"):
        if column not in frame:
            frame[column] = np.nan
        frame[column] = _dates(frame[column])
    for column in [*DIAGNOSIS_COLUMNS, *PROCEDURE_COLUMNS, "ClmAdmitDiagnosisCode"]:
        if column not in frame:
            frame[column] = np.nan
    if "DiagnosisGroupCode" not in frame:
        frame["DiagnosisGroupCode"] = np.nan
    frame["claim_days"] = (frame["ClaimEndDt"] - frame["ClaimStartDt"]).dt.days + 1
    frame["stay_days"] = (frame["DischargeDt"] - frame["AdmissionDt"]).dt.days + 1
    frame["n_diagnoses"] = frame[DIAGNOSIS_COLUMNS].notna().sum(axis=1)
    frame["n_procedures"] = frame[PROCEDURE_COLUMNS].notna().sum(axis=1)
    frame["has_operating"] = frame["OperatingPhysician"].notna().astype(float)
    frame["has_other"] = frame["OtherPhysician"].notna().astype(float)
    frame["attending_missing"] = frame["AttendingPhysician"].isna().astype(float)
    frame["attending_is_operating"] = (
        frame["AttendingPhysician"].notna()
        & (frame["AttendingPhysician"] == frame["OperatingPhysician"])
    ).astype(float)
    frame["deductible_missing"] = frame["DeductibleAmtPaid"].isna().astype(float)
    frame["deductible"] = frame["DeductibleAmtPaid"].fillna(0.0)
    frame["admit_diagnosis_present"] = frame["ClmAdmitDiagnosisCode"].notna().astype(float)
    frame["claim_month"] = frame["ClaimStartDt"].dt.to_period("M").astype(str)
    frame["weekend_start"] = (frame["ClaimStartDt"].dt.dayofweek >= 5).astype(float)

    people = beneficiaries.copy()
    people["birth"] = _dates(people["DOB"])
    people["bene_dead"] = people["DOD"].notna().astype(float)
    people["bene_renal"] = (people["RenalDiseaseIndicator"].astype(str) == "Y").astype(float)
    for column in CHRONIC_COLUMNS:
        people[column] = (people[column] == 1).astype(float)
    people["bene_chronic_count"] = people[CHRONIC_COLUMNS].sum(axis=1)
    people["bene_part_year"] = (
        (people["NoOfMonths_PartACov"] < 12) | (people["NoOfMonths_PartBCov"] < 12)
    ).astype(float)
    keep = [
        "BeneID",
        "birth",
        "bene_dead",
        "bene_renal",
        "bene_chronic_count",
        "bene_part_year",
        "State",
        "County",
        "IPAnnualReimbursementAmt",
        "OPAnnualReimbursementAmt",
        *CHRONIC_COLUMNS,
    ]
    frame = frame.merge(people[keep], on="BeneID", how="left")
    frame["bene_age"] = (frame["ClaimStartDt"] - frame["birth"]).dt.days / 365.25
    frame["state_county"] = frame["State"].astype(str) + "-" + frame["County"].astype(str)
    return frame


def _top_share(values: pd.Series) -> float:
    counts = values.value_counts()
    return float(counts.iloc[0] / counts.sum()) if len(counts) else np.nan


def _share_above_one(values: pd.Series) -> float:
    return float((values > 1).mean())


def _share_positive(values: pd.Series) -> float:
    return float((values > 0).mean())


def _share_equal_one(values: pd.Series) -> float:
    return float((values == 1).mean())


def provider_features(
    claims: pd.DataFrame,
    beneficiaries: pd.DataFrame,
    providers: pd.Index,
) -> pd.DataFrame:
    """Aggregate claims into one row per provider. No label is read here.

    Column prefixes: ``size_`` grows with billing volume, ``rate_`` describes how a provider
    bills per claim or patient, ``mix_`` describes its patients, and ``net_`` counts how many
    providers share its patients and attending physicians.
    """
    frame = _prepare_claims(claims, beneficiaries)
    grouped = frame.groupby("Provider", sort=False)
    inpatient = frame[frame["is_inpatient"] == 1].groupby("Provider", sort=False)
    outpatient = frame[frame["is_inpatient"] == 0].groupby("Provider", sort=False)
    out = pd.DataFrame(index=providers)

    out["size_claims"] = grouped.size()
    out["size_inpatient_claims"] = inpatient.size()
    out["size_outpatient_claims"] = outpatient.size()
    out["size_total_reimbursed"] = grouped["InscClaimAmtReimbursed"].sum()
    out["size_total_deductible"] = grouped["deductible"].sum()
    out["size_beneficiaries"] = grouped["BeneID"].nunique()
    out["size_attending_physicians"] = grouped["AttendingPhysician"].nunique()
    out["size_operating_physicians"] = grouped["OperatingPhysician"].nunique()
    out["size_other_physicians"] = grouped["OtherPhysician"].nunique()
    out["size_distinct_primary_diagnoses"] = grouped["ClmDiagnosisCode_1"].nunique()
    out["size_distinct_drg"] = inpatient["DiagnosisGroupCode"].nunique()
    out["size_states"] = grouped["State"].nunique()
    out["size_counties"] = grouped["state_county"].nunique()
    out["size_active_months"] = grouped["claim_month"].nunique()
    out["size_total_claim_days"] = grouped["claim_days"].sum()
    size_columns = [column for column in out.columns if column.startswith("size_")]
    out[size_columns] = out[size_columns].fillna(0.0).astype(float)

    claim_count = out["size_claims"].replace(0, np.nan)
    out["rate_inpatient_share"] = out["size_inpatient_claims"] / claim_count
    out["rate_claims_per_beneficiary"] = out["size_claims"] / out["size_beneficiaries"].replace(
        0, np.nan
    )
    out["rate_max_claims_per_beneficiary"] = (
        frame.groupby(["Provider", "BeneID"]).size().groupby(level="Provider").max()
    )
    out["rate_claims_per_attending"] = out["size_claims"] / out[
        "size_attending_physicians"
    ].replace(0, np.nan)
    out["rate_claims_per_active_month"] = out["size_claims"] / out["size_active_months"].replace(
        0, np.nan
    )
    out["rate_reimbursed_mean"] = grouped["InscClaimAmtReimbursed"].mean()
    out["rate_reimbursed_median"] = grouped["InscClaimAmtReimbursed"].median()
    out["rate_reimbursed_std"] = grouped["InscClaimAmtReimbursed"].std()
    out["rate_reimbursed_max"] = grouped["InscClaimAmtReimbursed"].max()
    out["rate_reimbursed_p90"] = grouped["InscClaimAmtReimbursed"].quantile(0.90)
    out["rate_inpatient_reimbursed_mean"] = inpatient["InscClaimAmtReimbursed"].mean()
    out["rate_outpatient_reimbursed_mean"] = outpatient["InscClaimAmtReimbursed"].mean()
    out["rate_deductible_mean"] = grouped["deductible"].mean()
    out["rate_deductible_missing"] = grouped["deductible_missing"].mean()
    out["rate_claim_days_mean"] = grouped["claim_days"].mean()
    out["rate_claim_days_max"] = grouped["claim_days"].max()
    out["rate_outpatient_multi_day"] = outpatient["claim_days"].apply(_share_above_one)
    out["rate_stay_days_mean"] = inpatient["stay_days"].mean()
    out["rate_diagnoses_per_claim"] = grouped["n_diagnoses"].mean()
    out["rate_procedures_per_claim"] = grouped["n_procedures"].mean()
    out["rate_any_procedure"] = grouped["n_procedures"].apply(_share_positive)
    out["rate_distinct_diagnoses_per_claim"] = out["size_distinct_primary_diagnoses"] / claim_count
    out["rate_top_diagnosis_share"] = grouped["ClmDiagnosisCode_1"].apply(_top_share)
    out["rate_top_beneficiary_share"] = grouped["BeneID"].apply(_top_share)
    out["rate_top_attending_share"] = grouped["AttendingPhysician"].apply(_top_share)
    out["rate_top_state_share"] = grouped["State"].apply(_top_share)
    out["rate_admit_diagnosis_present"] = grouped["admit_diagnosis_present"].mean()
    out["rate_has_operating"] = grouped["has_operating"].mean()
    out["rate_has_other"] = grouped["has_other"].mean()
    out["rate_attending_missing"] = grouped["attending_missing"].mean()
    out["rate_attending_is_operating"] = grouped["attending_is_operating"].mean()
    out["rate_weekend_start"] = grouped["weekend_start"].mean()
    monthly = frame.groupby(["Provider", "claim_month"]).size()
    out["rate_monthly_variation"] = (
        monthly.groupby(level="Provider").std() / monthly.groupby(level="Provider").mean()
    )
    duplicate_key = ["Provider", "BeneID", "ClmDiagnosisCode_1", "InscClaimAmtReimbursed"]
    frame["duplicate_claim"] = frame.duplicated(duplicate_key, keep=False).astype(float)
    out["rate_duplicate_claims"] = frame.groupby("Provider")["duplicate_claim"].mean()

    out["mix_age_mean"] = grouped["bene_age"].mean()
    out["mix_dead_share"] = grouped["bene_dead"].mean()
    out["mix_renal_share"] = grouped["bene_renal"].mean()
    out["mix_chronic_count_mean"] = grouped["bene_chronic_count"].mean()
    out["mix_part_year_share"] = grouped["bene_part_year"].mean()
    out["mix_annual_inpatient_reimbursed_mean"] = grouped["IPAnnualReimbursementAmt"].mean()
    out["mix_annual_outpatient_reimbursed_mean"] = grouped["OPAnnualReimbursementAmt"].mean()
    for column in CHRONIC_COLUMNS:
        out["mix_" + column.replace("ChronicCond_", "").lower()] = grouped[column].mean()

    frame["bene_provider_count"] = frame["BeneID"].map(frame.groupby("BeneID")["Provider"].nunique())
    frame["attending_provider_count"] = frame["AttendingPhysician"].map(
        frame.groupby("AttendingPhysician")["Provider"].nunique()
    )
    regrouped = frame.groupby("Provider", sort=False)
    out["net_beneficiary_provider_count_mean"] = regrouped["bene_provider_count"].mean()
    out["net_attending_provider_count_mean"] = regrouped["attending_provider_count"].mean()
    out["net_exclusive_beneficiary_share"] = regrouped["bene_provider_count"].apply(
        _share_equal_one
    )
    return out.astype(float)


def size_columns(columns: Iterable[str]) -> list[str]:
    return [column for column in columns if column.startswith("size_")]


_CHRONIC_LABELS = {
    "alzheimer": "Alzheimer's",
    "heartfailure": "heart failure",
    "kidneydisease": "kidney disease",
    "cancer": "cancer",
    "obstrpulmonary": "obstructive pulmonary disease",
    "depression": "depression",
    "diabetes": "diabetes",
    "ischemicheart": "ischemic heart disease",
    "osteoporasis": "osteoporosis",
    "rheumatoidarthritis": "rheumatoid arthritis",
    "stroke": "stroke",
}
# Plain-language name and display unit for every provider feature.
FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "size_claims": ("Claims filed", "count"),
    "size_inpatient_claims": ("Inpatient claims", "count"),
    "size_outpatient_claims": ("Outpatient claims", "count"),
    "size_total_reimbursed": ("Total reimbursed", "money"),
    "size_total_deductible": ("Total deductible paid", "money"),
    "size_beneficiaries": ("Patients", "count"),
    "size_attending_physicians": ("Attending physicians", "count"),
    "size_operating_physicians": ("Operating physicians", "count"),
    "size_other_physicians": ("Other physicians listed", "count"),
    "size_distinct_primary_diagnoses": ("Distinct primary diagnoses", "count"),
    "size_distinct_drg": ("Distinct inpatient diagnosis groups", "count"),
    "size_states": ("States served", "count"),
    "size_counties": ("Counties served", "count"),
    "size_active_months": ("Months with claims", "count"),
    "size_total_claim_days": ("Total claim days", "count"),
    "rate_inpatient_share": ("Inpatient share of claims", "share"),
    "rate_claims_per_beneficiary": ("Claims per patient", "ratio"),
    "rate_max_claims_per_beneficiary": ("Most claims for one patient", "count"),
    "rate_claims_per_attending": ("Claims per attending physician", "ratio"),
    "rate_claims_per_active_month": ("Claims per active month", "ratio"),
    "rate_reimbursed_mean": ("Average reimbursement per claim", "money"),
    "rate_reimbursed_median": ("Median reimbursement per claim", "money"),
    "rate_reimbursed_std": ("Spread of reimbursement per claim", "money"),
    "rate_reimbursed_max": ("Largest single reimbursement", "money"),
    "rate_reimbursed_p90": ("90th-percentile reimbursement", "money"),
    "rate_inpatient_reimbursed_mean": ("Average inpatient reimbursement", "money"),
    "rate_outpatient_reimbursed_mean": ("Average outpatient reimbursement", "money"),
    "rate_deductible_mean": ("Average deductible per claim", "money"),
    "rate_deductible_missing": ("Claims with no deductible recorded", "share"),
    "rate_claim_days_mean": ("Average claim length", "days"),
    "rate_claim_days_max": ("Longest claim", "days"),
    "rate_outpatient_multi_day": ("Outpatient claims spanning several days", "share"),
    "rate_stay_days_mean": ("Average inpatient stay", "days"),
    "rate_diagnoses_per_claim": ("Diagnoses per claim", "ratio"),
    "rate_procedures_per_claim": ("Procedures per claim", "ratio"),
    "rate_any_procedure": ("Claims with a procedure", "share"),
    "rate_distinct_diagnoses_per_claim": ("Distinct primary diagnoses per claim", "ratio"),
    "rate_top_diagnosis_share": ("Claims with the most common diagnosis", "share"),
    "rate_top_beneficiary_share": ("Claims from the busiest patient", "share"),
    "rate_top_attending_share": ("Claims from the busiest physician", "share"),
    "rate_top_state_share": ("Claims from the main state", "share"),
    "rate_admit_diagnosis_present": ("Claims with an admission diagnosis", "share"),
    "rate_has_operating": ("Claims with an operating physician", "share"),
    "rate_has_other": ("Claims listing another physician", "share"),
    "rate_attending_missing": ("Claims without an attending physician", "share"),
    "rate_attending_is_operating": ("Claims where attending and operating physician match", "share"),
    "rate_weekend_start": ("Claims starting on a weekend", "share"),
    "rate_monthly_variation": ("Month-to-month variation in claims", "ratio"),
    "rate_duplicate_claims": ("Duplicate-looking claims", "share"),
    "mix_age_mean": ("Average patient age", "years"),
    "mix_dead_share": ("Claims for patients who died", "share"),
    "mix_renal_share": ("Claims for patients with end-stage renal disease", "share"),
    "mix_chronic_count_mean": ("Chronic conditions per patient", "ratio"),
    "mix_part_year_share": ("Claims for part-year enrollees", "share"),
    "mix_annual_inpatient_reimbursed_mean": ("Patients' annual inpatient reimbursement", "money"),
    "mix_annual_outpatient_reimbursed_mean": ("Patients' annual outpatient reimbursement", "money"),
    **{
        f"mix_{key}": (f"Claims for patients with {label}", "share")
        for key, label in _CHRONIC_LABELS.items()
    },
    "net_beneficiary_provider_count_mean": ("Providers seen by its patients", "ratio"),
    "net_attending_provider_count_mean": ("Providers its physicians bill for", "ratio"),
    "net_exclusive_beneficiary_share": ("Claims from patients seen nowhere else", "share"),
}


def format_value(feature: str, value: float) -> str:
    """Render a feature value in the unit a reviewer would use."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    kind = FEATURE_LABELS.get(feature, (feature, "ratio"))[1]
    if kind == "share":
        return f"{value:.0%}" if value >= 0.1 or value == 0 else f"{value:.1%}"
    if kind == "money":
        return f"${value:,.0f}"
    if kind == "count":
        return f"{value:,.0f}"
    if kind == "days":
        return f"{value:.0f} days" if float(value).is_integer() else f"{value:.1f} days"
    if kind == "years":
        return f"{value:.0f} years"
    return f"{value:.2f}"


def size_band_edges(size: np.ndarray, bands: int = SIZE_BANDS) -> np.ndarray:
    """Interior cut points that split ``size`` into equal-count bands."""
    return np.quantile(np.asarray(size, dtype=float), np.linspace(0, 1, bands + 1)[1:-1])


def assign_size_band(size: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Zero-based band index for each value, using cut points from ``size_band_edges``."""
    return np.searchsorted(edges, np.asarray(size, dtype=float), side="right")


def peer_reference(features: pd.DataFrame, target: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Median of every feature among providers not labelled fraud, per size band."""
    band = assign_size_band(features[SIZE_RULE_FEATURE].to_numpy(), edges)
    values = features.to_numpy(dtype=float)
    reference = np.full((len(edges) + 1, values.shape[1]), np.nan)
    for index in range(len(edges) + 1):
        rows = values[(band == index) & (np.asarray(target) == 0)]
        if len(rows):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                reference[index] = np.nanmedian(rows, axis=0)
    return reference


def review_reasons(
    model: Any,
    rows: pd.DataFrame,
    reference: np.ndarray,
    edges: np.ndarray,
    top_n: int = 3,
    minimum_drop: float = 0.01,
) -> list[dict[str, Any]]:
    """Explain each score by the figures that most separate a provider from its peers.

    For every feature, the provider's value is replaced by the median of providers not
    labelled fraud in the same size band, and the fall in the model's score is recorded.
    The features with the largest falls (at least ``minimum_drop``) are the reasons.
    """
    values = rows.to_numpy(dtype=float)
    base = model.predict_proba(rows)[:, 1]
    bands = assign_size_band(rows[SIZE_RULE_FEATURE].to_numpy(), edges)
    positions = np.arange(values.shape[1])
    explained = []
    for row in range(len(rows)):
        typical = reference[bands[row]]
        trial = np.repeat(values[row : row + 1], values.shape[1], axis=0)
        replacement = np.where(np.isnan(typical), values[row], typical)
        trial[positions, positions] = replacement
        changed = model.predict_proba(pd.DataFrame(trial, columns=rows.columns))[:, 1]
        drops = base[row] - changed
        order = np.argsort(-drops, kind="stable")
        reasons = []
        for column in order[:top_n]:
            if drops[column] < minimum_drop:
                break
            feature = rows.columns[column]
            reasons.append(
                {
                    "feature": feature,
                    "label": FEATURE_LABELS.get(feature, (feature, "ratio"))[0],
                    "value": float(values[row, column]),
                    "typical_for_size": float(typical[column]),
                    "value_text": format_value(feature, float(values[row, column])),
                    "typical_text": format_value(feature, float(typical[column])),
                    "score_drop": float(drops[column]),
                }
            )
        explained.append(
            {
                "provider": str(rows.index[row]),
                "score": float(base[row]),
                "size_band": int(bands[row]) + 1,
                "reasons": reasons,
            }
        )
    return explained


def summarize_reasons(
    explained: list[dict[str, Any]],
    labels: np.ndarray,
    in_size_rule_queue: np.ndarray,
    dropped_labels: np.ndarray,
    examples: int = 5,
) -> dict[str, Any]:
    """Count reasons across the model's queue and compare it with the size rule's queue.

    ``in_size_rule_queue`` marks queue members that ranking by total reimbursement would also
    review; ``dropped_labels`` are the labels of providers that rule would review but the model
    does not. Examples are the highest-scored providers the size rule would have missed.
    """
    first = Counter(item["reasons"][0]["label"] for item in explained if item["reasons"])
    anywhere = Counter(reason["label"] for item in explained for reason in item["reasons"])
    added = [
        {**item, "fraud_labelled": bool(label)}
        for item, label, shared in zip(explained, labels, in_size_rule_queue, strict=True)
        if not shared
    ]
    return {
        "queue": len(explained),
        "with_reasons": sum(1 for item in explained if item["reasons"]),
        "first_reason_counts": dict(first.most_common(8)),
        "top_three_reason_counts": dict(anywhere.most_common(8)),
        "added_beyond_size_rule": len(added),
        "added_fraud_labelled": sum(item["fraud_labelled"] for item in added),
        "dropped_from_size_rule": int(len(dropped_labels)),
        "dropped_fraud_labelled": int(np.sum(dropped_labels)),
        "examples_added_beyond_size_rule": sorted(added, key=lambda item: -item["score"])[
            :examples
        ],
    }


def split_providers(
    target: pd.Series,
    holdout_fraction: float = HOLDOUT_FRACTION,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified provider split; returns sorted positional indices (development, holdout)."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=holdout_fraction, random_state=seed)
    development, holdout = next(splitter.split(np.zeros(len(target)), target.to_numpy()))
    return np.sort(development), np.sort(holdout)


def build_gradient_boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**MODEL_PARAMETERS)


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def build_logistic() -> Pipeline:
    return Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(_signed_log)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=5000)),
        ]
    )


def capacity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    fractions: Sequence[float] = REVIEW_BUDGETS,
) -> list[dict[str, float]]:
    """Positives found when the highest-scored share of rows is reviewed (stable tie order)."""
    y = np.asarray(y_true, dtype=int)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    rows = []
    for fraction in fractions:
        capacity = max(1, int(round(len(y) * fraction)))
        found = int(y[order[:capacity]].sum())
        rows.append(
            {
                "fraction": float(fraction),
                "capacity": capacity,
                "positives_found": found,
                "positive_capture": float(found / y.sum()),
                "lift_vs_random": float(found / capacity / y.mean()),
            }
        )
    return rows


def within_band_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    size: np.ndarray,
    bands: int = SIZE_BANDS,
) -> float:
    """ROC-AUC that only compares fraud and non-fraud providers in the same size band.

    Providers are cut into equal-count bands by ``size``. Each band's AUC is weighted by its
    number of fraud/non-fraud pairs, so the result answers: among providers that bill about
    the same amount, how often is the fraud provider ranked higher?
    """
    y = np.asarray(y_true, dtype=int)
    ranked = pd.Series(np.asarray(size, dtype=float)).rank(method="first")
    band = pd.qcut(ranked, bands, labels=False).to_numpy()
    weighted = 0.0
    pairs = 0.0
    for value in range(bands):
        mask = band == value
        positives = int(y[mask].sum())
        negatives = int(mask.sum()) - positives
        if positives == 0 or negatives == 0:
            continue
        weighted += roc_auc_score(y[mask], np.asarray(scores)[mask]) * positives * negatives
        pairs += positives * negatives
    if pairs == 0:
        raise ValueError("No size band contains both classes")
    return float(weighted / pairs)


def summarize_scores(y_true: np.ndarray, scores: np.ndarray, size: np.ndarray) -> dict[str, Any]:
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "within_size_band_roc_auc": within_band_auc(y_true, scores, size),
        "capacity_curve": capacity_curve(y_true, scores),
    }


def _top_ten(y_true: np.ndarray, scores: np.ndarray) -> tuple[int, float]:
    row = capacity_curve(y_true, scores, [0.10])[0]
    return int(row["positives_found"]), float(row["lift_vs_random"])


def bootstrap_holdout(
    y_true: np.ndarray,
    champion: np.ndarray,
    rule: np.ndarray,
    size: np.ndarray,
    repetitions: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Paired bootstrap over holdout providers for the champion and the size rule."""
    y = np.asarray(y_true, dtype=int)
    random = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {
        "roc_auc": [],
        "top_10_lift": [],
        "roc_auc_gain_vs_size_rule": [],
        "top_10_extra_found_vs_size_rule": [],
        "within_band_auc_gain_vs_size_rule": [],
    }
    for _ in range(repetitions):
        index = random.integers(0, len(y), len(y))
        sampled = y[index]
        if np.unique(sampled).size < 2:
            continue
        first, second, sampled_size = champion[index], rule[index], size[index]
        champion_found, champion_lift = _top_ten(sampled, first)
        rule_found, _ = _top_ten(sampled, second)
        champion_auc = roc_auc_score(sampled, first)
        samples["roc_auc"].append(float(champion_auc))
        samples["top_10_lift"].append(champion_lift)
        samples["roc_auc_gain_vs_size_rule"].append(
            float(champion_auc - roc_auc_score(sampled, second))
        )
        samples["top_10_extra_found_vs_size_rule"].append(float(champion_found - rule_found))
        samples["within_band_auc_gain_vs_size_rule"].append(
            within_band_auc(sampled, first, sampled_size)
            - within_band_auc(sampled, second, sampled_size)
        )
    summary: dict[str, Any] = {"repetitions": len(samples["roc_auc"])}
    for name, values in samples.items():
        array = np.asarray(values)
        summary[name] = {
            "95_ci": [float(value) for value in np.percentile(array, [2.5, 97.5])],
            "share_not_above_zero": float((array <= 0).mean()),
        }
    return summary


def development_cross_validation(
    features: pd.DataFrame,
    target: np.ndarray,
    folds: int = 5,
    repeats: int = 3,
) -> dict[str, Any]:
    """Score the fixed specification with repeated stratified CV on development providers."""
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=RANDOM_SEED)
    out_of_fold = np.zeros((repeats, len(target)))
    for split_index, (train_index, test_index) in enumerate(splitter.split(features, target)):
        model = build_gradient_boosting()
        model.fit(features.iloc[train_index], target[train_index])
        out_of_fold[split_index // folds, test_index] = model.predict_proba(
            features.iloc[test_index]
        )[:, 1]
    aucs = [float(roc_auc_score(target, row)) for row in out_of_fold]
    lifts = [_top_ten(target, row)[1] for row in out_of_fold]
    return {
        "folds": folds,
        "repeats": repeats,
        "roc_auc_mean": float(np.mean(aucs)),
        "top_10_lift_mean": float(np.mean(lifts)),
    }


def run_benchmark(
    data_dir: Path,
    bootstrap_repetitions: int = 2000,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    digests = verify_files(data_dir) if verify_checksums else {}
    target, beneficiaries, claims = load_tables(data_dir)
    features = provider_features(claims, beneficiaries, target.index)
    y = target.to_numpy()
    development, holdout = split_providers(target)
    x_dev, y_dev = features.iloc[development], y[development]
    x_hold, y_hold = features.iloc[holdout], y[holdout]
    size = x_hold[SIZE_RULE_FEATURE].to_numpy()
    size_only = size_columns(features.columns)

    scores: dict[str, np.ndarray] = {SIZE_RULE: size}
    fitted = {
        "gradient_boosting_size_features": (build_gradient_boosting(), size_only),
        "logistic_all_features": (build_logistic(), list(features.columns)),
        CHAMPION: (build_gradient_boosting(), list(features.columns)),
    }
    for name, (model, columns) in fitted.items():
        model.fit(x_dev[columns], y_dev)
        scores[name] = model.predict_proba(x_hold[columns])[:, 1]

    starts = _dates(claims["ClaimStartDt"])
    capacity = capacity_curve(y_hold, size, [0.10])[0]["capacity"]
    ceiling_lift = min(int(y_hold.sum()), capacity) / capacity / y_hold.mean()
    edges = size_band_edges(x_dev[SIZE_RULE_FEATURE].to_numpy())
    queue = np.argsort(-scores[CHAMPION], kind="stable")[:capacity]
    rule_queue = np.argsort(-size, kind="stable")[:capacity]
    in_rule_queue = np.isin(queue, rule_queue)
    dropped = np.setdiff1d(rule_queue, queue)
    explained = review_reasons(
        fitted[CHAMPION][0],
        x_hold.iloc[queue],
        peer_reference(x_dev, y_dev, edges),
        edges,
    )
    return {
        "benchmark": "medicare_style_provider_fraud_ranking",
        "benchmark_version": "1.1",
        "provenance": {
            "source": SOURCE_URL,
            "public_mirrors_checked": list(PUBLIC_MIRRORS),
            "sha256_without_carriage_returns": digests,
            "redistributed_in_repository": False,
            "label_documentation": (
                "Provider-level PotentialFraud labels as published; the label process is not "
                "documented in the files."
            ),
        },
        "dataset": {
            "providers": int(len(target)),
            "fraud_providers": int(y.sum()),
            "fraud_rate": float(y.mean()),
            "claims": int(len(claims)),
            "inpatient_claims": int(claims["is_inpatient"].sum()),
            "outpatient_claims": int((claims["is_inpatient"] == 0).sum()),
            "beneficiaries": int(beneficiaries["BeneID"].nunique()),
            "claim_start_range": [str(starts.min().date()), str(starts.max().date())],
        },
        "method": {
            "unit": "provider",
            "split": "stratified random provider split",
            "holdout_fraction": HOLDOUT_FRACTION,
            "random_seed": RANDOM_SEED,
            "development_providers": int(len(development)),
            "development_fraud_providers": int(y_dev.sum()),
            "holdout_providers": int(len(holdout)),
            "holdout_fraud_providers": int(y_hold.sum()),
            "feature_count": int(features.shape[1]),
            "size_feature_count": len(size_only),
            "excluded_patient_demographics": ["patient sex", "patient race"],
            "champion": CHAMPION,
            "champion_parameters": MODEL_PARAMETERS,
            "selection": (
                "Specification fixed on development-provider cross-validation and frozen before "
                "the holdout was scored once."
            ),
            "size_band_count": SIZE_BANDS,
            "test_set_tuning": False,
            "resampling": False,
            "forward_in_time": False,
        },
        "development_cross_validation": development_cross_validation(x_dev, y_dev),
        "holdout": {
            "top_10_ceiling_lift": float(ceiling_lift),
            "models": {name: summarize_scores(y_hold, scores[name], size) for name in COMPARISONS},
            "paired_bootstrap_champion_vs_size_rule": bootstrap_holdout(
                y_hold, scores[CHAMPION], scores[SIZE_RULE], size, bootstrap_repetitions
            ),
            "review_reasons": {
                "method": (
                    "For each provider in the top-10% queue, every feature is replaced by the "
                    "median of development providers not labelled fraud in the same "
                    "total-reimbursement band; reasons are the replacements that lower the "
                    "score most (at least 0.01)."
                ),
                **summarize_reasons(explained, y_hold[queue], in_rule_queue, y_hold[dropped]),
            },
        },
    }
