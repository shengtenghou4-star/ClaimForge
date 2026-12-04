"""Test whether three extra feature families improve the provider model.

Runs on development providers only (5-fold x 3 cross-validation); the holdout is never
scored. A family counts as an improvement only if mean within-band ROC-AUC rises by at
least 0.02, overall ROC-AUC does not fall, and top-10% fraud found does not fall by more
than 2%. The bar was written before the first run.

Usage:
    python scripts/run_provider_feature_tests.py --data-dir path/to/train_files \
        --output docs/evidence/provider_feature_tests.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from claimforge import provider_benchmark as pb

MINIMUM_WITHIN_BAND_GAIN = 0.02
MAXIMUM_TOP_TEN_LOSS = 0.02


def provider_matrix(pairs: pd.DataFrame, index: pd.Series, binary: bool = True) -> sparse.csr_matrix:
    pairs = pairs.dropna()
    rows = index[pairs.iloc[:, 0]].to_numpy()
    columns, unique = pd.factorize(pairs.iloc[:, 1].astype(str))
    matrix = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, columns)), shape=(len(index), len(unique))
    )
    if binary:
        matrix.data[:] = 1.0
    return matrix


def code_profiles(claims: pd.DataFrame, providers: pd.Index) -> pd.DataFrame:
    """Diagnosis, diagnosis-group and procedure mix per provider, compressed with SVD."""
    index = pd.Series(np.arange(len(providers)), index=providers)

    def profile(long: pd.DataFrame, components: int, prefix: str) -> pd.DataFrame:
        long = long.dropna()
        long = long.assign(code=long["code"].astype(str))
        counts = long["code"].value_counts()
        long = long[long["code"].isin(counts[counts >= 20].index)]
        matrix = provider_matrix(long[["Provider", "code"]], index, binary=False)
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        totals[totals == 0] = 1
        values = TruncatedSVD(n_components=components, random_state=pb.RANDOM_SEED).fit_transform(
            sparse.diags(1 / totals) @ matrix
        )
        return pd.DataFrame(
            values, index=providers, columns=[f"{prefix}{i}" for i in range(components)]
        )

    def melt(columns: list[str]) -> pd.DataFrame:
        long = claims[["Provider", *columns]].melt(id_vars="Provider", value_name="code")
        return long[["Provider", "code"]]

    groups = claims.loc[claims["is_inpatient"] == 1, ["Provider", "DiagnosisGroupCode"]]
    return pd.concat(
        [
            profile(melt(pb.DIAGNOSIS_COLUMNS), 20, "code_diagnosis_"),
            profile(groups.rename(columns={"DiagnosisGroupCode": "code"}), 10, "code_group_"),
            profile(melt(pb.PROCEDURE_COLUMNS), 8, "code_procedure_"),
        ],
        axis=1,
    )


def billing_anomalies(
    claims: pd.DataFrame, beneficiaries: pd.DataFrame, providers: pd.Index
) -> pd.DataFrame:
    """Cost against peers, claims after death, overlapping stays and same-day repeats."""
    frame = claims.copy()
    for column, name in (
        ("ClaimStartDt", "start"),
        ("ClaimEndDt", "end"),
        ("AdmissionDt", "admitted"),
        ("DischargeDt", "discharged"),
    ):
        frame[name] = pd.to_datetime(frame[column], format="%m/%d/%Y", errors="coerce")
    death = pd.to_datetime(
        beneficiaries.set_index("BeneID")["DOD"], format="%m/%d/%Y", errors="coerce"
    )
    died = frame["BeneID"].map(death)
    frame["after_death"] = (died.notna() & (frame["start"] > died)).astype(float)
    inpatient = frame[frame["is_inpatient"] == 1].copy()
    outpatient = frame[frame["is_inpatient"] == 0].copy()
    group_median = inpatient.groupby("DiagnosisGroupCode")["InscClaimAmtReimbursed"].transform(
        "median"
    )
    inpatient["relative_cost"] = inpatient["InscClaimAmtReimbursed"] / group_median.replace(
        0, np.nan
    )
    diagnosis = outpatient.groupby("ClmDiagnosisCode_1")["InscClaimAmtReimbursed"]
    baseline = np.where(
        diagnosis.transform("size") >= 10,
        diagnosis.transform("median"),
        outpatient["InscClaimAmtReimbursed"].median(),
    )
    outpatient["relative_cost"] = outpatient["InscClaimAmtReimbursed"] / np.where(
        baseline > 0, baseline, np.nan
    )
    inpatient = inpatient.sort_values(["BeneID", "admitted"])
    previous_end = inpatient.groupby("BeneID")["discharged"].cummax()
    previous_end = previous_end.groupby(inpatient["BeneID"]).shift()
    reverse = inpatient.iloc[::-1]
    next_start = reverse.groupby("BeneID")["admitted"].cummin().groupby(reverse["BeneID"]).shift()
    next_start = next_start.reindex(inpatient.index)
    inpatient["overlap"] = (
        (inpatient["admitted"] <= previous_end) | (inpatient["discharged"] >= next_start)
    ).astype(float)
    stays = inpatient[["BeneID", "admitted", "discharged", "Provider"]].rename(
        columns={"Provider": "stay_provider"}
    )
    joined = outpatient[["ClaimID", "BeneID", "start", "Provider"]].merge(stays, on="BeneID")
    during = joined[
        (joined["start"] >= joined["admitted"])
        & (joined["start"] <= joined["discharged"])
        & (joined["Provider"] != joined["stay_provider"])
    ]["ClaimID"].unique()
    outpatient["during_other_stay"] = outpatient["ClaimID"].isin(during).astype(float)
    frame["same_day"] = frame.duplicated(["Provider", "BeneID", "start"], keep=False).astype(float)

    def share_above(threshold: float):
        return lambda values: float((values > threshold).mean())

    out = pd.DataFrame(index=providers)
    out["anomaly_after_death"] = frame.groupby("Provider")["after_death"].mean()
    out["anomaly_inpatient_cost"] = inpatient.groupby("Provider")["relative_cost"].mean()
    out["anomaly_inpatient_cost_over_2x"] = inpatient.groupby("Provider")["relative_cost"].apply(
        share_above(2)
    )
    out["anomaly_outpatient_cost"] = outpatient.groupby("Provider")["relative_cost"].mean()
    out["anomaly_outpatient_cost_over_3x"] = outpatient.groupby("Provider")[
        "relative_cost"
    ].apply(share_above(3))
    out["anomaly_overlapping_stays"] = inpatient.groupby("Provider")["overlap"].mean()
    out["anomaly_outpatient_during_other_stay"] = outpatient.groupby("Provider")[
        "during_other_stay"
    ].mean()
    out["anomaly_same_day_repeats"] = frame.groupby("Provider")["same_day"].mean()
    return out


def network_links(claims: pd.DataFrame, providers: pd.Index) -> dict[str, sparse.csr_matrix]:
    """Provider-to-provider link weights through shared physicians and shared patients."""
    index = pd.Series(np.arange(len(providers)), index=providers)
    physicians = (
        claims[["Provider", "AttendingPhysician", "OperatingPhysician", "OtherPhysician"]]
        .melt(id_vars="Provider", value_name="physician")[["Provider", "physician"]]
        .drop_duplicates()
    )
    patients = claims[["Provider", "BeneID"]].drop_duplicates()
    links = {}
    for name, pairs in (("physician", physicians), ("patient", patients)):
        matrix = provider_matrix(pairs, index)
        weights = (matrix @ matrix.T).tocsr().astype(float)
        weights.setdiag(0)
        weights.eliminate_zeros()
        links[name] = weights
    return links


def network_degrees(links: dict[str, sparse.csr_matrix], providers: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=providers)
    for name, weights in links.items():
        out[f"network_{name}_links"] = np.asarray((weights > 0).sum(axis=1)).ravel()
        out[f"network_{name}_weight"] = np.log1p(np.asarray(weights.sum(axis=1)).ravel())
    return out


def known_fraud_neighbours(
    links: dict[str, sparse.csr_matrix],
    labels: np.ndarray,
    training: np.ndarray,
    providers: pd.Index,
) -> pd.DataFrame:
    """Share of linked providers already known as fraud, reading training-fold labels only."""
    known = training.astype(float)
    fraud = labels * known
    out = pd.DataFrame(index=providers)
    for name, weights in links.items():
        denominator = weights @ known
        out[f"neighbour_{name}_fraud_share"] = np.where(
            denominator > 0, (weights @ fraud) / np.where(denominator > 0, denominator, 1), np.nan
        )
        out[f"neighbour_{name}_known_fraud"] = (weights > 0).astype(float) @ fraud
    return out


def run(data_dir: Path) -> dict[str, Any]:
    pb.verify_files(data_dir)
    target, beneficiaries, claims = pb.load_tables(data_dir)
    providers = target.index
    base = pb.provider_features(claims, beneficiaries, providers)
    labels = target.to_numpy()
    development, _ = pb.split_providers(target)
    families = {
        "codes": code_profiles(claims, providers),
        "anomalies": billing_anomalies(claims, beneficiaries, providers),
    }
    links = network_links(claims, providers)
    families["network"] = network_degrees(links, providers)
    variants: dict[str, tuple[tuple[str, ...], bool]] = {
        "current model": ((), False),
        "+ diagnosis and procedure code mix": (("codes",), False),
        "+ billing anomalies": (("anomalies",), False),
        "+ physician and patient network": (("network",), True),
        "+ all three": (("codes", "anomalies", "network"), True),
    }
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=pb.RANDOM_SEED)
    y = labels[development]
    size = base[pb.SIZE_RULE_FEATURE].to_numpy()[development]
    out_of_fold = {name: np.zeros((3, len(development))) for name in variants}
    for split, (train, test) in enumerate(splitter.split(np.zeros(len(development)), y)):
        training = np.zeros(len(providers), dtype=bool)
        training[development[train]] = True
        neighbours = known_fraud_neighbours(links, labels, training, providers)
        for name, (names, with_neighbours) in variants.items():
            frames = [base, *(families[item] for item in names)]
            if with_neighbours:
                frames.append(neighbours)
            features = pd.concat(frames, axis=1)
            model = pb.build_gradient_boosting()
            model.fit(features.iloc[development[train]], y[train])
            out_of_fold[name][split // 5, test] = model.predict_proba(
                features.iloc[development[test]]
            )[:, 1]

    def summary(scores: np.ndarray) -> dict[str, float]:
        return {
            "roc_auc": float(np.mean([roc_auc_score(y, row) for row in scores])),
            "within_size_band_roc_auc": float(
                np.mean([pb.within_band_auc(y, row, size) for row in scores])
            ),
            "top_10_found": float(
                np.mean([pb.capacity_curve(y, row, [0.10])[0]["positives_found"] for row in scores])
            ),
        }

    results = {name: summary(scores) for name, scores in out_of_fold.items()}
    reference = dict(results["current model"])
    for name, values in results.items():
        values["within_band_gain"] = values["within_size_band_roc_auc"] - reference[
            "within_size_band_roc_auc"
        ]
        if name == "current model":
            continue
        values["improves"] = bool(
            values["within_band_gain"] >= MINIMUM_WITHIN_BAND_GAIN
            and values["roc_auc"] >= reference["roc_auc"]
            and values["top_10_found"] >= reference["top_10_found"] * (1 - MAXIMUM_TOP_TEN_LOSS)
        )
    return {
        "scope": "Development providers only; the holdout is not scored.",
        "development_providers": int(len(development)),
        "development_fraud_providers": int(y.sum()),
        "cross_validation": {"folds": 5, "repeats": 3, "random_seed": pb.RANDOM_SEED},
        "bar": {
            "minimum_within_band_gain": MINIMUM_WITHIN_BAND_GAIN,
            "roc_auc_may_not_fall": True,
            "maximum_top_10_loss": MAXIMUM_TOP_TEN_LOSS,
        },
        "variants": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/provider_feature_tests.json")
    )
    arguments = parser.parse_args()
    results = run(arguments.data_dir)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, values in results["variants"].items():
        print(
            f"{name:40s} ROC-AUC {values['roc_auc']:.4f}  "
            f"within-band {values['within_size_band_roc_auc']:.4f}  "
            f"top-10% found {values['top_10_found']:.1f}  improves={values.get('improves', 'reference')}"
        )


if __name__ == "__main__":
    main()
