from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import TrainingConfig
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN, engineer_features

MODEL_VERSION = "claimforge-hgb-v2"


class ModelArtifactIntegrityError(OSError):
    """Raised before deserialization when a model artifact is missing trust evidence or changed."""


@dataclass
class ModelBundle:
    pipeline: Pipeline
    threshold: float
    metrics: dict[str, float | int]
    top_features: list[dict[str, float | str]]
    created_at: str
    model_version: str = MODEL_VERSION

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        features = engineer_features(frame)
        return self.pipeline.predict_proba(features)[:, 1]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame) >= self.threshold).astype(int)


def _pipeline(config: TrainingConfig, seed: int) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.0,
    )
    classifier = HistGradientBoostingClassifier(
        learning_rate=config.learning_rate,
        max_iter=config.max_iter,
        max_leaf_nodes=config.max_leaf_nodes,
        l2_regularization=0.5,
        class_weight="balanced",
        random_state=seed,
    )
    return Pipeline([("preprocess", preprocessor), ("classifier", classifier)])


def _optimal_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    false_negative_cost: float,
    false_positive_cost: float,
) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_cost = float("inf")
    for threshold in thresholds:
        prediction = probabilities >= threshold
        false_negative = np.sum((y_true == 1) & ~prediction)
        false_positive = np.sum((y_true == 0) & prediction)
        cost = false_negative_cost * false_negative + false_positive_cost * false_positive
        if cost < best_cost:
            best_cost = float(cost)
            best_threshold = float(threshold)
    return best_threshold


def _metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    prediction = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probabilities)), 4),
        "precision": round(float(precision_score(y_true, prediction, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, prediction, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, prediction, zero_division=0)), 4),
        "threshold": round(float(threshold), 4),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "validation_rows": int(len(y_true)),
        "fraud_rate": round(float(np.mean(y_true)), 4),
    }


def _feature_importance(
    pipeline: Pipeline,
    x_valid: pd.DataFrame,
    y_valid: np.ndarray,
    *,
    seed: int,
    top_n: int = 18,
) -> list[dict[str, float | str]]:
    result = permutation_importance(
        pipeline,
        x_valid,
        y_valid,
        scoring="average_precision",
        n_repeats=2,
        random_state=seed,
        n_jobs=1,
    )
    ranking = sorted(
        zip(x_valid.columns, result.importances_mean, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]
    return [
        {"feature": str(name), "importance": round(float(max(importance, 0.0)), 6)}
        for name, importance in ranking
    ]


def train_model(
    frame: pd.DataFrame,
    *,
    config: TrainingConfig | None = None,
    seed: int = 42,
) -> ModelBundle:
    """Validate a champion model, select its threshold, then refit on all available data."""

    config = config or TrainingConfig()
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Training data must include '{TARGET_COLUMN}'")
    y = frame[TARGET_COLUMN].astype(int).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("Training data must contain both fraud classes")
    x = engineer_features(frame)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x,
        y,
        test_size=config.test_size,
        random_state=seed,
        stratify=y,
    )

    validation_pipeline = _pipeline(config, seed)
    validation_pipeline.fit(x_train, y_train)
    validation_probabilities = validation_pipeline.predict_proba(x_valid)[:, 1]
    threshold = _optimal_threshold(
        y_valid,
        validation_probabilities,
        config.false_negative_cost,
        config.false_positive_cost,
    )
    metrics = _metrics(y_valid, validation_probabilities, threshold)
    top_features = _feature_importance(
        validation_pipeline,
        x_valid,
        y_valid,
        seed=seed,
    )

    production_pipeline = _pipeline(config, seed)
    production_pipeline.fit(x, y)
    return ModelBundle(
        pipeline=production_pipeline,
        threshold=threshold,
        metrics=metrics,
        top_features=top_features,
        created_at=datetime.now(UTC).isoformat(),
    )


def _checksum_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.sha256")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(bundle: ModelBundle, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination)
    _checksum_path(destination).write_text(
        f"{_sha256_file(destination)}  {destination.name}\n",
        encoding="utf-8",
    )
    return destination


def load_bundle(path: str | Path) -> ModelBundle:
    source = Path(path)
    checksum_path = _checksum_path(source)
    if not checksum_path.exists():
        raise ModelArtifactIntegrityError(
            f"Model checksum is missing: {checksum_path}. Regenerate the artifact with save_bundle()."
        )
    expected = checksum_path.read_text(encoding="utf-8").split()[0].strip().lower()
    actual = _sha256_file(source)
    if len(expected) != 64 or not hmac.compare_digest(expected, actual):
        raise ModelArtifactIntegrityError("Model artifact checksum verification failed")
    bundle: Any = joblib.load(source)  # nosec B301 -- SHA-256 verified local artifact
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Artifact is not a ClaimForge ModelBundle")
    return bundle
