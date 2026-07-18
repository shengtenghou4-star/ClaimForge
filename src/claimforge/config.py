from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    test_size: float = 0.25
    false_negative_cost: float = 8.0
    false_positive_cost: float = 1.0
    max_iter: int = 220
    learning_rate: float = 0.08
    max_leaf_nodes: int = 31


@dataclass(frozen=True)
class RiskConfig:
    severity_inflation: float = 0.12
    claim_frequency_shock: float = 0.08
    fraud_leakage_shock: float = 0.18


@dataclass(frozen=True)
class AppConfig:
    seed: int = 42
    training: TrainingConfig = TrainingConfig()
    risk: RiskConfig = RiskConfig()


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping")
    return value


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        return AppConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig(
        seed=int(raw.get("seed", 42)),
        training=TrainingConfig(**_section(raw, "training")),
        risk=RiskConfig(**_section(raw, "risk")),
    )
