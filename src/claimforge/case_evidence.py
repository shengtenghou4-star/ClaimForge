from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_payload(payload: Mapping[str, Any]) -> tuple[str, str]:
    cleaned = dict(payload)
    cleaned.pop("fraud_label", None)
    encoded = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return encoded, digest


class EvidenceStore:
    """Immutable scored-claim snapshots and adjudicated feedback in the case database."""

    def __init__(self, path: str | Path = "artifacts/claimforge.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialise(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS case_evidence (
                    case_id TEXT PRIMARY KEY REFERENCES cases(id) ON DELETE CASCADE,
                    claim_id TEXT NOT NULL,
                    model_version TEXT,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_case_evidence_claim
                    ON case_evidence(claim_id);
                CREATE INDEX IF NOT EXISTS idx_case_evidence_model
                    ON case_evidence(model_version);
                """
            )

    def put(
        self,
        *,
        case_id: str,
        claim_id: str,
        payload: Mapping[str, Any],
        model_version: str | None,
        source: str = "api",
    ) -> dict[str, Any]:
        encoded, digest = _canonical_payload(payload)
        created_at = _now()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO case_evidence(
                    case_id, claim_id, model_version, source,
                    payload_json, payload_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    claim_id,
                    model_version,
                    source,
                    encoded,
                    digest,
                    created_at,
                ),
            )
            row = connection.execute(
                "SELECT * FROM case_evidence WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise RuntimeError("Evidence insert failed")
            result = dict(row)
            result["payload"] = json.loads(result.pop("payload_json"))
            result["created"] = cursor.rowcount == 1
            return result

    def get(self, case_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM case_evidence WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"No evidence snapshot for case: {case_id}")
            result = dict(row)
            result["payload"] = json.loads(result.pop("payload_json"))
            return result

    def feedback_records(self) -> list[dict[str, Any]]:
        """Return only adjudicated cases with conservative deterministic labels."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.id AS case_id,
                    c.claim_id,
                    c.status,
                    c.disposition,
                    c.fraud_probability AS original_model_probability,
                    c.claim_amount,
                    c.expected_net_value,
                    c.assignee,
                    c.updated_at AS adjudicated_at,
                    e.model_version,
                    e.source,
                    e.payload_json,
                    e.payload_sha256
                FROM cases c
                JOIN case_evidence e ON e.case_id = c.id
                WHERE c.status IN ('cleared', 'recovered', 'closed')
                  AND (
                    c.status IN ('cleared', 'recovered')
                    OR c.disposition IN ('suspected_fraud', 'legitimate')
                  )
                ORDER BY c.updated_at
                """
            ).fetchall()

        records: list[dict[str, Any]] = []
        for row in rows:
            record = dict(row)
            positive = record["status"] == "recovered" or record["disposition"] == "suspected_fraud"
            negative = record["status"] == "cleared" or record["disposition"] == "legitimate"
            if positive == negative:
                continue
            payload = json.loads(record.pop("payload_json"))
            payload.pop("fraud_label", None)
            records.append(
                {
                    **payload,
                    "adjudicated_label": int(positive),
                    "case_id": record["case_id"],
                    "claim_id": record["claim_id"],
                    "label_source": record["status"],
                    "disposition": record["disposition"],
                    "original_model_probability": record["original_model_probability"],
                    "model_version": record["model_version"],
                    "evidence_source": record["source"],
                    "payload_sha256": record["payload_sha256"],
                    "adjudicated_at": record["adjudicated_at"],
                }
            )
        return records

    def feedback_summary(self) -> dict[str, Any]:
        records = self.feedback_records()
        if not records:
            return {
                "adjudicated_cases": 0,
                "positive_cases": 0,
                "negative_cases": 0,
                "positive_rate": 0.0,
                "model_versions": [],
            }
        labels = [int(record["adjudicated_label"]) for record in records]
        versions = sorted(
            {
                str(record["model_version"])
                for record in records
                if record.get("model_version")
            }
        )
        positives = sum(labels)
        return {
            "adjudicated_cases": len(records),
            "positive_cases": positives,
            "negative_cases": len(records) - positives,
            "positive_rate": round(positives / len(records), 6),
            "model_versions": versions,
        }

    def export_feedback(self, destination: str | Path) -> Path:
        records = self.feedback_records()
        if not records:
            raise ValueError("No adjudicated evidence is available for export")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(path, index=False)
        return path
