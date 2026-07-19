from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class EvidenceConflict(RuntimeError):
    """Raised when an existing evidence snapshot is silently overwritten."""


class EvidenceIntegrityError(RuntimeError):
    """Raised when persisted evidence no longer matches its recorded digest."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_payload(payload: Mapping[str, Any]) -> tuple[str, str]:
    cleaned = dict(payload)
    cleaned.pop("fraud_label", None)
    encoded = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    return encoded, digest


def _digest_encoded_payload(encoded: str) -> str:
    payload = json.loads(encoded)
    canonical, digest = _canonical_payload(payload)
    if canonical != encoded:
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest


class EvidenceStore:
    """Append-only scored-claim snapshots and conservative adjudication feedback."""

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

    @staticmethod
    def _install_append_only_trigger(
        connection: sqlite3.Connection,
        *,
        table: str,
        operation: str,
    ) -> None:
        trigger = f"claimforge_block_{table}_{operation.lower()}"
        connection.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS {trigger}
            BEFORE {operation} ON {table}
            BEGIN
                SELECT RAISE(ABORT, '{table} is append-only');
            END;
            """
        )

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
            tables = {
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            for operation in ("UPDATE", "DELETE"):
                self._install_append_only_trigger(
                    connection,
                    table="case_evidence",
                    operation=operation,
                )
            for table in ("audit_events", "case_notes"):
                if table in tables:
                    for operation in ("UPDATE", "DELETE"):
                        self._install_append_only_trigger(
                            connection,
                            table=table,
                            operation=operation,
                        )

    @staticmethod
    def _normalise(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        return result

    @staticmethod
    def _assert_row_integrity(row: sqlite3.Row) -> None:
        actual = _digest_encoded_payload(str(row["payload_json"]))
        expected = str(row["payload_sha256"])
        if not hmac.compare_digest(actual, expected):
            raise EvidenceIntegrityError(
                f"Evidence digest mismatch for case {row['case_id']}: expected {expected}, got {actual}"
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
            self._assert_row_integrity(row)
            created = cursor.rowcount == 1
            if not created:
                immutable_fields = {
                    "claim_id": claim_id,
                    "model_version": model_version,
                    "source": source,
                    "payload_sha256": digest,
                }
                conflicts = [
                    key
                    for key, expected in immutable_fields.items()
                    if row[key] != expected
                ]
                if conflicts:
                    raise EvidenceConflict(
                        "Conflicting immutable evidence for "
                        f"{case_id}: {', '.join(sorted(conflicts))}"
                    )
            result = self._normalise(row)
            result["created"] = created
            result["integrity_valid"] = True
            return result

    def get(self, case_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM case_evidence WHERE case_id = ?", (case_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"No evidence snapshot for case: {case_id}")
            self._assert_row_integrity(row)
            result = self._normalise(row)
            result["integrity_valid"] = True
            return result

    def integrity_report(self) -> dict[str, Any]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM case_evidence ORDER BY created_at"
            ).fetchall()
            trigger_rows = connection.execute(
                """
                SELECT name FROM sqlite_master
                WHERE type = 'trigger' AND name LIKE 'claimforge_block_%'
                ORDER BY name
                """
            ).fetchall()
        invalid: list[str] = []
        for row in rows:
            try:
                self._assert_row_integrity(row)
            except EvidenceIntegrityError:
                invalid.append(str(row["case_id"]))
        triggers = [str(row["name"]) for row in trigger_rows]
        required = {
            "claimforge_block_case_evidence_update",
            "claimforge_block_case_evidence_delete",
            "claimforge_block_audit_events_update",
            "claimforge_block_audit_events_delete",
        }
        missing = sorted(required - set(triggers))
        return {
            "evidence_records": len(rows),
            "invalid_case_ids": invalid,
            "append_only_triggers": triggers,
            "missing_required_triggers": missing,
            "status": "passed" if not invalid and not missing else "failed",
        }

    def feedback_records(self) -> list[dict[str, Any]]:
        """Return only strongly adjudicated cases with deterministic labels."""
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
                WHERE
                    (c.status = 'recovered' AND c.disposition = 'suspected_fraud')
                    OR
                    (c.status = 'cleared' AND c.disposition = 'legitimate')
                ORDER BY c.updated_at
                """
            ).fetchall()

        records: list[dict[str, Any]] = []
        for row in rows:
            self._assert_row_integrity(row)
            record = dict(row)
            positive = record["status"] == "recovered"
            payload = json.loads(record.pop("payload_json"))
            payload.pop("fraud_label", None)
            records.append(
                {
                    **payload,
                    "adjudicated_label": int(positive),
                    "case_id": record["case_id"],
                    "claim_id": record["claim_id"],
                    "label_source": f"{record['status']}:{record['disposition']}",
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
        integrity = self.integrity_report()
        if not records:
            return {
                "adjudicated_cases": 0,
                "positive_cases": 0,
                "negative_cases": 0,
                "positive_rate": 0.0,
                "model_versions": [],
                "label_policy": "recovered+suspected_fraud or cleared+legitimate",
                "integrity_status": integrity["status"],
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
            "label_policy": "recovered+suspected_fraud or cleared+legitimate",
            "integrity_status": integrity["status"],
        }

    def export_feedback(self, destination: str | Path) -> Path:
        records = self.feedback_records()
        if not records:
            raise ValueError("No strongly adjudicated evidence is available for export")
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(path, index=False)
        return path
