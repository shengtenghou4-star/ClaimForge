from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CASE_STATUSES = (
    "new",
    "triaged",
    "investigating",
    "referred",
    "cleared",
    "recovered",
    "closed",
)

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "new": {"triaged", "closed"},
    "triaged": {"investigating", "cleared", "closed"},
    "investigating": {"referred", "cleared", "closed"},
    "referred": {"recovered", "cleared", "closed"},
    "cleared": {"closed", "investigating"},
    "recovered": {"closed"},
    "closed": {"triaged"},
}

DISPOSITIONS = (
    "not_set",
    "suspected_fraud",
    "legitimate",
    "duplicate",
    "insufficient_evidence",
    "settled",
)


class CaseworkError(RuntimeError):
    pass


class CaseNotFound(CaseworkError):
    pass


class InvalidTransition(CaseworkError):
    pass


class VersionConflict(CaseworkError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _decode_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _normalise_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    if "reason_codes" in result:
        result["reason_codes"] = _decode_json(result["reason_codes"], [])
    for key in ("before_state", "after_state"):
        if key in result:
            result[key] = _decode_json(result[key], None)
    return result


class CaseStore:
    """SQLite-backed investigation workflow with optimistic locking and audit history."""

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
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    id TEXT PRIMARY KEY,
                    claim_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL DEFAULT 3,
                    fraud_probability REAL NOT NULL,
                    claim_amount REAL NOT NULL,
                    expected_net_value REAL NOT NULL,
                    risk_band TEXT NOT NULL,
                    reason_codes TEXT NOT NULL,
                    assignee TEXT,
                    disposition TEXT NOT NULL DEFAULT 'not_set',
                    due_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    CHECK (status IN ('new','triaged','investigating','referred','cleared','recovered','closed')),
                    CHECK (priority BETWEEN 1 AND 5),
                    CHECK (fraud_probability BETWEEN 0 AND 1),
                    CHECK (claim_amount >= 0),
                    CHECK (disposition IN ('not_set','suspected_fraud','legitimate','duplicate','insufficient_evidence','settled'))
                );

                CREATE TABLE IF NOT EXISTS case_notes (
                    id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
                    author TEXT NOT NULL,
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    before_state TEXT,
                    after_state TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_cases_status ON cases(status);
                CREATE INDEX IF NOT EXISTS idx_cases_assignee ON cases(assignee);
                CREATE INDEX IF NOT EXISTS idx_cases_updated ON cases(updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_events(case_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_notes_case ON case_notes(case_id, created_at DESC);
                """
            )

    @staticmethod
    def _validate_seed(seed: Mapping[str, Any]) -> None:
        required = {
            "claim_id",
            "fraud_probability",
            "claim_amount",
            "expected_net_value",
            "risk_band",
        }
        missing = required - set(seed)
        if missing:
            raise ValueError(f"Missing case fields: {', '.join(sorted(missing))}")
        probability = float(seed["fraud_probability"])
        if not 0 <= probability <= 1:
            raise ValueError("fraud_probability must be between zero and one")
        if float(seed["claim_amount"]) < 0:
            raise ValueError("claim_amount cannot be negative")
        priority = int(seed.get("priority", 3))
        if priority not in range(1, 6):
            raise ValueError("priority must be between 1 and 5")

    @staticmethod
    def _case_by_id(connection: sqlite3.Connection, case_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
        if row is None:
            raise CaseNotFound(f"Unknown case: {case_id}")
        return row

    @staticmethod
    def _write_audit(
        connection: sqlite3.Connection,
        *,
        case_id: str,
        actor: str,
        action: str,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO audit_events(case_id, actor, action, before_state, after_state, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                actor,
                action,
                json.dumps(before, default=str) if before is not None else None,
                json.dumps(after, default=str) if after is not None else None,
                _now(),
            ),
        )

    def create_case(self, seed: Mapping[str, Any], *, actor: str = "system") -> dict[str, Any]:
        self._validate_seed(seed)
        case_id = str(seed.get("id") or f"CASE-{uuid.uuid4().hex[:12].upper()}")
        timestamp = _now()
        reason_codes = seed.get("reason_codes", [])
        if isinstance(reason_codes, str):
            reason_codes = [reason_codes]
        values = (
            case_id,
            str(seed["claim_id"]),
            str(seed.get("status", "new")),
            int(seed.get("priority", 3)),
            float(seed["fraud_probability"]),
            float(seed["claim_amount"]),
            float(seed["expected_net_value"]),
            str(seed["risk_band"]),
            json.dumps(reason_codes, default=str),
            seed.get("assignee"),
            str(seed.get("disposition", "not_set")),
            seed.get("due_at"),
            timestamp,
            timestamp,
        )
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO cases(
                    id, claim_id, status, priority, fraud_probability, claim_amount,
                    expected_net_value, risk_band, reason_codes, assignee, disposition,
                    due_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                values,
            )
            row = self._case_by_id(connection, case_id)
            case = _normalise_row(row)
            self._write_audit(
                connection,
                case_id=case_id,
                actor=actor,
                action="case_created",
                before=None,
                after=case,
            )
            return case

    def bulk_create(
        self,
        seeds: Iterable[Mapping[str, Any]],
        *,
        actor: str = "system",
        skip_duplicates: bool = True,
    ) -> dict[str, Any]:
        created: list[dict[str, Any]] = []
        duplicates: list[str] = []
        for seed in seeds:
            try:
                created.append(self.create_case(seed, actor=actor))
            except sqlite3.IntegrityError:
                if not skip_duplicates:
                    raise
                duplicates.append(str(seed.get("claim_id", "unknown")))
        return {"created": created, "duplicates": duplicates}

    def get_case(self, case_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            case = _normalise_row(self._case_by_id(connection, case_id))
            notes = connection.execute(
                "SELECT * FROM case_notes WHERE case_id = ? ORDER BY created_at DESC",
                (case_id,),
            ).fetchall()
            case["notes"] = [_normalise_row(row) for row in notes]
            return case

    def list_cases(
        self,
        *,
        status: str | None = None,
        assignee: str | None = None,
        risk_band: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if status is not None and status not in CASE_STATUSES:
            raise ValueError(f"Unknown status: {status}")
        clauses: list[str] = []
        parameters: list[Any] = []
        if status:
            clauses.append("status = ?")
            parameters.append(status)
        if assignee:
            clauses.append("assignee = ?")
            parameters.append(assignee)
        if risk_band:
            clauses.append("risk_band = ?")
            parameters.append(risk_band)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        parameters.extend([max(1, min(limit, 1000)), max(offset, 0)])
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM cases
                {where}
                ORDER BY priority ASC, expected_net_value DESC, updated_at DESC
                LIMIT ? OFFSET ?
                """,
                parameters,
            ).fetchall()
            return [_normalise_row(row) for row in rows]

    def transition_case(
        self,
        case_id: str,
        *,
        status: str,
        actor: str,
        assignee: str | None = None,
        disposition: str | None = None,
        priority: int | None = None,
        due_at: str | None = None,
        note: str | None = None,
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        if status not in CASE_STATUSES:
            raise ValueError(f"Unknown status: {status}")
        if disposition is not None and disposition not in DISPOSITIONS:
            raise ValueError(f"Unknown disposition: {disposition}")
        if priority is not None and priority not in range(1, 6):
            raise ValueError("priority must be between 1 and 5")

        with self._connection() as connection:
            current_row = self._case_by_id(connection, case_id)
            before = _normalise_row(current_row)
            if expected_version is not None and int(before["version"]) != expected_version:
                raise VersionConflict(
                    f"Expected version {expected_version}, found {before['version']}"
                )
            current_status = str(before["status"])
            if status != current_status and status not in ALLOWED_TRANSITIONS[current_status]:
                raise InvalidTransition(f"Cannot transition {current_status} -> {status}")

            next_assignee = assignee if assignee is not None else before["assignee"]
            next_disposition = disposition if disposition is not None else before["disposition"]
            next_priority = priority if priority is not None else int(before["priority"])
            next_due_at = due_at if due_at is not None else before["due_at"]
            timestamp = _now()
            cursor = connection.execute(
                """
                UPDATE cases
                SET status = ?, assignee = ?, disposition = ?, priority = ?, due_at = ?,
                    updated_at = ?, version = version + 1
                WHERE id = ? AND version = ?
                """,
                (
                    status,
                    next_assignee,
                    next_disposition,
                    next_priority,
                    next_due_at,
                    timestamp,
                    case_id,
                    before["version"],
                ),
            )
            if cursor.rowcount != 1:
                raise VersionConflict("Case was modified by another request")
            after = _normalise_row(self._case_by_id(connection, case_id))
            self._write_audit(
                connection,
                case_id=case_id,
                actor=actor,
                action="case_transitioned",
                before=before,
                after=after,
            )
            if note:
                self._add_note(connection, case_id=case_id, author=actor, body=note)
            return after

    @staticmethod
    def _add_note(
        connection: sqlite3.Connection,
        *,
        case_id: str,
        author: str,
        body: str,
    ) -> dict[str, Any]:
        note_id = f"NOTE-{uuid.uuid4().hex[:12].upper()}"
        timestamp = _now()
        connection.execute(
            "INSERT INTO case_notes(id, case_id, author, body, created_at) VALUES (?, ?, ?, ?, ?)",
            (note_id, case_id, author, body.strip(), timestamp),
        )
        return {
            "id": note_id,
            "case_id": case_id,
            "author": author,
            "body": body.strip(),
            "created_at": timestamp,
        }

    def add_note(self, case_id: str, *, author: str, body: str) -> dict[str, Any]:
        if not body.strip():
            raise ValueError("note body cannot be empty")
        with self._connection() as connection:
            before = _normalise_row(self._case_by_id(connection, case_id))
            note = self._add_note(connection, case_id=case_id, author=author, body=body)
            connection.execute(
                "UPDATE cases SET updated_at = ?, version = version + 1 WHERE id = ?",
                (_now(), case_id),
            )
            after = _normalise_row(self._case_by_id(connection, case_id))
            self._write_audit(
                connection,
                case_id=case_id,
                actor=author,
                action="note_added",
                before=before,
                after={**after, "note_id": note["id"]},
            )
            return note

    def audit_log(self, case_id: str, *, limit: int = 200) -> list[dict[str, Any]]:
        with self._connection() as connection:
            self._case_by_id(connection, case_id)
            rows = connection.execute(
                """
                SELECT * FROM audit_events
                WHERE case_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (case_id, max(1, min(limit, 1000))),
            ).fetchall()
            return [_normalise_row(row) for row in rows]

    def metrics(self) -> dict[str, Any]:
        with self._connection() as connection:
            totals = connection.execute(
                """
                SELECT
                    COUNT(*) AS total_cases,
                    SUM(CASE WHEN status NOT IN ('closed','cleared','recovered') THEN 1 ELSE 0 END)
                        AS open_cases,
                    COALESCE(SUM(expected_net_value), 0) AS expected_net_value,
                    COALESCE(SUM(CASE WHEN status = 'recovered' THEN expected_net_value ELSE 0 END), 0)
                        AS recovered_value,
                    COALESCE(AVG(fraud_probability), 0) AS average_fraud_probability
                FROM cases
                """
            ).fetchone()
            status_rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM cases GROUP BY status ORDER BY status"
            ).fetchall()
            assignee_rows = connection.execute(
                """
                SELECT COALESCE(assignee, 'unassigned') AS assignee, COUNT(*) AS count,
                       COALESCE(SUM(expected_net_value), 0) AS expected_net_value
                FROM cases
                WHERE status NOT IN ('closed','cleared','recovered')
                GROUP BY COALESCE(assignee, 'unassigned')
                ORDER BY count DESC
                """
            ).fetchall()
            overdue = connection.execute(
                """
                SELECT COUNT(*) AS count FROM cases
                WHERE due_at IS NOT NULL
                  AND due_at < ?
                  AND status NOT IN ('closed','cleared','recovered')
                """,
                (_now(),),
            ).fetchone()
            return {
                **dict(totals),
                "overdue_cases": int(overdue["count"]),
                "by_status": [dict(row) for row in status_rows],
                "by_assignee": [dict(row) for row in assignee_rows],
            }
