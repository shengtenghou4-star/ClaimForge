# Investigation Case Operations

ClaimForge includes a persistent case-management layer so fraud scoring can become a controlled human workflow instead of ending at a probability column.

## Operating model

A claim can be scored, admitted into the work queue, assigned, investigated, referred, cleared, recovered, and closed. Every write increments a case version and creates an immutable audit event.

```mermaid
stateDiagram-v2
    [*] --> new
    new --> triaged
    new --> closed
    triaged --> investigating
    triaged --> cleared
    triaged --> closed
    investigating --> referred
    investigating --> cleared
    investigating --> closed
    referred --> recovered
    referred --> cleared
    referred --> closed
    cleared --> investigating
    cleared --> closed
    recovered --> closed
    closed --> triaged: reopen
```

## Why the workflow matters

A production fraud model cannot safely deny claims. It should prioritize work for qualified investigators, preserve human evidence, record ownership, enforce valid transitions, and make every change reviewable.

ClaimForge therefore separates:

- **model output** — probability, risk band, expected value, and reason codes;
- **case state** — status, priority, assignee, due date, and disposition;
- **human evidence** — timestamped notes;
- **governance evidence** — append-only before/after audit records;
- **concurrency control** — optimistic version checks prevent silent overwrites.

## Storage

The default database is SQLite at `artifacts/claimforge.db`. Override it with:

```bash
export CLAIMFORGE_DB_PATH=/secure/persistent/path/claimforge.db
```

SQLite keeps the demo self-contained while preserving realistic transactional behavior. The repository deliberately isolates storage behind `CaseStore`, so a production implementation can replace it with PostgreSQL without changing the API contract.

## API workflow

Start the API:

```bash
uvicorn claimforge.service:app --reload
```

### 1. Score and create a case

```bash
curl -X POST http://localhost:8000/cases/from-score \
  -H 'Content-Type: application/json' \
  --data @examples/case_from_score.json
```

The response contains the persistent case ID, score, expected value, reason codes, workflow status, and version.

### 2. List prioritized work

```bash
curl 'http://localhost:8000/cases?status=new&risk_band=critical&limit=50'
```

Cases are ordered by priority, expected net value, and last update.

### 3. Commit a guarded transition

```bash
curl -X PATCH http://localhost:8000/cases/CASE_ID \
  -H 'Content-Type: application/json' \
  --data @examples/case_transition.json
```

`expected_version` implements optimistic locking. A stale client receives HTTP `409` rather than overwriting another investigator's work.

### 4. Add evidence

```bash
curl -X POST http://localhost:8000/cases/CASE_ID/notes \
  -H 'Content-Type: application/json' \
  -d '{"author":"alice","body":"Repair invoice requested from carrier portal."}'
```

### 5. Inspect audit history

```bash
curl http://localhost:8000/cases/CASE_ID/audit
```

### 6. Review workload metrics

```bash
curl http://localhost:8000/cases/metrics
```

Metrics include total and open cases, overdue work, expected case value, recovered value, status distribution, and assignee workload.

## Command-line workflow

The package installs a second CLI dedicated to case operations:

```bash
claimforge-cases import-queue --capacity 200 --assignee alice
claimforge-cases list --status new --risk-band critical
claimforge-cases show CASE_ID
claimforge-cases transition CASE_ID triaged --actor alice --expected-version 1
claimforge-cases note CASE_ID 'Repair invoice requested.' --author alice
claimforge-cases metrics
```

## Investigator console

Run:

```bash
streamlit run app/dashboard.py
```

Open **Investigation Case Operations** in the sidebar. The page can:

- import the highest-value claims into persistent storage;
- filter by status, assignee, and risk band;
- inspect model reasons and expected value;
- assign work and set priority;
- enforce valid workflow transitions;
- record notes;
- display the immutable audit log.

## Docker persistence

`docker compose up --build` mounts a named volume at `/app/artifacts`, shared by the API and dashboard. The model artifacts and SQLite case database therefore survive container replacement.

## Production migration path

For a real carrier deployment:

1. Replace SQLite with PostgreSQL through the `CaseStore` interface.
2. Map API-key authentication to enterprise identity and role-based access control.
3. Encrypt sensitive fields and integrate a secrets manager.
4. Store supporting documents in approved object storage, not in case notes.
5. Add queue-level service-level objectives, escalation rules, and notification hooks.
6. Connect dispositions to delayed label capture and champion/challenger retraining.
7. Export audit events into the carrier's compliance and security monitoring stack.

The included workflow proves the operating architecture; it is not a substitute for carrier security, legal, or claims-governance review.
