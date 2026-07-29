# Repository operations

This repository is a public product and reproducibility package.

## Source-of-truth map

- product behavior: source code and tests;
- public evidence: locked files under `docs/evidence/` and their release commit;
- public claims: `README.md` and `docs/EVIDENCE_CLAIMS.md`;
- limitations and assumptions: the dedicated documentation files;
- release authority: immutable GitHub release artifacts bound to one commit.

Issue comments, dashboards, contractor notes, and local outputs do not change locked metrics or public claims.

## Change lanes

| Lane | Scope | Gate |
|---|---|---|
| product | features, API, case workflow | tests and security checks |
| evidence | benchmark code, metrics, locked outputs | reproducibility and claim review |
| operations | CI, packaging, documentation | zero protected-evidence changes |
| bounded contribution | a named path and acceptance test | isolated branch and maintainer review |

## Bounded work packet

Every delegated task records a task ID, exact base commit, allowed paths, acceptance commands, prohibited paths, and expected deliverable. Returned changes enter an isolated branch. Locked evidence, release tags, and public metrics stay unchanged unless the task explicitly authorizes an evidence review.

## Release gate

A release requires a clean commit, passing CI, package build and install smoke, locked-evidence validation, claim wording validation, and immutable release artifacts. Failed or superseded release attempts remain historical records and are not overwritten.
