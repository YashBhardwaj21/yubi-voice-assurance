# Yubi Voice Assurance Platform (YVAP)

Independent, multi-tenant runtime assurance platform for autonomous AI voice-agent interactions across Collections, Yubi Wealth, and KYC/Servicing.

## Overview

YVAP provides three connected assurance capabilities:

- **Operational Guard:** Synchronous pre-outreach and pre-execution tool authorization (`ALLOW`, `DENY`, `REQUIRE_HUMAN_APPROVAL`).
- **Call Audit:** Asynchronous interaction evaluation combining deterministic policy monitors, acoustic/telephony evidence checks, and bounded semantic scoring with four-valued verdicts (`SATISFIED`, `VIOLATED`, `PENDING`, `INCONCLUSIVE`).
- **Outcome Reconciliation:** Asynchronous verification of spoken commitments and executed tool actions against downstream system-of-record outcomes.

## Repository Layout

- `src/` — Hexagonal modular monolith (`domain/`, `policy/`, `monitors/`, `decision/`, `application/`, `adapters/`, `bootstrap/`).
- `tests/` — Unit, contract, policy, invariant, adversarial, security, concurrency, integration, and regression test suites.
- `policies/` — Versioned, declarative YAML policy bundles.
- `data/` — Bundled evaluation fixtures and synthetic datasets.
- `docs/` — Architecture, contracts, policy, security/privacy, testing, and deployment specifications.
- `artifacts/` — Runtime-generated audit, evaluation, benchmark, and checkpoint outputs.

## Development & Verification

```bash
uv sync --locked
uv run ruff check .
uv run mypy src/
uv run pytest -q
```

Container build:

```bash
docker build -t yvap:challenge .
```
