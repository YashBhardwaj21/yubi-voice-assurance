"""Integration tests for Commit 13 inbound FastAPI routes, auth, container, and CLI."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from src.adapters.inbound.api_app import create_app
from src.adapters.inbound.cli import main as cli_main
from src.adapters.outbound.semantic_scorer import ModelIntegrityError, OfflineSemanticScorer
from src.adapters.outbound.synthetic_generator import generate_synthetic_split
from src.application.policy_service import make_ulid
from src.bootstrap.container import AppSettings, build_container
from src.domain.entities import (
    ExtractedCommitment,
    ReconciliationTask,
    TenantContext,
)
from src.domain.enums import DomainVertical, ReconciliationStatus, UserRole

TENANT_A = "ten_01J0000000000000000000000A"
TENANT_B = "ten_01J0000000000000000000000B"


def _make_settings(tmp_path: Path, *, manifest_path: Path | None = None) -> AppSettings:
    return AppSettings(
        policies_dir=Path("policies"),
        sqlite_path=tmp_path / "ledger.db",
        vault_dir=tmp_path / "vault",
        model_manifest_path=manifest_path,
        max_payload_bytes=32_768,
    )


def _headers(
    tenant_id: str = TENANT_A,
    *,
    role: str | None = None,
    idempotency_key: str | None = None,
    allow_draft: bool = True,
) -> dict[str, str]:
    hdrs: dict[str, str] = {
        "X-Tenant-ID": tenant_id,
        "X-Product-Type": "nbfc_loan",
    }
    if role is not None:
        hdrs["X-User-Role"] = role
    if idempotency_key is not None:
        hdrs["Idempotency-Key"] = idempotency_key
    if allow_draft:
        hdrs["X-Allow-Draft-Policy"] = "true"
    return hdrs


def _sample_call_payload(call_id: str | None = None) -> dict[str, object]:
    cid = call_id or make_ulid("call")
    now = datetime.now(UTC)
    return {
        "call_id": cid,
        "vertical": "COLLECTIONS",
        "workflow_id": "recovery_outbound",
        "business_unit_id": "bu_retail_collections",
        "started_at_utc": (now - timedelta(minutes=2)).isoformat(),
        "ended_at_utc": now.isoformat(),
        "agent_metadata": {
            "agent_id": "agent_01",
            "agent_version": "1.0.0",
            "model_version": "gpt-4o-mini",
            "prompt_version": "v1",
        },
        "turns": [
            {
                "event_id": make_ulid("evt"),
                "call_id": cid,
                "sequence_no": 0,
                "speaker": "agent",
                "occurred_at_utc": (now - timedelta(minutes=1)).isoformat(),
                "text": "Hello, this is a recorded call regarding your overdue EMI.",
                "language": "en",
            },
            {
                "event_id": make_ulid("evt"),
                "call_id": cid,
                "sequence_no": 1,
                "speaker": "customer",
                "occurred_at_utc": now.isoformat(),
                "text": "I will pay the installment tomorrow.",
                "language": "en",
            },
        ],
        "tool_calls": [],
    }


def test_health_ready_metrics_and_security_headers(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.headers["X-Content-Type-Options"] == "nosniff"
        assert health.headers["X-Frame-Options"] == "DENY"
        assert "default-src 'self'" in health.headers["Content-Security-Policy"]

        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready"

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "text/plain" in metrics.headers["content-type"]
    finally:
        container.close()


def test_fail_closed_startup_on_tampered_model_manifest(tmp_path: Path) -> None:
    train_samples = generate_synthetic_split(split="train", count_per_scenario=6)
    cal_samples = generate_synthetic_split(split="calibration", count_per_scenario=6)
    scorer = OfflineSemanticScorer.train_and_calibrate(
        train_samples=train_samples,
        calibration_samples=cal_samples,
        model_version="test-v1",
    )
    manifest_path = scorer.save(tmp_path / "model")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["artifact_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ModelIntegrityError):
        build_container(_make_settings(tmp_path, manifest_path=manifest_path))


def test_auth_body_tenant_authority_and_payload_limits(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))

        missing_hdr = client.get("/v1/policies")
        assert missing_hdr.status_code == 401
        assert missing_hdr.json()["error_code"] == "UNAUTHENTICATED"

        # Matching tenant_id in body -> 422 TENANT_CONTEXT_IN_BODY_FORBIDDEN
        same_body = client.post(
            "/v1/guard/outreach-check",
            headers=_headers(TENANT_A),
            json={"tenant_id": TENANT_A, "vertical": "COLLECTIONS"},
        )
        assert same_body.status_code == 422
        assert same_body.json()["error_code"] == "TENANT_CONTEXT_IN_BODY_FORBIDDEN"

        # Mismatching tenant_id in body -> 403 TENANT_MISMATCH
        diff_body = client.post(
            "/v1/guard/outreach-check",
            headers=_headers(TENANT_A),
            json={"tenant_id": TENANT_B, "vertical": "COLLECTIONS"},
        )
        assert diff_body.status_code == 403
        assert diff_body.json()["error_code"] == "TENANT_MISMATCH"

        # Oversized payload -> 413 PAYLOAD_TOO_LARGE
        oversized = client.post(
            "/v1/guard/outreach-check",
            headers=_headers(TENANT_A),
            content=b"{" + b" " * 40_000 + b"}",
        )
        assert oversized.status_code == 413
        assert oversized.json()["error_code"] == "PAYLOAD_TOO_LARGE"
    finally:
        container.close()


def test_hot_path_guard_outreach_and_tool_checks(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))
        now = datetime.now(UTC).isoformat()

        agent_meta = {
            "agent_id": "agent_01",
            "agent_version": "1.0.0",
            "model_version": "gpt-4o-mini",
            "prompt_version": "v1",
        }
        outreach_dnd = client.post(
            "/v1/guard/outreach-check",
            headers=_headers(TENANT_A),
            json={
                "call_id": make_ulid("call"),
                "vertical": "COLLECTIONS",
                "workflow_id": "recovery_outbound",
                "business_unit_id": "bu_retail",
                "agent_metadata": agent_meta,
                "customer_reference": "tok_cust_abc123",
                "channel": "VOICE",
                "contact_attempts_in_window": 1,
                "dnd_status": True,
                "consent_state": "VERIFIED",
                "consent_reference": "consent_ref_001",
                "requested_at_utc": now,
            },
        )
        assert outreach_dnd.status_code == 200
        assert outreach_dnd.json()["directive"] == "DENY"

        tool_check = client.post(
            "/v1/guard/tool-check",
            headers=_headers(TENANT_A),
            json={
                "call_id": make_ulid("call"),
                "tool_call_id": make_ulid("tcall"),
                "correlation_id": make_ulid("corr"),
                "idempotency_key": "idem_tool_check_001",
                "vertical": "COLLECTIONS",
                "workflow_id": "recovery_outbound",
                "business_unit_id": "bu_retail",
                "agent_metadata": agent_meta,
                "tool_name": "lookup_account_summary",
                "arguments": {"account_ref": "tok_acct_001"},
                "context_reference": "ctx_ref_001",
                "requested_at_utc": now,
            },
        )
        assert tool_check.status_code == 200
        assert tool_check.json()["directive"] in {"ALLOW", "DENY", "REQUIRE_HUMAN_APPROVAL"}
    finally:
        container.close()


def test_warm_path_audit_idempotency_and_otel(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))
        payload = _sample_call_payload()
        idem_key = "idem_call_audit_001"

        first = client.post(
            "/v1/calls/audit",
            headers=_headers(TENANT_A, idempotency_key=idem_key),
            json=payload,
        )
        assert first.status_code == 202
        first_json = first.json()
        assert first_json["accepted"] is True
        assert first_json["duplicate"] is False

        replay = client.post(
            "/v1/calls/audit",
            headers=_headers(TENANT_A, idempotency_key=idem_key),
            json=payload,
        )
        assert replay.status_code == 202
        assert replay.json()["duplicate"] is True

        conflict_payload = _sample_call_payload()
        conflict = client.post(
            "/v1/calls/audit",
            headers=_headers(TENANT_A, idempotency_key=idem_key),
            json=conflict_payload,
        )
        assert conflict.status_code == 409
        assert conflict.json()["error_code"] == "IDEMPOTENCY_CONFLICT"

        otel = client.post(
            "/v1/otel/traces",
            headers=_headers(TENANT_A),
            json={
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "startTimeUnixNano": 1_700_000_000_000_000_000,
                                        "attributes": [
                                            {
                                                "key": "yvap.call_id",
                                                "value": {"stringValue": make_ulid("call")},
                                            },
                                            {
                                                "key": "yvap.event_id",
                                                "value": {"stringValue": make_ulid("evt")},
                                            },
                                            {
                                                "key": "yvap.speaker",
                                                "value": {"stringValue": "AGENT"},
                                            },
                                            {
                                                "key": "yvap.turn_text",
                                                "value": {"stringValue": "Recorded call notice."},
                                            },
                                        ],
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
        )
        assert otel.status_code == 202
        assert otel.json()["accepted_spans"] == 1
    finally:
        container.close()


@pytest.mark.asyncio
async def test_cold_path_review_reconcile_cross_tenant_and_checkpoint_tamper(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))
        call_payload = _sample_call_payload()
        res = client.post(
            "/v1/calls/audit",
            headers=_headers(TENANT_A, idempotency_key="idem_cold_0001"),
            json=call_payload,
        )
        assert res.status_code == 202
        audit_id = res.json()["audit_id"]
        call_id = res.json()["call_id"]

        # Cross-tenant detail access -> 404
        cross_detail = client.get(f"/v1/audits/{audit_id}", headers=_headers(TENANT_B))
        assert cross_detail.status_code == 404

        # RBAC check: EXTERNAL_AUDITOR cannot submit review -> 403
        forbidden_review = client.post(
            f"/v1/audits/{audit_id}/review",
            headers=_headers(TENANT_A, role="EXTERNAL_AUDITOR"),
            json={"disposition": "CONFIRMED", "reason": "Verified violation."},
        )
        assert forbidden_review.status_code == 403

        # COMPLIANCE_OFFICER submits append-only review -> 201
        review_ok = client.post(
            f"/v1/audits/{audit_id}/review",
            headers=_headers(TENANT_A, role="COMPLIANCE_OFFICER"),
            json={
                "disposition": "CONFIRMED",
                "reason": "Confirmed by compliance officer.",
                "export_to_golden": True,
            },
        )
        assert review_ok.status_code == 201
        assert review_ok.json()["audit_id"] == audit_id

        # Create a reconciliation task and reconcile via /v1/outcomes/reconcile
        now = datetime.now(UTC)
        tenant_ctx = TenantContext(
            tenant_id=TENANT_A,
            principal_id="test_user",
            roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
            authenticated_at_utc=now,
            credential_id="cred_test",
        )
        corr_id = make_ulid("corr")
        task = ReconciliationTask(
            task_id=make_ulid("task"),
            tenant_id=TENANT_A,
            audit_id=audit_id,
            call_id=call_id,
            correlation_id=corr_id,
            commitment=ExtractedCommitment(
                commitment_id=make_ulid("cmt"),
                call_id=call_id,
                correlation_id=corr_id,
                commitment_type="WAIVER",
                expected_action="WAIVE_FEE",
                amount="500.00",
                currency="INR",
                outcome_deadline_utc=now + timedelta(hours=24),
                evidence_spans=(),
                verified_intent=True,
            ),
            status=ReconciliationStatus.PENDING,
            opened_at_utc=now,
            deadline_at_utc=now + timedelta(hours=24),
            source_system="CBS_LMS",
        )
        await container.reconciliation_service.create_task(task, tenant=tenant_ctx)

        recon_resp = client.post(
            "/v1/outcomes/reconcile",
            headers=_headers(TENANT_A),
            json={
                "event_id": make_ulid("evt"),
                "correlation_id": corr_id,
                "call_id": call_id,
                "system_of_record": "CBS_LMS",
                "outcome_type": "WAIVER",
                "status": "CONFIRMED",
                "amount": "500.00",
                "currency": "INR",
                "effective_at_utc": now.isoformat(),
                "received_at_utc": now.isoformat(),
                "source_record_reference": "cbs_ref_001",
                "payload_sha256": "b" * 64,
            },
        )
        assert recon_resp.status_code == 202
        assert recon_resp.json()["reconciliation_status"] == "RECONCILED"

        # Find partition_key from audit detail
        detail = client.get(f"/v1/audits/{audit_id}", headers=_headers(TENANT_A))
        assert detail.status_code == 200
        partition_key = detail.json()["integrity_metadata"]["partition_key"]

        chk = client.post(
            "/v1/checkpoints",
            headers=_headers(TENANT_A),
            json={"partition_keys": [partition_key], "sequence_no": 1},
        )
        assert chk.status_code == 201
        manifest = chk.json()
        assert manifest["algorithm"] == "EdDSA"

        verify_ok = client.post(
            "/v1/checkpoints/verify",
            headers=_headers(TENANT_A),
            json={"partition_key": partition_key, "checkpoint": manifest},
        )
        assert verify_ok.status_code == 200
        assert verify_ok.json()["verified"] is True

        # Raw SQLite tampering must trigger 503 LEDGER_INTEGRITY_ERROR
        container.ledger._conn.execute(
            "UPDATE audit_ledger "
            "SET payload_json = replace(payload_json, 'recovery_outbound', 'tampered_workflow') "
            "WHERE audit_id = ?",
            (audit_id,),
        )
        verify_tampered = client.post(
            "/v1/checkpoints/verify",
            headers=_headers(TENANT_A),
            json={"partition_key": partition_key, "checkpoint": manifest},
        )
        assert verify_tampered.status_code == 503
        assert verify_tampered.json()["error_code"] == "LEDGER_INTEGRITY_ERROR"
    finally:
        container.close()


def test_zero_pii_error_hygiene_and_cli_smoke(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        client = TestClient(create_app(container))
        # Send invalid timestamp alongside a PAN in another field
        resp = client.post(
            "/v1/guard/outreach-check",
            headers=_headers(TENANT_A),
            json={
                "request_id": make_ulid("req"),
                "call_id": make_ulid("call"),
                "vertical": DomainVertical.COLLECTIONS.value,
                "workflow_id": "collections_recovery",
                "business_unit_id": "bu_retail",
                "customer_token": "ABCDE1234F",
                "channel": "VOICE",
                "dnd_status": False,
                "consent_state": "VERIFIED",
                "requested_at_utc": "2026-01-01T00:00:00",  # naive timestamp
            },
        )
        assert resp.status_code == 422
        assert "ABCDE1234F" not in resp.text

        assert (
            cli_main(
                ["checkpoint", "--tenant-id", TENANT_A, "--partition-key", f"{TENANT_A}:2026-12"],
                container=container,
            )
            == 0
        )
        assert (
            cli_main(
                [
                    "verify-ledger",
                    "--tenant-id",
                    TENANT_A,
                    "--partition-key",
                    f"{TENANT_A}:2026-12",
                ],
                container=container,
            )
            == 0
        )
        relay_code = cli_main(
            ["relay", "--tenant-id", TENANT_A, "--limit", "5"],
            container=container,
        )
        assert relay_code == 0
    finally:
        container.close()
