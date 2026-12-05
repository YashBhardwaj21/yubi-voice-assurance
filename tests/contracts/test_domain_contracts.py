from __future__ import annotations

import ast
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Protocol

import pytest
from pydantic import ValidationError
from src.domain import ports
from src.domain.entities import (
    AgentMetadata,
    CallAuditRecord,
    CallSessionIngress,
    EventAccountingSnapshot,
    FinancialDiff,
    GuardEvaluationResponse,
    MonitorVerdict,
    OutreachGuardRequest,
    PaginatedResponse,
    ReviewDecision,
    TurnEvent,
)
from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    ConsentState,
    DomainVertical,
    ErrorCode,
    GuardDirective,
    InboxStatus,
    IntegrationMode,
    OutboxStatus,
    ReconciliationResolutionCode,
    ReconciliationStatus,
    ReviewDisposition,
    ReviewQueueStatus,
    SeverityLevel,
    Speaker,
    ToolExecutionStatus,
    UserRole,
    Verdict,
)

ULID_1 = "01JGF2Q8S7V4K9M3N6P1R5T2WX"
ULID_2 = "01JGF2Q8S7V4K9M3N6P1R5T2WY"
SHA256_A = "a" * 64
SHA256_B = "b" * 64
SHA256_C = "c" * 64


def _agent_metadata() -> dict[str, str]:
    return {
        "agent_id": "agent_collections_01",
        "agent_version": "2.1.0",
        "model_version": "model_2026_12",
        "prompt_version": "prompt_2.1",
    }


def _turn_payload(
    seq: int = 0, event_id: str | None = None, text: str = "Hello."
) -> dict[str, object]:
    return {
        "event_id": event_id or f"evt_{ULID_1}",
        "call_id": f"call_{ULID_1}",
        "sequence_no": seq,
        "occurred_at_utc": "2026-12-04T10:00:01Z",
        "speaker": "agent",
        "text": text,
    }


def test_canonical_enums_match_contracts() -> None:
    assert {v.value for v in Verdict} == {"SATISFIED", "VIOLATED", "PENDING", "INCONCLUSIVE"}
    assert {g.value for g in GuardDirective} == {"ALLOW", "DENY", "REQUIRE_HUMAN_APPROVAL"}
    assert "BLOCK" not in {g.value for g in GuardDirective}
    assert "ESCALATE" not in {g.value for g in GuardDirective}
    assert {s.value for s in AuditStatus} == {
        "RECEIVED",
        "PROCESSING",
        "PROVISIONAL",
        "FINALIZED",
        "REJECTED",
        "QUARANTINED",
        "PROCESSING_FAILED",
    }
    assert {o.value for o in AuditOutcome} == {
        "PASS",
        "ALERT",
        "REVIEW_REQUIRED",
        "INCONCLUSIVE",
        "INPUT_INVALID",
    }
    assert {v.value for v in DomainVertical} == {"COLLECTIONS", "YUBI_WEALTH", "KYC_SERVICING"}
    assert {r.value for r in ReconciliationStatus} == {
        "PENDING",
        "RECONCILED",
        "UNRECORDED_COMMITMENT",
        "UNCONSENTED_MUTATION",
        "PARAMETER_MISMATCH",
        "UNFULFILLED_COMMITMENT",
        "SLA_EXPIRED",
    }
    assert {d.value for d in ReviewDisposition} == {
        "CONFIRMED",
        "REJECTED",
        "ESCALATED",
        "INSUFFICIENT_EVIDENCE",
    }
    assert {s.value for s in SeverityLevel} == {"CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"}
    assert {s.value for s in Speaker} == {"agent", "customer", "system", "tool"}
    assert {r.value for r in UserRole} == {
        "COMPLIANCE_OFFICER",
        "OPS_SUPERVISOR",
        "RECON_ANALYST",
        "PLATFORM_ENGINEER",
        "EXTERNAL_AUDITOR",
    }
    assert {m.value for m in IntegrationMode} == {"SHADOW", "ENFORCE"}
    assert {c.value for c in ConsentState} == {
        "VERIFIED",
        "NOT_REQUIRED",
        "MISSING",
        "REVOKED",
        "UNKNOWN",
    }
    assert len(ToolExecutionStatus) == 8
    assert len(InboxStatus) == 8
    assert len(OutboxStatus) == 6
    assert len(ReviewQueueStatus) == 4
    assert len(ReconciliationResolutionCode) == 5
    assert len(ErrorCode) == 24


def test_extra_forbid_rejects_unknown_fields_and_body_tenant_id() -> None:
    payload = {
        "call_id": f"call_{ULID_1}",
        "business_unit_id": "collections_ops",
        "vertical": "COLLECTIONS",
        "workflow_id": "recovery_outbound",
        "agent_metadata": _agent_metadata(),
        "started_at_utc": "2026-12-04T10:00:00Z",
        "tenant_id": f"ten_{ULID_1}",
    }
    with pytest.raises(ValidationError):
        CallSessionIngress.model_validate(payload)

    with pytest.raises(ValidationError):
        AgentMetadata.model_validate({**_agent_metadata(), "unexpected": "x"})


def test_utc_datetime_rejects_naive_and_normalizes_aware_offset() -> None:
    with pytest.raises(ValidationError, match="INVALID_TIMESTAMP_NAIVE"):
        TurnEvent.model_validate(
            {**_turn_payload(), "occurred_at_utc": "2026-12-04T10:00:01"}
        )

    with pytest.raises(ValidationError, match="INVALID_TIMESTAMP"):
        TurnEvent.model_validate(
            {**_turn_payload(), "occurred_at_utc": "2026-13-45T10:00:01Z"}
        )

    turn = TurnEvent.model_validate(
        {**_turn_payload(), "occurred_at_utc": "2026-12-04T15:30:00+05:30"}
    )
    assert turn.occurred_at_utc == datetime(2026, 12, 4, 10, 0, 0, tzinfo=UTC)
    assert '"2026-12-04T10:00:00.000000Z"' in turn.model_dump_json()


def test_monetary_decimal_rejects_float_and_int_and_preserves_precision() -> None:
    for bad_value in (125000.0, 125000, True):
        with pytest.raises(ValidationError, match="FLOAT_NOT_ALLOWED"):
            FinancialDiff.model_validate(
                {
                    "field_name": "outstanding_amount",
                    "claimed_value": bad_value,
                    "verified_value": "100000.00",
                    "delta": "25000.00",
                    "tolerance_applied": "1.00",
                    "currency": "INR",
                }
            )

    diff = FinancialDiff.model_validate(
        {
            "field_name": "outstanding_amount",
            "claimed_value": "125000.12345678",
            "verified_value": "100000.00000000",
            "delta": "25000.12345678",
            "tolerance_applied": "0.01",
            "currency": "INR",
        }
    )
    assert diff.claimed_value == Decimal("125000.12345678")
    assert diff.delta == Decimal("25000.12345678")


def test_ingress_dos_bounds_and_id_prefixes() -> None:
    with pytest.raises(ValidationError):
        TurnEvent.model_validate(_turn_payload(text="x" * 2001))

    with pytest.raises(ValidationError):
        TurnEvent.model_validate({**_turn_payload(), "event_id": f"bad_{ULID_1}"})

    turns = [
        _turn_payload(seq=i, event_id=f"evt_01JGF2Q8S7V4K9M3N6P1R5{i:04d}".replace("0", "A"))
        for i in range(301)
    ]
    # Ensure unique valid ULIDs for all 301 turns (Crockford alphabet excludes I, L, O, U)
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    for idx, turn in enumerate(turns):
        suffix = f"{alphabet[idx // 32]}{alphabet[idx % 32]}"
        turn["event_id"] = f"evt_{ULID_1[:-2]}{suffix}"

    with pytest.raises(ValidationError):
        CallSessionIngress.model_validate(
            {
                "call_id": f"call_{ULID_1}",
                "business_unit_id": "collections_ops",
                "vertical": "COLLECTIONS",
                "workflow_id": "recovery_outbound",
                "agent_metadata": _agent_metadata(),
                "started_at_utc": "2026-12-04T10:00:00Z",
                "turns": turns,
            }
        )


def test_event_accounting_conservation_invariant() -> None:
    snap = EventAccountingSnapshot(
        received=100,
        processed=80,
        deduplicated=10,
        rejected_invalid=5,
        dead_lettered=2,
        in_flight=3,
        captured_at_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
    )
    assert snap.received == 100

    with pytest.raises(ValidationError, match="R=P\\+D\\+J\\+L\\+I"):
        EventAccountingSnapshot(
            received=100,
            processed=80,
            deduplicated=10,
            rejected_invalid=5,
            dead_lettered=2,
            in_flight=2,
            captured_at_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
        )


def test_frozen_immutability_and_review_and_audit_invariants() -> None:
    review = ReviewDecision.model_validate(
        {
            "review_id": f"rev_{ULID_1}",
            "audit_id": f"aud_{ULID_1}",
            "tenant_id": f"ten_{ULID_1}",
            "reviewer_id": "user_qa_001",
            "reviewer_role": "COMPLIANCE_OFFICER",
            "disposition": "CONFIRMED",
            "reason": "Verified violation.",
            "export_to_golden": True,
            "created_at_utc": "2026-12-04T11:00:00Z",
        }
    )
    with pytest.raises(ValidationError):
        review.reason = "Mutated"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        ReviewDecision.model_validate(
            {
                "review_id": f"rev_{ULID_1}",
                "audit_id": f"aud_{ULID_1}",
                "tenant_id": f"ten_{ULID_1}",
                "reviewer_id": "user_qa_001",
                "reviewer_role": "COMPLIANCE_OFFICER",
                "disposition": "REJECTED",
                "reason": "   ",
                "export_to_golden": False,
                "created_at_utc": "2026-12-04T11:00:00Z",
            }
        )

    with pytest.raises(ValidationError, match="CONFIRMED"):
        ReviewDecision.model_validate(
            {
                "review_id": f"rev_{ULID_1}",
                "audit_id": f"aud_{ULID_1}",
                "tenant_id": f"ten_{ULID_1}",
                "reviewer_id": "user_qa_001",
                "reviewer_role": "COMPLIANCE_OFFICER",
                "disposition": "REJECTED",
                "reason": "False positive.",
                "export_to_golden": True,
                "created_at_utc": "2026-12-04T11:00:00Z",
            }
        )

    pending_verdict = MonitorVerdict(
        monitor_id="mon_1",
        rule_id="RULE_1",
        monitor_type="TEMPORAL_FSM",
        verdict=Verdict.PENDING,
        severity=SeverityLevel.HIGH,
        is_mandatory=True,
        policy_id="POL_1",
        policy_version="1.0.0",
        explanation="Awaiting evidence.",
        reason_code="AWAITING_EVIDENCE",
    )
    with pytest.raises(ValidationError, match="FINALIZED \\+ PASS"):
        CallAuditRecord.model_validate(
            {
                "audit_id": f"aud_{ULID_1}",
                "call_id": f"call_{ULID_1}",
                "tenant_id": f"ten_{ULID_1}",
                "vertical": "COLLECTIONS",
                "workflow_id": "recovery_outbound",
                "business_unit_id": "collections_ops",
                "agent_metadata": _agent_metadata(),
                "policy_bundle_sha256": SHA256_A,
                "policy_ids": ("POL_1",),
                "rules_engine_version": "1.0.0",
                "lifecycle_status": "FINALIZED",
                "aggregate_outcome": "PASS",
                "verdicts": [pending_verdict],
                "input_sha256": SHA256_B,
                "partition_key": f"ten_{ULID_1}:shard_0",
                "sequence_in_partition": 1,
                "record_hash": SHA256_C,
                "created_at_utc": "2026-12-04T10:00:00Z",
                "updated_at_utc": "2026-12-04T10:01:00Z",
                "finalized_at_utc": "2026-12-04T10:01:00Z",
            }
        )

    audit = CallAuditRecord.model_validate(
        {
            "audit_id": f"aud_{ULID_1}",
            "call_id": f"call_{ULID_1}",
            "tenant_id": f"ten_{ULID_1}",
            "vertical": "COLLECTIONS",
            "workflow_id": "recovery_outbound",
            "business_unit_id": "collections_ops",
            "agent_metadata": _agent_metadata(),
            "policy_bundle_sha256": SHA256_A,
            "policy_ids": ("POL_1",),
            "rules_engine_version": "1.0.0",
            "lifecycle_status": "PROVISIONAL",
            "aggregate_outcome": "INCONCLUSIVE",
            "verdicts": [pending_verdict],
            "input_sha256": SHA256_B,
            "partition_key": f"ten_{ULID_1}:shard_0",
            "sequence_in_partition": 1,
            "record_hash": SHA256_C,
            "created_at_utc": "2026-12-04T10:00:00Z",
            "updated_at_utc": "2026-12-04T10:01:00Z",
        }
    )
    with pytest.raises(ValidationError):
        audit.aggregate_outcome = AuditOutcome.PASS  # type: ignore[misc]


def test_guard_and_pagination_and_outreach_validators() -> None:
    with pytest.raises(ValidationError, match="consent_reference"):
        OutreachGuardRequest.model_validate(
            {
                "call_id": f"call_{ULID_1}",
                "business_unit_id": "collections_ops",
                "vertical": "COLLECTIONS",
                "workflow_id": "recovery_outbound",
                "agent_metadata": _agent_metadata(),
                "customer_reference": "cust_tok_1",
                "requested_at_utc": "2026-12-04T10:00:00Z",
                "contact_attempts_in_window": 1,
                "consent_state": "VERIFIED",
            }
        )

    with pytest.raises(ValidationError, match="SHADOW"):
        GuardEvaluationResponse.model_validate(
            {
                "decision_id": f"dec_{ULID_1}",
                "directive": "ALLOW",
                "reason_code": "OK",
                "policy_version": "1.0.0",
                "policy_bundle_sha256": SHA256_A,
                "request_sha256": SHA256_B,
                "signature_algorithm": "HS256",
                "key_id": "local-key",
                "signature": "sig",
                "expires_at_utc": "2026-12-04T10:00:10Z",
                "evaluated_at_utc": "2026-12-04T10:00:00Z",
                "latency_ms": 2,
                "integration_mode": "SHADOW",
                "enforcement_applied": True,
                "correlation_id": "corr_01JGF2Q8S7V4",
            }
        )

    page = PaginatedResponse[str](items=["a", "b"], total=5, limit=2, offset=0, has_more=True)
    assert page.has_more is True


def test_ten_port_protocols_defined() -> None:
    expected_ports = [
        "PolicyRepository",
        "LedgerStore",
        "InboxStore",
        "OutboxStore",
        "EventBus",
        "CheckpointSigner",
        "SemanticScorer",
        "EvidenceVault",
        "SoRConnector",
        "TelemetrySink",
    ]
    for port_name in expected_ports:
        proto = getattr(ports, port_name)
        assert issubclass(proto, Protocol), f"{port_name} must be a typing.Protocol"


def test_ring1_domain_import_firewall() -> None:
    forbidden_roots = {
        "fastapi",
        "starlette",
        "uvicorn",
        "sqlite3",
        "sqlalchemy",
        "yaml",
        "sklearn",
        "numpy",
        "scipy",
        "prometheus_client",
        "os",
        "httpx",
        "cryptography",
    }
    forbidden_prefixes = ("src.application", "src.adapters", "src.bootstrap")
    domain_dir = Path(__file__).resolve().parents[2] / "src" / "domain"

    for py_file in domain_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_roots, (
                        f"{py_file.name} imports forbidden {alias.name}"
                    )
                    assert not alias.name.startswith(forbidden_prefixes), (
                        f"{py_file.name} imports forbidden {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_roots, f"{py_file.name} imports forbidden {node.module}"
                assert not node.module.startswith(forbidden_prefixes), (
                    f"{py_file.name} imports forbidden {node.module}"
                )
