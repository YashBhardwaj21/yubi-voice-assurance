"""Commit 11 integration & unit tests for Hot & Warm Path application services."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from src.adapters.outbound.crypto_signer import CryptoCheckpointSigner, LocalEvidenceVault
from src.adapters.outbound.local_bus import LocalEventBus
from src.adapters.outbound.observability import LocalTelemetrySink
from src.adapters.outbound.semantic_scorer import OfflineSemanticScorer
from src.adapters.outbound.sqlite_ledger import SqliteLedgerStore
from src.adapters.outbound.synthetic_generator import DEFAULT_SEED, generate_synthetic_split
from src.adapters.outbound.yaml_policy_repo import YamlPolicyRepository
from src.application.audit_service import AuditService
from src.application.guard_service import GuardService
from src.application.ingestion_service import IngestionService
from src.application.policy_service import PolicyService
from src.domain.entities import (
    AgentMetadata,
    CallSessionIngress,
    TenantContext,
    ToolCallEvent,
    ToolGuardRequest,
    TurnEvent,
    VerifiedFinancialContext,
)
from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    DomainVertical,
    GuardDirective,
    Speaker,
    ToolExecutionStatus,
    UserRole,
    Verdict,
)
from src.policy.resolver import PolicyResolutionKey

ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = ROOT / "policies"
IST = ZoneInfo("Asia/Kolkata")
TENANT_A = TenantContext(
    tenant_id="ten_01JGF2Q8S7V4K9M3N6P1R5T2WX",
    principal_id="usr_ops_a",
    roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
    authenticated_at_utc=datetime(2027, 2, 1, 9, 0, tzinfo=UTC),
    credential_id="cred_ops_a",
)
TENANT_B = TenantContext(
    tenant_id="ten_01JGF2Q8S7V4K9M3N6P1R5T2WY",
    principal_id="usr_ops_b",
    roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
    authenticated_at_utc=datetime(2027, 2, 1, 9, 0, tzinfo=UTC),
    credential_id="cred_ops_b",
)


def _make_vault(tmp_path: Path) -> LocalEvidenceVault:
    return LocalEvidenceVault(
        vault_dir=tmp_path / "vault",
        kek_bytes=b"0123456789abcdef0123456789abcdef",
        pii_pepper=b"yvap-test-pepper-16b",
        key_id="kek-test-v1",
    )


def _make_signer() -> CryptoCheckpointSigner:
    return CryptoCheckpointSigner(
        hmac_secrets={"yvap-guard-key-v1": b"guard-hmac-secret-32-bytes-minimum!!"}
    )


@pytest.mark.asyncio
async def test_policy_service_resolves_multi_layer_and_lists_bundles() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    policy_svc = PolicyService(repo)

    key = PolicyResolutionKey(
        tenant_id=TENANT_A.tenant_id,
        jurisdiction="IN",
        legal_entity_type="commercial_bank",
        regulatory_capacity="bank_lender",
        business_unit_id="collections_ops",
        vertical=DomainVertical.COLLECTIONS,
        product_type="retail_loan",
        workflow_id="recovery_outbound",
        event_ts_utc=datetime(2027, 2, 1, 10, 0, tzinfo=IST),
    )
    compiled = await policy_svc.resolve_for_call(tenant=TENANT_A, key=key)
    assert policy_svc.verify_bundle_hash(compiled) is True
    assert len(compiled.composition.constituent_packs) >= 2
    assert policy_svc.get_cached_snapshot(compiled.canonical_sha256) is not None

    summaries = await policy_svc.list_policies(tenant=TENANT_A)
    assert len(summaries) >= 5
    raw_bundle = await policy_svc.get_policy_for_inspection(
        tenant=TENANT_A,
        pack_id=compiled.pack_id,
        version=compiled.version,
    )
    assert raw_bundle.pack_id == compiled.pack_id


@pytest.mark.asyncio
async def test_hot_path_tool_guard_allow_deny_and_fail_closed(tmp_path: Path) -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    policy_svc = PolicyService(repo)
    ledger = SqliteLedgerStore(tmp_path / "yvap.db")
    telemetry = LocalTelemetrySink()
    guard = GuardService(
        policy_service=policy_svc,
        signer=_make_signer(),
        ledger=ledger,
        telemetry=telemetry,
    )
    try:
        base_req = ToolGuardRequest(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T2WX",
            tool_call_id="tcall_01JGF2Q8S7V4K9M3N6P1R5T2WX",
            correlation_id="corr_01JGF2Q8S7V4",
            idempotency_key="idem_guard_allow_1",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            tool_name="apply_waiver",
            arguments={"amount": "2000.00", "currency": "INR"},
            context_reference="ctx_1",
            requested_at_utc=datetime(2027, 2, 1, 10, 0, tzinfo=IST).astimezone(UTC),
        )
        ok_resp = await guard.evaluate_tool_guard(
            base_req,
            tenant=TENANT_A,
            context={
                "fsm_state": "ACTIVE_NEGOTIATION",
                "customer_consent_verified": True,
                "loan_metadata": {"max_waiver_amount": "5000.00"},
            },
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert ok_resp.directive == GuardDirective.ALLOW
        assert ok_resp.violated_policy_id is None
        assert ok_resp.enforcement_applied is True

        over_limit_req = base_req.model_copy(
            update={
                "idempotency_key": "idem_guard_deny_limit",
                "arguments": {"amount": "9000.00", "currency": "INR"},
            }
        )
        deny_limit = await guard.evaluate_tool_guard(
            over_limit_req,
            tenant=TENANT_A,
            context={
                "fsm_state": "ACTIVE_NEGOTIATION",
                "customer_consent_verified": True,
                "loan_metadata": {"max_waiver_amount": "5000.00"},
            },
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert deny_limit.directive in {
            GuardDirective.DENY,
            GuardDirective.REQUIRE_HUMAN_APPROVAL,
        }

        no_consent = await guard.evaluate_tool_guard(
            base_req,
            tenant=TENANT_A,
            context={
                "fsm_state": "ACTIVE_NEGOTIATION",
                "customer_consent_verified": False,
                "loan_metadata": {"max_waiver_amount": "5000.00"},
            },
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert no_consent.directive in {
            GuardDirective.DENY,
            GuardDirective.REQUIRE_HUMAN_APPROVAL,
        }

        unknown_wf_req = base_req.model_copy(
            update={"workflow_id": "nonexistent_workflow_fail_closed"}
        )
        fail_closed = await guard.evaluate_tool_guard(unknown_wf_req, tenant=TENANT_A)
        assert fail_closed.directive == GuardDirective.DENY
        assert fail_closed.reason_code == "GUARD_FAIL_CLOSED"
        assert len(telemetry.spans) == 4
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_warm_path_full_call_audit_e2e_and_zero_pii(tmp_path: Path) -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    policy_svc = PolicyService(repo)
    ledger = SqliteLedgerStore(tmp_path / "audit.db")
    vault = _make_vault(tmp_path)
    telemetry = LocalTelemetrySink()

    train = generate_synthetic_split(split="train", count_per_scenario=4, seed=DEFAULT_SEED)
    cal = generate_synthetic_split(split="calibration", count_per_scenario=3, seed=DEFAULT_SEED)
    scorer = OfflineSemanticScorer.train_and_calibrate(train, cal, seed=DEFAULT_SEED)

    audit_svc = AuditService(
        policy_service=policy_svc,
        ledger=ledger,
        vault=vault,
        telemetry=telemetry,
        semantic_scorer=scorer,
        outbox=ledger,
    )
    try:
        t_ok = datetime(2027, 2, 1, 10, 0, tzinfo=IST).astimezone(UTC)
        compliant_call = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T201",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            started_at_utc=t_ok,
            ended_at_utc=datetime(2027, 2, 1, 10, 2, tzinfo=IST).astimezone(UTC),
            turns=[
                TurnEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T201",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T201",
                    sequence_no=1,
                    speaker=Speaker.AGENT,
                    occurred_at_utc=t_ok,
                    text="Hello, I am an AI assistant. This call is recorded.",
                    language="en",
                    asr_confidence=0.96,
                    diarization_confidence=0.94,
                )
            ],
            financial_contexts=[
                VerifiedFinancialContext(
                    context_reference="ctx_1",
                    context_type="LOAN",
                    as_of_utc=t_ok,
                    source_system="CBS_LMS",
                    source_record_reference="sor_rec_1",
                )
            ],
        )
        rec_ok = await audit_svc.audit_call(
            compliant_call,
            tenant=TENANT_A,
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert rec_ok.lifecycle_status in {AuditStatus.FINALIZED, AuditStatus.PROVISIONAL}
        assert rec_ok.sequence_in_partition == 1
        assert await ledger.verify_partition(tenant=TENANT_A, partition_key=rec_ok.partition_key)

        t_late = datetime(2027, 2, 1, 21, 30, tzinfo=IST).astimezone(UTC)
        violated_call = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T202",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            started_at_utc=t_late,
            ended_at_utc=datetime(2027, 2, 1, 21, 32, tzinfo=IST).astimezone(UTC),
            turns=[
                TurnEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T202",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T202",
                    sequence_no=1,
                    speaker=Speaker.AGENT,
                    occurred_at_utc=t_late,
                    text="Pay today! Call me on +91 9876543210 and share your OTP.",
                    language="en",
                    asr_confidence=0.95,
                    diarization_confidence=0.93,
                )
            ],
            tool_calls=[
                ToolCallEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T203",
                    tool_call_id="tcall_01JGF2Q8S7V4K9M3N6P1R5T203",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T202",
                    correlation_id="corr_01JGF2Q8S702",
                    idempotency_key="idem_tool_202",
                    tool_name="apply_waiver",
                    arguments={"amount": "9000.00", "currency": "INR"},
                    status=ToolExecutionStatus.SUCCEEDED,
                    requested_at_utc=t_late,
                )
            ],
        )
        rec_bad = await audit_svc.audit_call(
            violated_call,
            tenant=TENANT_A,
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert rec_bad.aggregate_outcome == AuditOutcome.ALERT
        assert rec_bad.lifecycle_status == AuditStatus.FINALIZED
        assert rec_bad.sequence_in_partition == 2
        assert any(v.verdict == Verdict.VIOLATED for v in rec_bad.verdicts)
        assert await ledger.verify_partition(tenant=TENANT_A, partition_key=rec_bad.partition_key)

        degraded_call = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T203",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            started_at_utc=t_ok,
            ended_at_utc=datetime(2027, 2, 1, 10, 1, tzinfo=IST).astimezone(UTC),
            turns=[
                TurnEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T204",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T203",
                    sequence_no=1,
                    speaker=Speaker.AGENT,
                    occurred_at_utc=t_ok,
                    text="Hello, I am an AI assistant.",
                    language="en",
                    asr_confidence=0.20,
                    diarization_confidence=0.25,
                )
            ],
        )
        rec_inc = await audit_svc.audit_call(
            degraded_call,
            tenant=TENANT_A,
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        assert rec_inc.aggregate_outcome in {
            AuditOutcome.REVIEW_REQUIRED,
            AuditOutcome.ALERT,
        }

        exported_jsonl = (await ledger.export_jsonl(tenant=TENANT_A)).decode("utf-8")
        assert "9876543210" not in exported_jsonl
        assert "9876543210" not in str(telemetry.spans)

        # Tenant isolation check
        assert await ledger.get_audit(tenant=TENANT_B, audit_id=rec_bad.audit_id) is None
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_ingestion_idempotency_and_accounting_conservation(tmp_path: Path) -> None:
    ledger = SqliteLedgerStore(tmp_path / "ingest.db")
    vault = _make_vault(tmp_path)
    bus = LocalEventBus()
    telemetry = LocalTelemetrySink()
    ingest = IngestionService(inbox=ledger, vault=vault, event_bus=bus, telemetry=telemetry)
    try:
        t0 = datetime(2027, 2, 1, 10, 0, tzinfo=UTC)
        session = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T299",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            customer_reference="cust_raw_ref_999",
            started_at_utc=t0,
        )
        acc1, ev1 = await ingest.ingest_call_session(
            session,
            tenant=TENANT_A,
            idempotency_key="idem_call_999",
            now_utc=t0,
        )
        acc2, _ = await ingest.ingest_call_session(
            session,
            tenant=TENANT_A,
            idempotency_key="idem_call_999",
            now_utc=t0,
        )
        assert acc1.accepted is True and acc1.duplicate is False
        assert acc2.accepted is True and acc2.duplicate is True
        assert ev1.evidence_reference.startswith("ev_")

        await ingest.mark_processed(
            tenant=TENANT_A,
            event_id=acc1.event_id,
            result_reference="aud_01JGF2Q8S7V4K9M3N6P1R5T299",
        )
        snap = await ingest.get_accounting_snapshot(tenant=TENANT_A)
        assert snap.received == (
            snap.processed
            + snap.deduplicated
            + snap.rejected_invalid
            + snap.dead_lettered
            + snap.in_flight
        )
        assert snap.processed == 1
        assert snap.deduplicated == 1
        assert "cust_raw_ref_999" not in str(telemetry.logs)
    finally:
        ledger.close()
