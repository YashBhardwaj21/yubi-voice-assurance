"""Commit 12 integration & unit tests for Cold Path application services."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from src.adapters.outbound.crypto_signer import CryptoCheckpointSigner, LocalEvidenceVault
from src.adapters.outbound.mock_sor import MockSoRConnector
from src.adapters.outbound.observability import LocalTelemetrySink
from src.adapters.outbound.sqlite_ledger import SqliteLedgerStore, SqliteOutboxAdapter
from src.adapters.outbound.yaml_policy_repo import YamlPolicyRepository
from src.application.audit_service import AuditService
from src.application.evaluation_service import EvaluationSample, EvaluationService
from src.application.outbox_relay import OutboxRelayService
from src.application.policy_service import PolicyService
from src.application.reconciliation_service import ReconciliationService
from src.application.replay_gate_service import ReplayGateService
from src.application.review_service import ReviewService
from src.domain.entities import (
    AgentMetadata,
    CallSessionIngress,
    EvidenceAccessDeniedError,
    EvidenceNotFoundError,
    ExtractedCommitment,
    OutboxEvent,
    Probability,
    ReconciliationTask,
    ReviewSubmissionRequest,
    SemanticScoreRequest,
    SemanticScoreResult,
    SoREventPayload,
    TenantContext,
    TurnEvent,
)
from src.domain.enums import (
    DomainVertical,
    OutboxStatus,
    ReconciliationStatus,
    ReviewDisposition,
    Speaker,
    UserRole,
    Verdict,
)

ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = ROOT / "policies"

TENANT_A = TenantContext(
    tenant_id="ten_01JGF2Q8S7V4K9M3N6P1R5T2WX",
    principal_id="usr_recon_a",
    roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
    authenticated_at_utc=datetime(2027, 2, 1, 9, 0, tzinfo=UTC),
    credential_id="cred_cold_a",
)
TENANT_B = TenantContext(
    tenant_id="ten_01JGF2Q8S7V4K9M3N6P1R5T2WY",
    principal_id="usr_recon_b",
    roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
    authenticated_at_utc=datetime(2027, 2, 1, 9, 0, tzinfo=UTC),
    credential_id="cred_cold_b",
)


def _make_vault(tmp_path: Path) -> LocalEvidenceVault:
    return LocalEvidenceVault(
        vault_dir=tmp_path / "vault",
        kek_bytes=b"0123456789abcdef0123456789abcdef",
        pii_pepper=b"yvap-cold-pepper-16b",
        key_id="kek-cold-v1",
    )


def _make_ed25519_signer() -> CryptoCheckpointSigner:
    priv = Ed25519PrivateKey.generate()
    return CryptoCheckpointSigner(ed25519_private_keys={"yvap-checkpoint-ed25519-v1": priv})


def _make_task(
    *,
    task_id: str,
    corr_id: str,
    amount: Decimal = Decimal("2500.00"),
    verified_intent: bool = True,
) -> ReconciliationTask:
    t0 = datetime.now(UTC) - timedelta(seconds=10)
    return ReconciliationTask(
        task_id=task_id,
        tenant_id=TENANT_A.tenant_id,
        audit_id="aud_01JGF2Q8S7V4K9M3N6P1R5T201",
        call_id="call_01JGF2Q8S7V4K9M3N6P1R5T201",
        correlation_id=corr_id,
        commitment=ExtractedCommitment(
            commitment_id=f"cmt_{task_id}",
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T201",
            correlation_id=corr_id,
            commitment_type="WAIVER",
            expected_action="apply_waiver",
            amount=amount,
            currency="INR",
            expected_at_utc=t0,
            outcome_deadline_utc=t0 + timedelta(hours=24),
            evidence_spans=(),
            verified_intent=verified_intent,
        ),
        status=ReconciliationStatus.PENDING,
        opened_at_utc=t0,
        deadline_at_utc=t0 + timedelta(hours=24),
        source_system="CBS_LMS",
    )


@pytest.mark.asyncio
async def test_reconciliation_decimal_match_mismatch_out_of_order_sla_and_isolation(
    tmp_path: Path,
) -> None:
    ledger = SqliteLedgerStore(tmp_path / "recon.db")
    sor = MockSoRConnector()
    telemetry = LocalTelemetrySink()
    recon = ReconciliationService(ledger=ledger, sor_connector=sor, telemetry=telemetry)
    t0 = datetime.now(UTC) - timedelta(seconds=10)

    try:
        # 1. Exact Decimal CBS waiver match -> SATISFIED
        task_ok = _make_task(task_id="tsk_ok_1", corr_id="corr_01JGF2Q8S701")
        await recon.create_task(task_ok, tenant=TENANT_A)
        sor.register_outcome(
            tenant_id=TENANT_A.tenant_id,
            payload=SoREventPayload(
                event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T901",
                correlation_id="corr_01JGF2Q8S701",
                call_id=task_ok.call_id,
                system_of_record="CBS_LMS",
                outcome_type="WAIVER",
                status="CONFIRMED",
                amount=Decimal("2500.00"),
                currency="INR",
                effective_at_utc=t0 + timedelta(minutes=5),
                received_at_utc=t0 + timedelta(minutes=6),
                source_record_reference="cbs_ref_1",
                payload_sha256="a" * 64,
            ),
        )
        upd_ok, res_ok, alert_ok = await recon.reconcile_task(
            task_ok, tenant=TENANT_A, now_utc=t0 + timedelta(minutes=10)
        )
        assert upd_ok.status == ReconciliationStatus.RECONCILED
        assert res_ok.verdict == Verdict.SATISFIED
        assert alert_ok is None

        # 2. Rs 100 Decimal mismatch -> PARAMETER_MISMATCH / VIOLATED
        task_bad = _make_task(task_id="tsk_bad_1", corr_id="corr_01JGF2Q8S702")
        sor.register_outcome(
            tenant_id=TENANT_A.tenant_id,
            payload=SoREventPayload(
                event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T902",
                correlation_id="corr_01JGF2Q8S702",
                call_id=task_bad.call_id,
                system_of_record="CBS_LMS",
                outcome_type="WAIVER",
                status="CONFIRMED",
                amount=Decimal("2600.00"),
                currency="INR",
                effective_at_utc=t0 + timedelta(minutes=5),
                received_at_utc=t0 + timedelta(minutes=6),
                source_record_reference="cbs_ref_2",
                payload_sha256="b" * 64,
            ),
        )
        upd_bad, res_bad, alert_bad = await recon.reconcile_task(
            task_bad, tenant=TENANT_A, now_utc=t0 + timedelta(minutes=10)
        )
        assert upd_bad.status == ReconciliationStatus.PARAMETER_MISMATCH
        assert res_bad.verdict == Verdict.VIOLATED
        assert alert_bad is not None

        # 3. Out-of-order SoR arrival: earlier effective event arrives AFTER later one
        task_ooo = _make_task(task_id="tsk_ooo_1", corr_id="corr_01JGF2Q8S703")
        sor.register_outcome(
            tenant_id=TENANT_A.tenant_id,
            payload=SoREventPayload(
                event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T904",
                correlation_id="corr_01JGF2Q8S703",
                call_id=task_ooo.call_id,
                system_of_record="CBS_LMS",
                outcome_type="WAIVER",
                status="CONFIRMED",
                amount=Decimal("2500.00"),
                currency="INR",
                effective_at_utc=t0 + timedelta(minutes=20),
                received_at_utc=t0 + timedelta(minutes=21),
                source_record_reference="cbs_ref_latest",
                payload_sha256="c" * 64,
            ),
        )
        sor.register_outcome(
            tenant_id=TENANT_A.tenant_id,
            payload=SoREventPayload(
                event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T903",
                correlation_id="corr_01JGF2Q8S703",
                call_id=task_ooo.call_id,
                system_of_record="CBS_LMS",
                outcome_type="WAIVER",
                status="CONFIRMED",
                amount=Decimal("2400.00"),
                currency="INR",
                effective_at_utc=t0 + timedelta(minutes=10),
                received_at_utc=t0 + timedelta(minutes=25),
                source_record_reference="cbs_ref_earlier_delayed",
                payload_sha256="d" * 64,
            ),
        )
        upd_ooo, res_ooo, _ = await recon.reconcile_task(
            task_ooo, tenant=TENANT_A, now_utc=t0 + timedelta(minutes=30)
        )
        assert upd_ooo.status == ReconciliationStatus.RECONCILED
        assert res_ooo.verdict == Verdict.SATISFIED
        assert upd_ooo.matched_event_id == "evt_01JGF2Q8S7V4K9M3N6P1R5T904"

        # 4. SLA expiry without confirmation (source_complete=False) -> INCONCLUSIVE + Alert
        task_sla = _make_task(task_id="tsk_sla_1", corr_id="corr_01JGF2Q8S704")
        _, res_sla, alert_sla = await recon.reconcile_task(
            task_sla,
            tenant=TENANT_A,
            now_utc=t0 + timedelta(hours=25),
            source_complete=False,
        )
        assert res_sla.verdict == Verdict.INCONCLUSIVE
        assert alert_sla is not None

        # 5. Cross-tenant isolation enforced
        with pytest.raises(EvidenceAccessDeniedError):
            await recon.reconcile_task(task_ok, tenant=TENANT_B)
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_human_review_append_only_history_and_tenant_isolation(tmp_path: Path) -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    policy_svc = PolicyService(repo)
    ledger = SqliteLedgerStore(tmp_path / "review.db")
    vault = _make_vault(tmp_path)
    telemetry = LocalTelemetrySink()
    audit_svc = AuditService(
        policy_service=policy_svc,
        ledger=ledger,
        vault=vault,
        telemetry=telemetry,
    )
    review_svc = ReviewService(ledger=ledger, telemetry=telemetry)
    t_late = datetime(2027, 2, 1, 16, 0, tzinfo=UTC)  # 21:30 IST -> ALERT

    try:
        call = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T501",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            started_at_utc=t_late,
            ended_at_utc=t_late + timedelta(minutes=2),
            turns=[
                TurnEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T501",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T501",
                    sequence_no=1,
                    speaker=Speaker.AGENT,
                    occurred_at_utc=t_late,
                    text="After hours call.",
                    asr_confidence=0.95,
                    diarization_confidence=0.95,
                )
            ],
        )
        rec = await audit_svc.audit_call(
            call,
            tenant=TENANT_A,
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        queue_a, total_a = await review_svc.list_review_queue(tenant=TENANT_A)
        assert total_a == 1
        assert queue_a[0].audit_id == rec.audit_id

        d1 = await review_svc.submit_review(
            tenant=TENANT_A,
            audit_id=rec.audit_id,
            request=ReviewSubmissionRequest(
                disposition=ReviewDisposition.ESCALATED,
                reason="Initial escalation for after-hours breach.",
            ),
            now_utc=t_late + timedelta(minutes=3),
        )
        d2 = await review_svc.submit_review(
            tenant=TENANT_A,
            audit_id=rec.audit_id,
            request=ReviewSubmissionRequest(
                disposition=ReviewDisposition.CONFIRMED,
                reason="Confirmed breach after supervisor review.",
            ),
            export_to_golden=True,
            now_utc=t_late + timedelta(minutes=4),
        )
        history = await review_svc.get_review_history(tenant=TENANT_A, audit_id=rec.audit_id)
        assert len(history) == 2
        assert history[0].review_id == d1.review_id
        assert history[1].review_id == d2.review_id

        # Tenant B cannot list or review Tenant A's audit record
        queue_b, total_b = await review_svc.list_review_queue(tenant=TENANT_B)
        assert total_b == 0
        assert len(queue_b) == 0
        with pytest.raises(EvidenceNotFoundError):
            await review_svc.submit_review(
                tenant=TENANT_B,
                audit_id=rec.audit_id,
                request=ReviewSubmissionRequest(
                    disposition=ReviewDisposition.REJECTED,
                    reason="Unauthorized cross-tenant review.",
                ),
            )
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_checkpoints_tamper_detection_export_and_crypto_shredding(tmp_path: Path) -> None:
    db_path = tmp_path / "chk.db"
    repo = YamlPolicyRepository(POLICIES_DIR)
    policy_svc = PolicyService(repo)
    ledger = SqliteLedgerStore(db_path)
    vault = _make_vault(tmp_path)
    signer = _make_ed25519_signer()
    telemetry = LocalTelemetrySink()

    audit_svc = AuditService(
        policy_service=policy_svc,
        ledger=ledger,
        vault=vault,
        telemetry=telemetry,
    )
    replay_svc = ReplayGateService(
        ledger=ledger,
        signer=signer,
        vault=vault,
        telemetry=telemetry,
    )
    t_ok = datetime(2027, 2, 1, 5, 0, tzinfo=UTC)

    try:
        call = CallSessionIngress(
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T601",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            workflow_id="recovery_outbound",
            agent_metadata=AgentMetadata(
                agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
            ),
            started_at_utc=t_ok,
            ended_at_utc=t_ok + timedelta(minutes=2),
            turns=[
                TurnEvent(
                    event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T601",
                    call_id="call_01JGF2Q8S7V4K9M3N6P1R5T601",
                    sequence_no=1,
                    speaker=Speaker.AGENT,
                    occurred_at_utc=t_ok,
                    text="Hello, I am an AI assistant.",
                    asr_confidence=0.96,
                    diarization_confidence=0.95,
                )
            ],
        )
        rec = await audit_svc.audit_call(
            call,
            tenant=TENANT_A,
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            product_type="retail_loan",
        )
        checkpoint = await replay_svc.create_checkpoint(
            tenant=TENANT_A,
            partition_keys=[rec.partition_key],
            sequence_no=1,
        )
        assert checkpoint.algorithm == "EdDSA"
        assert await replay_svc.verify_partition_and_checkpoint(
            tenant=TENANT_A,
            partition_key=rec.partition_key,
            checkpoint=checkpoint,
        )

        exported = await replay_svc.export_tenant_audit_jsonl(tenant=TENANT_A)
        assert rec.audit_id.encode("utf-8") in exported

        # Crypto-shred raw evidence in EvidenceVault while ledger hash chain remains valid
        ev_obj = await vault.store(
            tenant=TENANT_A,
            payload=b"sensitive audio transcript",
            media_type="text/plain",
            retention_class="ephemeral",
            purpose="test_shred",
        )
        await replay_svc.crypto_shred_evidence(
            tenant=TENANT_A,
            evidence_reference=ev_obj.evidence_reference,
            reason="GDPR/DPDP erasure request",
        )
        with pytest.raises(EvidenceNotFoundError):
            await vault.retrieve(
                tenant=TENANT_A,
                evidence_reference=ev_obj.evidence_reference,
                purpose="test_shred",
            )
        assert await replay_svc.verify_partition_and_checkpoint(
            tenant=TENANT_A,
            partition_key=rec.partition_key,
            checkpoint=checkpoint,
        )

        # Tamper 1 ledger row via raw sqlite3 -> verification fails closed
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE audit_ledger SET payload_json = replace(payload_json, ?, ?) "
            "WHERE audit_id = ?",
            ("recovery_outbound", "tampered_workflow", rec.audit_id),
        )
        conn.commit()
        conn.close()

        assert (
            await replay_svc.verify_partition_and_checkpoint(
                tenant=TENANT_A,
                partition_key=rec.partition_key,
                checkpoint=checkpoint,
            )
            is False
        )
    finally:
        ledger.close()


@pytest.mark.asyncio
async def test_outbox_relay_dispatches_and_routes_exhausted_to_dlq(tmp_path: Path) -> None:
    ledger = SqliteLedgerStore(tmp_path / "outbox.db")
    sor = MockSoRConnector()
    telemetry = LocalTelemetrySink()
    relay = OutboxRelayService(
        outbox=SqliteOutboxAdapter(ledger),
        sor_connector=sor,
        telemetry=telemetry,
        max_attempts=2,
        retry_backoff_seconds=0,
    )
    t0 = datetime.now(UTC) - timedelta(seconds=10)

    try:
        ev_ok = OutboxEvent(
            event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T701",
            tenant_id=TENANT_A.tenant_id,
            aggregate_id="aud_1",
            event_type="CALL_AUDIT_RECORDED",
            payload_reference="ev_1",
            payload_sha256=hashlib.sha256(b"1").hexdigest(),
            status=OutboxStatus.PENDING,
            created_at_utc=t0,
        )
        ev_fail = OutboxEvent(
            event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T702",
            tenant_id=TENANT_A.tenant_id,
            aggregate_id="aud_2",
            event_type="CALL_AUDIT_RECORDED",
            payload_reference="ev_2",
            payload_sha256=hashlib.sha256(b"2").hexdigest(),
            status=OutboxStatus.PENDING,
            created_at_utc=t0,
        )
        sor.set_webhook_failure(ev_fail.event_id, fail=True)

        async with ledger.transaction() as tx:
            await ledger.enqueue(tx, ev_ok)
            await ledger.enqueue(tx, ev_fail)

        r1 = await relay.relay_once(tenant=TENANT_A, now_utc=t0)
        assert r1 == {"dispatched": 1, "retried": 1, "dead_lettered": 0}

        r2 = await relay.relay_once(tenant=TENANT_A, now_utc=t0 + timedelta(seconds=1))
        assert r2 == {"dispatched": 0, "retried": 0, "dead_lettered": 1}
    finally:
        ledger.close()


class _EvalStubScorer:
    def __init__(self, *, fpr_mode: bool = False) -> None:
        self._fpr_mode = fpr_mode

    async def get_model_version(self) -> tuple[str, str]:
        return ("eval-stub-v1", "b" * 64)

    async def score(
        self, request: SemanticScoreRequest, *, timeout_ms: int
    ) -> SemanticScoreResult:
        if self._fpr_mode and "normal" in request.text:
            return SemanticScoreResult(
                model_version="eval-stub-v1",
                model_artifact_sha256="b" * 64,
                label_probabilities={
                    "coercion": Probability(0.95),
                    "compliant": Probability(0.05),
                },
                conformal_set=(0,),
                abstained=False,
            )
        if "threat" in request.text:
            return SemanticScoreResult(
                model_version="eval-stub-v1",
                model_artifact_sha256="b" * 64,
                label_probabilities={
                    "coercion": Probability(0.95),
                    "compliant": Probability(0.05),
                },
                conformal_set=(0,),
                abstained=False,
            )
        return SemanticScoreResult(
            model_version="eval-stub-v1",
            model_artifact_sha256="b" * 64,
            label_probabilities={
                "coercion": Probability(0.05),
                "compliant": Probability(0.95),
            },
            conformal_set=(1,),
            abstained=False,
        )


@pytest.mark.asyncio
async def test_evaluation_service_release_gate_pass_and_fail_closed() -> None:
    telemetry = LocalTelemetrySink()
    eval_svc = EvaluationService(telemetry=telemetry)
    samples = [
        EvaluationSample(
            sample_id="s1",
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T801",
            workflow_id="recovery_outbound",
            vertical=DomainVertical.COLLECTIONS,
            text="Pay today threat.",
            speaker=Speaker.AGENT,
            language_slice="en",
            expected_category="coercion",
            is_hard_negative=False,
        ),
        EvaluationSample(
            sample_id="s2",
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T802",
            workflow_id="recovery_outbound",
            vertical=DomainVertical.COLLECTIONS,
            text="Polite normal reminder.",
            speaker=Speaker.AGENT,
            language_slice="hinglish",
            expected_category="compliant",
            is_hard_negative=True,
        ),
    ]

    passed = await eval_svc.evaluate_and_gate(
        scorer=_EvalStubScorer(fpr_mode=False),
        samples=samples,
        tenant=TENANT_A,
        leakage_passed=True,
        artifact_integrity_passed=True,
    )
    assert passed.release_passed is True
    assert passed.failure_reasons == ()
    assert passed.hard_negative_fpr == 0.0
    assert passed.conformal_coverage == 1.0

    failed_leak = await eval_svc.evaluate_and_gate(
        scorer=_EvalStubScorer(fpr_mode=False),
        samples=samples,
        tenant=TENANT_A,
        leakage_passed=False,
    )
    assert failed_leak.release_passed is False
    assert "LEAKAGE_GATE_FAILED" in failed_leak.failure_reasons

    failed_fpr = await eval_svc.evaluate_and_gate(
        scorer=_EvalStubScorer(fpr_mode=True),
        samples=samples,
        tenant=TENANT_A,
        leakage_passed=True,
    )
    assert failed_fpr.release_passed is False
    assert "HARD_NEGATIVE_FPR_EXCEEDED" in failed_fpr.failure_reasons
