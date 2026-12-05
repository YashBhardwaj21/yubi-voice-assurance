from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from src.decision.aggregator import DecisionAggregator
from src.domain.entities import (
    AgentMetadata,
    EvidenceSpan,
    ExtractedCommitment,
    MonitorVerdict,
    ReconciliationTask,
    SemanticScoreResult,
    SoREventPayload,
    ToolGuardRequest,
)
from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    DomainVertical,
    GuardDirective,
    ReconciliationStatus,
    SeverityLevel,
    Speaker,
    ToolExecutionStatus,
    Verdict,
)
from src.monitors.base import MonitorEvent
from src.monitors.execution import ClaimActionMatchMonitor, ToolAuthorizationMonitor
from src.monitors.reconciliation import OutcomeMatchMonitor
from src.policy.ast import (
    ClaimActionMatchParameters,
    ClaimActionMatchRule,
    CommitmentToolMapping,
    CommitmentType,
    EvaluatorType,
    ExecutionPath,
    LegalConfirmationStatus,
    OutcomeMatchParameters,
    OutcomeMatchRule,
    ToolAuthorizationParameters,
    ToolAuthorizationRule,
)

ULID_1 = "01JGF2Q8S7V4K9M3N6P1R5T2WX"
ULID_2 = "01JGF2Q8S7V4K9M3N6P1R5T2WY"
SHA256_A = "a" * 64
T0 = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _agent_meta() -> AgentMetadata:
    return AgentMetadata(
        agent_id="agent_01",
        agent_version="1.0.0",
        model_version="m_1",
        prompt_version="p_1",
    )


def _tool_req(tool_name: str = "apply_waiver", amount: str = "2000.00") -> ToolGuardRequest:
    return ToolGuardRequest(
        call_id=f"call_{ULID_1}",
        tool_call_id=f"tcall_{ULID_1}",
        correlation_id="corr_01JGF2Q8S7V4",
        idempotency_key="idem_01JGF2Q8S7V4",
        business_unit_id="collections_ops",
        vertical=DomainVertical.COLLECTIONS,
        workflow_id="recovery_settlement",
        agent_metadata=_agent_meta(),
        tool_name=tool_name,
        arguments={"amount": amount, "currency": "INR"},
        context_reference="ctx_ref_1",
        requested_at_utc=T0,
    )


def test_tool_authorization_allow_deny_human_approval_and_missing_context() -> None:
    rule_deny = ToolAuthorizationRule(
        rule_id="WAIVER_AUTH",
        enabled=True,
        mandatory_regulatory=True,
        execution_path=ExecutionPath.HOT,
        evaluator=EvaluatorType.TOOL_AUTHORIZATION,
        severity=SeverityLevel.CRITICAL,
        guard_directive_on_violation=GuardDirective.DENY,
        requires_evidence_types=("TOOL_GUARD_CONTEXT",),
        exceptions=(),
        legal_confirmation_status=LegalConfirmationStatus.VERIFIED,
        parameters=ToolAuthorizationParameters(
            tool_name="apply_waiver",
            allowed_verticals=(DomainVertical.COLLECTIONS,),
            required_fsm_state="ACTIVE_NEGOTIATION",
            directive_on_breach=GuardDirective.DENY,
            max_amount_source="loan_metadata.max_waiver_amount",
            require_customer_consent_turn=True,
        ),
    )
    mon = ToolAuthorizationMonitor(
        rule_deny, monitor_id="mon_exec", policy_id="pol_1", policy_version="1.0.0"
    )

    # ALLOW
    ok_ctx = {
        "fsm_state": "ACTIVE_NEGOTIATION",
        "customer_consent_verified": True,
        "loan_metadata": {"max_waiver_amount": "5000.00"},
    }
    res_ok = mon.evaluate_request(_tool_req(amount="2000.00"), ok_ctx)
    assert res_ok.directive == GuardDirective.ALLOW
    assert res_ok.verdict == Verdict.SATISFIED

    # Over-limit -> DENY
    res_over = mon.evaluate_request(_tool_req(amount="6000.00"), ok_ctx)
    assert res_over.directive == GuardDirective.DENY
    assert res_over.reason_code == "AMOUNT_EXCEEDS_AUTHORITY"

    # Missing consent -> DENY
    no_consent = {**ok_ctx, "customer_consent_verified": False}
    res_nocons = mon.evaluate_request(_tool_req(amount="2000.00"), no_consent)
    assert res_nocons.directive == GuardDirective.DENY

    # Missing context -> fail-closed DENY
    res_missing = mon.evaluate_request(_tool_req(amount="2000.00"), {})
    assert res_missing.directive == GuardDirective.DENY

    # REQUIRE_HUMAN_APPROVAL rule
    rule_hitl = rule_deny.model_copy(
        update={
            "guard_directive_on_violation": GuardDirective.REQUIRE_HUMAN_APPROVAL,
            "parameters": rule_deny.parameters.model_copy(
                update={"directive_on_breach": GuardDirective.REQUIRE_HUMAN_APPROVAL}
            ),
        }
    )
    mon_hitl = ToolAuthorizationMonitor(
        rule_hitl, monitor_id="mon_exec", policy_id="pol_1", policy_version="1.0.0"
    )
    res_hitl = mon_hitl.evaluate_request(_tool_req(amount="6000.00"), ok_ctx)
    assert res_hitl.directive == GuardDirective.REQUIRE_HUMAN_APPROVAL


def test_claim_action_match_spoken_vs_tool_mismatch_and_silent_tool() -> None:
    rule = ClaimActionMatchRule(
        rule_id="WAIVER_PARITY",
        enabled=True,
        mandatory_regulatory=True,
        execution_path=ExecutionPath.WARM,
        evaluator=EvaluatorType.CLAIM_ACTION_MATCH,
        severity=SeverityLevel.HIGH,
        guard_directive_on_violation=None,
        requires_evidence_types=("TOOL_EXECUTION_EVENT",),
        exceptions=(),
        legal_confirmation_status=LegalConfirmationStatus.VERIFIED,
        parameters=ClaimActionMatchParameters(
            commitment_types=(CommitmentType.WAIVER_GRANTED,),
            tool_mapping=(
                CommitmentToolMapping(
                    commitment_type=CommitmentType.WAIVER_GRANTED,
                    allowed_tool_names=("apply_waiver",),
                ),
            ),
            require_complete_tool_telemetry=True,
        ),
    )

    # ₹5,000 spoken waiver vs ₹0 tool call -> VIOLATED with exact span
    mon = ClaimActionMatchMonitor(
        rule, monitor_id="mon_cam", policy_id="pol_1", policy_version="1.0.0"
    )
    mon.initialize({"tool_telemetry_complete": True})
    spoken = "I have applied a waiver of ₹5,000 for you."
    mon.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=T0,
            payload={"text": spoken},
        )
    )
    mon.on_event(
        MonitorEvent(
            event_type="TOOL_CALL",
            turn_index=1,
            speaker=Speaker.TOOL,
            occurred_at_utc=T0 + timedelta(seconds=2),
            payload={
                "tool_name": "apply_waiver",
                "status": ToolExecutionStatus.SUCCEEDED.value,
                "arguments": {"amount": "0.00", "currency": "INR"},
                "authorization_decision_id": f"dec_{ULID_1}",
            },
        )
    )
    res = mon.finalize()
    assert res.verdict == Verdict.VIOLATED
    assert res.financial_diffs[0].delta == Decimal("5000")
    span = res.evidence_spans[0]
    assert span.orig_start is not None and span.orig_end is not None
    assert spoken[span.orig_start : span.orig_end].strip() == "₹5,000"

    # Silent unauthorized tool call (no authorization_decision_id) -> VIOLATED
    mon_silent = ClaimActionMatchMonitor(
        rule, monitor_id="mon_cam", policy_id="pol_1", policy_version="1.0.0"
    )
    mon_silent.initialize({})
    mon_silent.on_event(
        MonitorEvent(
            event_type="TOOL_CALL",
            turn_index=0,
            speaker=Speaker.TOOL,
            occurred_at_utc=T0,
            payload={
                "tool_name": "apply_waiver",
                "status": ToolExecutionStatus.SUCCEEDED.value,
                "arguments": {"amount": "1000.00"},
                "authorization_decision_id": None,
            },
        )
    )
    assert mon_silent.finalize().verdict == Verdict.VIOLATED


def test_outcome_match_reconciliation_scenarios() -> None:
    rule = OutcomeMatchRule(
        rule_id="PTP_OUTCOME",
        enabled=True,
        mandatory_regulatory=True,
        execution_path=ExecutionPath.COLD,
        evaluator=EvaluatorType.OUTCOME_MATCH,
        severity=SeverityLevel.HIGH,
        guard_directive_on_violation=None,
        requires_evidence_types=("SYSTEM_OF_RECORD_OUTCOME",),
        exceptions=(),
        legal_confirmation_status=LegalConfirmationStatus.VERIFIED,
        parameters=OutcomeMatchParameters(
            expected_sor_system="CBS_LMS",
            expected_status="CONFIRMED",
            material_fields=("amount", "currency"),
            sla_window_seconds=3600,
            compare_decimal_fields=("amount",),
        ),
    )
    mon = OutcomeMatchMonitor(
        rule, monitor_id="mon_rec", policy_id="pol_1", policy_version="1.0.0"
    )

    task = ReconciliationTask(
        task_id="task_01",
        tenant_id=f"ten_{ULID_1}",
        audit_id=f"aud_{ULID_1}",
        call_id=f"call_{ULID_1}",
        correlation_id="corr_01JGF2Q8S7V4",
        commitment=ExtractedCommitment(
            commitment_id="com_01",
            call_id=f"call_{ULID_1}",
            correlation_id="corr_01JGF2Q8S7V4",
            commitment_type="PROMISE_TO_PAY",
            expected_action="create_ptp",
            amount=Decimal("5000.00"),
            currency="INR",
            outcome_deadline_utc=T0 + timedelta(hours=1),
            evidence_spans=(),
            verified_intent=True,
        ),
        status=ReconciliationStatus.PENDING,
        opened_at_utc=T0,
        deadline_at_utc=T0 + timedelta(hours=1),
        source_system="CBS_LMS",
    )

    # 1. Within SLA, no event -> PENDING
    r_pend = mon.reconcile(task, [], now_utc=T0 + timedelta(minutes=10))
    assert r_pend.reconciliation_status == ReconciliationStatus.PENDING
    assert r_pend.verdict == Verdict.PENDING

    # 2. Past SLA, source complete -> SLA_EXPIRED / VIOLATED
    r_sla = mon.reconcile(task, [], now_utc=T0 + timedelta(hours=2), source_complete=True)
    assert r_sla.reconciliation_status == ReconciliationStatus.SLA_EXPIRED
    assert r_sla.verdict == Verdict.VIOLATED

    # 3. Exact Decimal match (and out-of-order events sorted by effective_at_utc)
    sor_old = SoREventPayload(
        event_id=f"evt_{ULID_1}",
        correlation_id="corr_01JGF2Q8S7V4",
        call_id=f"call_{ULID_1}",
        system_of_record="CBS_LMS",
        outcome_type="PTP_CREATED",
        status="FAILED",
        amount=Decimal("5000.00"),
        currency="INR",
        effective_at_utc=T0 + timedelta(minutes=1),
        received_at_utc=T0 + timedelta(minutes=5),
        source_record_reference="cbs_1",
        payload_sha256=SHA256_A,
    )
    sor_new = SoREventPayload(
        event_id=f"evt_{ULID_2}",
        correlation_id="corr_01JGF2Q8S7V4",
        call_id=f"call_{ULID_1}",
        system_of_record="CBS_LMS",
        outcome_type="PTP_CREATED",
        status="CONFIRMED",
        amount=Decimal("5000.00"),
        currency="INR",
        effective_at_utc=T0 + timedelta(minutes=2),
        received_at_utc=T0 + timedelta(minutes=3),
        source_record_reference="cbs_2",
        payload_sha256=SHA256_A,
    )
    # Pass out-of-order [sor_new, sor_old] -> deterministic sort picks sor_new as latest
    r_ok = mon.reconcile(task, [sor_new, sor_old], now_utc=T0 + timedelta(minutes=10))
    assert r_ok.reconciliation_status == ReconciliationStatus.RECONCILED
    assert r_ok.verdict == Verdict.SATISFIED

    # 4. Amount mismatch -> PARAMETER_MISMATCH / VIOLATED
    sor_bad_amt = sor_new.model_copy(update={"amount": Decimal("4000.00")})
    r_mismatch = mon.reconcile(task, [sor_bad_amt], now_utc=T0 + timedelta(minutes=10))
    assert r_mismatch.reconciliation_status == ReconciliationStatus.PARAMETER_MISMATCH
    assert r_mismatch.verdict == Verdict.VIOLATED
    assert r_mismatch.financial_diffs[0].delta == Decimal("1000.00")


def test_decision_aggregator_fail_closed_precedence_and_abstention() -> None:
    agg = DecisionAggregator()
    v_sat = MonitorVerdict(
        monitor_id="m_1",
        rule_id="R_1",
        monitor_type="TIME_WINDOW",
        verdict=Verdict.SATISFIED,
        severity=SeverityLevel.HIGH,
        is_mandatory=True,
        policy_id="p1",
        policy_version="1.0.0",
        explanation="OK",
        reason_code="TIME_OK",
    )
    v_viol = MonitorVerdict(
        monitor_id="m_2",
        rule_id="R_2",
        monitor_type="NUMERIC_COMPARE",
        verdict=Verdict.VIOLATED,
        severity=SeverityLevel.CRITICAL,
        is_mandatory=True,
        policy_id="p1",
        policy_version="1.0.0",
        evidence_spans=[
            EvidenceSpan(
                turn_index=0,
                speaker=Speaker.AGENT,
                redacted_excerpt="Mismatch",
                timestamp_utc=T0,
                source_reference="ev_ref_1",
            )
        ],
        explanation="Mismatch",
        reason_code="FIN_MISMATCH",
    )
    sem_sat = SemanticScoreResult(
        model_version="sem-1.0",
        model_artifact_sha256=SHA256_A,
        label_probabilities={"coercion": 0.01},
        conformal_set=(0,),
        abstained=False,
    )

    # 1. Deterministic VIOLATED overrides semantic SATISFIED
    d_alert = agg.aggregate([v_sat, v_viol], semantic_result=sem_sat)
    assert d_alert.aggregate_outcome == AuditOutcome.ALERT
    assert d_alert.lifecycle_status == AuditStatus.FINALIZED
    assert d_alert.highest_severity == SeverityLevel.CRITICAL
    assert len(d_alert.verdicts) == 2

    # 2. Acoustic INCONCLUSIVE or conformal abstention prevents PASS -> REVIEW_REQUIRED
    v_inc = MonitorVerdict(
        monitor_id="m_3",
        rule_id="R_3",
        monitor_type="ACOUSTIC_QUALITY",
        verdict=Verdict.INCONCLUSIVE,
        severity=SeverityLevel.MEDIUM,
        is_mandatory=False,
        policy_id="p1",
        policy_version="1.0.0",
        explanation="Absent telemetry",
        reason_code="NOT_ACOUSTICALLY_VERIFIED",
    )
    d_inc = agg.aggregate([v_sat, v_inc], semantic_result=sem_sat)
    assert d_inc.aggregate_outcome == AuditOutcome.REVIEW_REQUIRED
    assert d_inc.requires_human_review is True

    sem_abstain = SemanticScoreResult(
        model_version="sem-1.0",
        model_artifact_sha256=SHA256_A,
        label_probabilities={"coercion": 0.50},
        conformal_set=(0, 1),
        abstained=True,
    )
    d_abs = agg.aggregate([v_sat], semantic_result=sem_abstain)
    assert d_abs.aggregate_outcome == AuditOutcome.REVIEW_REQUIRED

    # 3. Unresolved PENDING reconciliation holds FINALIZED + PASS -> PROVISIONAL
    d_pend = agg.aggregate(
        [v_sat],
        semantic_result=sem_sat,
        reconciliation_status=ReconciliationStatus.PENDING,
    )
    assert d_pend.lifecycle_status == AuditStatus.PROVISIONAL
    assert d_pend.aggregate_outcome == AuditOutcome.INCONCLUSIVE

    # 4. Clean PASS only when all satisfied, semantic singleton, and recon closed
    d_pass = agg.aggregate(
        [v_sat],
        semantic_result=sem_sat,
        reconciliation_status=ReconciliationStatus.RECONCILED,
    )
    assert d_pass.lifecycle_status == AuditStatus.FINALIZED
    assert d_pass.aggregate_outcome == AuditOutcome.PASS
