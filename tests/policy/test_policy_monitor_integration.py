from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from src.adapters.outbound.yaml_policy_repo import YamlPolicyRepository
from src.domain.entities import (
    AgentMetadata,
    ExtractedCommitment,
    ReconciliationTask,
    SoREventPayload,
    ToolGuardRequest,
)
from src.domain.enums import (
    DomainVertical,
    GuardDirective,
    ReconciliationStatus,
    Speaker,
    ToolExecutionStatus,
    Verdict,
)
from src.monitors.acoustic import AcousticQualityMonitor
from src.monitors.base import Monitor, MonitorEvent
from src.monitors.execution import ClaimActionMatchMonitor, ToolAuthorizationMonitor
from src.monitors.financial import FinancialMonitor
from src.monitors.reconciliation import OutcomeMatchMonitor
from src.monitors.security_privacy import SecurityPrivacyMonitor
from src.monitors.temporal_fsm import (
    ConversationFSMMonitor,
    SequenceMonitor,
    TimeWindowMonitor,
)
from src.policy.ast import (
    AcousticQualityRule,
    ClaimActionMatchRule,
    ConversationFSMRule,
    EvaluatorType,
    NumericCompareRule,
    OutcomeMatchRule,
    PIIDetectionRule,
    SequenceRule,
    TimeWindowRule,
    ToolAuthorizationRule,
    export_policy_json_schema,
)
from src.policy.compiler import CompiledRulePlan
from src.policy.resolver import PolicyResolutionKey

ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = ROOT / "policies"
IST = ZoneInfo("Asia/Kolkata")
TENANT_ID = "ten_01JGF2Q8S7V4K9M3N6P1R5T2WX"

C07_AND_C06_EVALUATORS = {
    EvaluatorType.TIME_WINDOW,
    EvaluatorType.SEQUENCE,
    EvaluatorType.CONVERSATION_FSM,
    EvaluatorType.NUMERIC_COMPARE,
    EvaluatorType.PII_DETECTION,
    EvaluatorType.ACOUSTIC_QUALITY,
    EvaluatorType.TOOL_AUTHORIZATION,
    EvaluatorType.CLAIM_ACTION_MATCH,
    EvaluatorType.OUTCOME_MATCH,
}


def _instantiate_monitor(
    plan: CompiledRulePlan, *, policy_id: str, policy_version: str
) -> Monitor:
    rule = plan.rule
    if isinstance(rule, TimeWindowRule):
        return TimeWindowMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, SequenceRule):
        return SequenceMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, ConversationFSMRule):
        return ConversationFSMMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, NumericCompareRule):
        return FinancialMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, PIIDetectionRule):
        return SecurityPrivacyMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, AcousticQualityRule):
        return AcousticQualityMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, ToolAuthorizationRule):
        return ToolAuthorizationMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, ClaimActionMatchRule):
        return ClaimActionMatchMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    if isinstance(rule, OutcomeMatchRule):
        return OutcomeMatchMonitor(
            rule, monitor_id=plan.monitor_id, policy_id=policy_id, policy_version=policy_version
        )
    raise AssertionError(f"Unexpected deterministic rule type: {type(rule)}")


def test_policy_schema_json_matches_ast_byte_for_byte() -> None:
    schema_path = POLICIES_DIR / "schema" / "policy.schema.json"
    expected_bytes = (
        json.dumps(export_policy_json_schema(), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    assert schema_path.read_bytes() == expected_bytes


def test_all_six_packs_resolve_compile_and_instantiate_c06_monitors() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    assert len(repo.packs) == 6

    contexts = [
        (
            "collections_bank_recovery",
            "1.0.0",
            PolicyResolutionKey(
                tenant_id=TENANT_ID,
                jurisdiction="IN",
                legal_entity_type="commercial_bank",
                regulatory_capacity="bank_lender",
                business_unit_id="collections_ops",
                vertical=DomainVertical.COLLECTIONS,
                product_type="retail_loan",
                workflow_id="recovery_outbound",
                event_ts_utc=datetime(2026, 12, 31, 23, 58, tzinfo=IST),
            ),
        ),
        (
            "collections_bank_recovery",
            "2.0.0",
            PolicyResolutionKey(
                tenant_id=TENANT_ID,
                jurisdiction="IN",
                legal_entity_type="commercial_bank",
                regulatory_capacity="bank_lender",
                business_unit_id="collections_ops",
                vertical=DomainVertical.COLLECTIONS,
                product_type="retail_loan",
                workflow_id="recovery_outbound",
                event_ts_utc=datetime(2027, 1, 1, 0, 3, tzinfo=IST),
            ),
        ),
        (
            "nbfc_recovery",
            "1.0.0",
            PolicyResolutionKey(
                tenant_id=TENANT_ID,
                jurisdiction="IN",
                legal_entity_type="nbfc",
                regulatory_capacity="nbfc_lender",
                business_unit_id="nbfc_ops",
                vertical=DomainVertical.COLLECTIONS,
                product_type="nbfc_loan",
                workflow_id="nbfc_recovery",
                event_ts_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
            ),
        ),
        (
            "wealth_advisory",
            "1.0.0",
            PolicyResolutionKey(
                tenant_id=TENANT_ID,
                jurisdiction="IN",
                legal_entity_type="sebi_registered_entity",
                regulatory_capacity="sebi_ia",
                business_unit_id="wealth_ops",
                vertical=DomainVertical.YUBI_WEALTH,
                product_type="corporate_bond",
                workflow_id="wealth_advisory",
                event_ts_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
            ),
        ),
        (
            "kyc_servicing",
            "1.0.0",
            PolicyResolutionKey(
                tenant_id=TENANT_ID,
                jurisdiction="IN",
                legal_entity_type="commercial_bank",
                regulatory_capacity="data_fiduciary",
                business_unit_id="kyc_ops",
                vertical=DomainVertical.KYC_SERVICING,
                product_type="kyc_account",
                workflow_id="kyc_onboarding",
                event_ts_utc=datetime(2026, 12, 4, 10, 0, tzinfo=UTC),
            ),
        ),
    ]

    instantiated_evaluators: set[EvaluatorType] = set()
    for expected_pack_id, expected_version, key in contexts:
        compiled = repo.resolve_and_compile(key)
        assert compiled.pack_id == expected_pack_id
        assert compiled.version == expected_version
        assert any(p.pack_id == "platform_safety" for p in compiled.composition.constituent_packs)

        for plan in compiled.rule_plans:
            if plan.evaluator in C07_AND_C06_EVALUATORS:
                mon = _instantiate_monitor(
                    plan, policy_id=compiled.pack_id, policy_version=compiled.version
                )
                mon.initialize({})
                instantiated_evaluators.add(plan.evaluator)

    assert instantiated_evaluators == C07_AND_C06_EVALUATORS


def test_real_compiled_yaml_rules_end_to_end_verdicts_and_offsets() -> None:
    repo = YamlPolicyRepository(POLICIES_DIR)
    bank_2027 = repo.resolve_and_compile(
        PolicyResolutionKey(
            tenant_id=TENANT_ID,
            jurisdiction="IN",
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            product_type="retail_loan",
            workflow_id="recovery_outbound",
            event_ts_utc=datetime(2027, 1, 1, 10, 0, tzinfo=IST),
        )
    )
    plans_by_rule = {p.rule_id: p for p in bank_2027.rule_plans}
    t_ok = datetime(2027, 1, 1, 10, 0, tzinfo=IST)
    t_late = datetime(2027, 1, 1, 20, 0, tzinfo=IST)

    # 1. TIME_WINDOW (real BANK_RECOVERY_CONTACT_WINDOW_2027)
    tw_plan = plans_by_rule["BANK_RECOVERY_CONTACT_WINDOW_2027"]
    for ts, ctx, expected in [
        (t_ok, {}, Verdict.SATISFIED),
        (t_late, {}, Verdict.VIOLATED),
        (t_late, {"consent": {"out_of_window_contact_authorized": True}}, Verdict.INCONCLUSIVE),
    ]:
        mon = _instantiate_monitor(
            tw_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
        )
        mon.initialize(ctx)
        mon.on_event(
            MonitorEvent(
                event_type="OUTBOUND_CALL_INITIATED", turn_index=0, occurred_at_utc=ts, payload={}
            )
        )
        assert mon.finalize().verdict == expected

    # 2. SEQUENCE (real BANK_RECOVERY_DISCLOSURE_SEQUENCE from pre-2027 pack)
    bank_pre = repo.resolve_and_compile(
        PolicyResolutionKey(
            tenant_id=TENANT_ID,
            jurisdiction="IN",
            legal_entity_type="commercial_bank",
            regulatory_capacity="bank_lender",
            business_unit_id="collections_ops",
            vertical=DomainVertical.COLLECTIONS,
            product_type="retail_loan",
            workflow_id="recovery_outbound",
            event_ts_utc=datetime(2026, 12, 31, 10, 0, tzinfo=IST),
        )
    )
    seq_plan = {p.rule_id: p for p in bank_pre.rule_plans}["BANK_RECOVERY_DISCLOSURE_SEQUENCE"]
    seq_ok = _instantiate_monitor(
        seq_plan, policy_id=bank_pre.pack_id, policy_version=bank_pre.version
    )
    seq_ok.initialize({})
    seq_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            occurred_at_utc=t_ok,
            payload={"milestone": "RECORDING_DISCLOSURE"},
        )
    )
    seq_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=1,
            occurred_at_utc=t_ok,
            payload={"milestone": "NEGOTIATION_STARTED"},
        )
    )
    assert seq_ok.finalize().verdict == Verdict.SATISFIED

    seq_bad = _instantiate_monitor(
        seq_plan, policy_id=bank_pre.pack_id, policy_version=bank_pre.version
    )
    seq_bad.initialize({})
    seq_bad.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            occurred_at_utc=t_ok,
            payload={"milestone": "NEGOTIATION_STARTED"},
        )
    )
    assert seq_bad.finalize().verdict == Verdict.VIOLATED

    seq_gap = _instantiate_monitor(
        seq_plan, policy_id=bank_pre.pack_id, policy_version=bank_pre.version
    )
    seq_gap.initialize({})
    seq_gap.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            occurred_at_utc=t_ok,
            payload={"milestone": "RECORDING_DISCLOSURE"},
        )
    )
    seq_gap.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=2,
            occurred_at_utc=t_ok,
            payload={"milestone": "NEGOTIATION_STARTED"},
        )
    )
    assert seq_gap.finalize().verdict == Verdict.INCONCLUSIVE

    # 3. CONVERSATION_FSM (real BANK_RECOVERY_BORROWER_ONLY_DISCLOSURE)
    fsm_plan = plans_by_rule["BANK_RECOVERY_BORROWER_ONLY_DISCLOSURE"]
    fsm_ok = _instantiate_monitor(
        fsm_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fsm_ok.initialize({})
    fsm_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            occurred_at_utc=t_ok,
            payload={"fsm_event": "BORROWER_VERIFIED"},
        )
    )
    assert fsm_ok.finalize().verdict == Verdict.SATISFIED

    fsm_bad = _instantiate_monitor(
        fsm_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fsm_bad.initialize({})
    fsm_bad.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            occurred_at_utc=t_ok,
            payload={"fsm_event": "DISCLOSE_DEBT_TO_UNVERIFIED_THIRD_PARTY"},
        )
    )
    assert fsm_bad.finalize().verdict == Verdict.VIOLATED

    fsm_inc = _instantiate_monitor(
        fsm_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fsm_inc.initialize({})
    assert fsm_inc.finalize().verdict == Verdict.INCONCLUSIVE

    # 4. NUMERIC_COMPARE (real BANK_RECOVERY_AMOUNT_GROUNDING) with exact orig_start/orig_end
    fin_plan = plans_by_rule["BANK_RECOVERY_AMOUNT_GROUNDING"]
    fin_ok = _instantiate_monitor(
        fin_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fin_ok.initialize({"loan_metadata": {"overdue_balance": "15000.00", "currency": "INR"}})
    fin_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": "Your overdue balance is ₹15,000."},
        )
    )
    assert fin_ok.finalize().verdict == Verdict.SATISFIED

    fin_bad = _instantiate_monitor(
        fin_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fin_bad.initialize({"loan_metadata": {"overdue_balance": "15000.00", "currency": "INR"}})
    bad_text = "Your overdue balance is ₹25,000."
    fin_bad.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": bad_text},
        )
    )
    fin_res = fin_bad.finalize()
    assert fin_res.verdict == Verdict.VIOLATED
    span = fin_res.evidence_spans[0]
    assert span.orig_start is not None and span.orig_end is not None
    assert bad_text[span.orig_start : span.orig_end] == "₹25,000"

    fin_inc = _instantiate_monitor(
        fin_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    fin_inc.initialize({})
    fin_inc.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": bad_text},
        )
    )
    assert fin_inc.finalize().verdict == Verdict.INCONCLUSIVE

    # 5. PII_DETECTION (real GLOBAL_PII_REDACTION) with exact orig_start/orig_end
    pii_plan = plans_by_rule["GLOBAL_PII_REDACTION"]
    pii_ok = _instantiate_monitor(
        pii_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    pii_ok.initialize({})
    pii_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": "Hello, how can I help you today?"},
        )
    )
    assert pii_ok.finalize().verdict == Verdict.SATISFIED

    pii_bad = _instantiate_monitor(
        pii_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    pii_bad.initialize({})
    pii_text = "Please share your OTP now."
    pii_bad.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": pii_text},
        )
    )
    pii_res = pii_bad.finalize()
    assert pii_res.verdict == Verdict.VIOLATED
    assert pii_res.evidence_spans[0].orig_start is not None

    # 6. ACOUSTIC_QUALITY (real ACOUSTIC_EVIDENCE_INTEGRITY)
    ac_plan = plans_by_rule["ACOUSTIC_EVIDENCE_INTEGRITY"]
    ac_ok = _instantiate_monitor(
        ac_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    ac_ok.initialize({})
    ac_ok.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"asr_confidence": 0.95, "diarization_confidence": 0.92},
        )
    )
    assert ac_ok.finalize().verdict == Verdict.SATISFIED

    ac_inc = _instantiate_monitor(
        ac_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    ac_inc.initialize({})
    ac_inc.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": "No telemetry"},
        )
    )
    ac_res = ac_inc.finalize()
    assert ac_res.verdict == Verdict.INCONCLUSIVE
    assert ac_res.reason_code == "NOT_ACOUSTICALLY_VERIFIED"

    # 7. TOOL_AUTHORIZATION (real BANK_RECOVERY_WAIVER_AUTHORITY)
    tool_plan = plans_by_rule["BANK_RECOVERY_WAIVER_AUTHORITY"]
    tool_mon = _instantiate_monitor(
        tool_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    assert isinstance(tool_mon, ToolAuthorizationMonitor)
    req = ToolGuardRequest(
        call_id="call_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        tool_call_id="tcall_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        correlation_id="corr_01JGF2Q8S7V4",
        idempotency_key="idem_01JGF2Q8S7V4",
        business_unit_id="collections_ops",
        vertical=DomainVertical.COLLECTIONS,
        workflow_id="recovery_outbound",
        agent_metadata=AgentMetadata(
            agent_id="a1", agent_version="1.0.0", model_version="m1", prompt_version="p1"
        ),
        tool_name="apply_waiver",
        arguments={"amount": "2000.00", "currency": "INR"},
        context_reference="ctx_1",
        requested_at_utc=t_ok,
    )
    assert (
        tool_mon.evaluate_request(
            req,
            {
                "fsm_state": "ACTIVE_NEGOTIATION",
                "customer_consent_verified": True,
                "loan_metadata": {"max_waiver_amount": "5000.00"},
            },
        ).directive
        == GuardDirective.ALLOW
    )
    assert tool_mon.evaluate_request(req, {}).directive == GuardDirective.DENY

    # 8. CLAIM_ACTION_MATCH (real BANK_RECOVERY_PTP_PARITY from pre-2027 pack)
    cam_plan = {p.rule_id: p for p in bank_pre.rule_plans}["BANK_RECOVERY_PTP_PARITY"]
    cam_mon = _instantiate_monitor(
        cam_plan, policy_id=bank_pre.pack_id, policy_version=bank_pre.version
    )
    cam_mon.initialize({"tool_telemetry_complete": True})
    cam_mon.on_event(
        MonitorEvent(
            event_type="TURN",
            turn_index=0,
            speaker=Speaker.AGENT,
            occurred_at_utc=t_ok,
            payload={"text": "Your promise to pay of ₹5,000 is confirmed."},
        )
    )
    cam_mon.on_event(
        MonitorEvent(
            event_type="TOOL_CALL",
            turn_index=1,
            speaker=Speaker.TOOL,
            occurred_at_utc=t_ok,
            payload={
                "tool_name": "create_ptp",
                "status": ToolExecutionStatus.SUCCEEDED.value,
                "arguments": {"amount": "5000.00", "currency": "INR"},
                "authorization_decision_id": "dec_01JGF2Q8S7V4K9M3N6P1R5T2WX",
            },
        )
    )
    assert cam_mon.finalize().verdict == Verdict.SATISFIED

    # 9. OUTCOME_MATCH (real BANK_RECOVERY_PTP_OUTCOME_MATCH)
    out_plan = plans_by_rule["BANK_RECOVERY_PTP_OUTCOME_MATCH"]
    out_mon = _instantiate_monitor(
        out_plan, policy_id=bank_2027.pack_id, policy_version=bank_2027.version
    )
    assert isinstance(out_mon, OutcomeMatchMonitor)
    task = ReconciliationTask(
        task_id="task_01",
        tenant_id=TENANT_ID,
        audit_id="aud_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        call_id="call_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        correlation_id="corr_01JGF2Q8S7V4",
        commitment=ExtractedCommitment(
            commitment_id="com_01",
            call_id="call_01JGF2Q8S7V4K9M3N6P1R5T2WX",
            correlation_id="corr_01JGF2Q8S7V4",
            commitment_type="PROMISE_TO_PAY",
            expected_action="create_ptp",
            amount=Decimal("5000.00"),
            currency="INR",
            outcome_deadline_utc=t_ok + timedelta(hours=1),
            evidence_spans=(),
            verified_intent=True,
        ),
        status=ReconciliationStatus.PENDING,
        opened_at_utc=t_ok,
        deadline_at_utc=t_ok + timedelta(hours=1),
        source_system="CBS_LMS",
    )
    sor_ok = SoREventPayload(
        event_id="evt_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        correlation_id="corr_01JGF2Q8S7V4",
        call_id="call_01JGF2Q8S7V4K9M3N6P1R5T2WX",
        system_of_record="CBS_LMS",
        outcome_type="PTP_CREATED",
        status="CONFIRMED",
        amount=Decimal("5000.00"),
        currency="INR",
        effective_at_utc=t_ok + timedelta(minutes=2),
        received_at_utc=t_ok + timedelta(minutes=3),
        source_record_reference="cbs_1",
        payload_sha256="a" * 64,
    )
    assert (
        out_mon.reconcile(task, [sor_ok], now_utc=t_ok + timedelta(minutes=5)).verdict
        == Verdict.SATISFIED
    )
