"""Module 20: Warm Path call audit orchestration service."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from src.application.policy_service import PolicyService, make_ulid
from src.decision.aggregator import AggregatedDecision, DecisionAggregator
from src.domain.entities import (
    AuditQuery,
    CallAuditRecord,
    CallSessionIngress,
    EvidenceSpan,
    MonitorVerdict,
    OutboxEvent,
    Probability,
    SemanticScoreRequest,
    SemanticScoreResult,
    SoREventPayload,
    TelemetryRecord,
    TenantContext,
    TurnEvent,
)
from src.domain.enums import OutboxStatus, ReconciliationStatus, Speaker, Verdict
from src.domain.pii import detect_pii_in_text, redact_text
from src.domain.ports import (
    EvidenceVault,
    LedgerStore,
    OutboxStore,
    SemanticScorer,
    TelemetrySink,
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
    NumericCompareRule,
    OutcomeMatchRule,
    PIIDetectionRule,
    SemanticModelRule,
    SequenceRule,
    TimeWindowRule,
    ToolAuthorizationRule,
)
from src.policy.compiler import CompiledPolicyBundle, CompiledRulePlan
from src.policy.resolver import PolicyResolutionKey

_MAX_LEDGER_RETRIES = 5
_MAX_SEMANTIC_CONTEXT_TURNS = 3


def _instantiate_monitor(
    plan: CompiledRulePlan, *, policy_id: str, policy_version: str
) -> Monitor | None:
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
    if isinstance(rule, SemanticModelRule):
        return None
    raise ValueError(f"Unsupported compiled rule type: {type(rule)!r}")


def instantiate_monitors(compiled: CompiledPolicyBundle) -> list[Monitor]:
    """Instantiate all deterministic monitors for a CompiledPolicyBundle."""
    monitors: list[Monitor] = []
    for plan in compiled.rule_plans:
        monitor = _instantiate_monitor(
            plan,
            policy_id=compiled.pack_id,
            policy_version=compiled.version,
        )
        if monitor is not None:
            monitors.append(monitor)
    return monitors


def _build_monitor_events(
    session: CallSessionIngress,
    source_events: Sequence[SoREventPayload],
) -> tuple[MonitorEvent, ...]:
    events: list[MonitorEvent] = []
    for turn in sorted(session.turns, key=lambda t: (t.occurred_at_utc, t.sequence_no)):
        audio_snr = turn.telephony.audio_snr_db if turn.telephony is not None else None
        events.append(
            MonitorEvent(
                event_id=turn.event_id,
                event_type="TURN",
                turn_index=turn.sequence_no,
                speaker=turn.speaker,
                occurred_at_utc=turn.occurred_at_utc,
                payload={
                    "text": turn.text or "",
                    "language": turn.language,
                    "asr_confidence": (
                        float(turn.asr_confidence) if turn.asr_confidence is not None else None
                    ),
                    "diarization_confidence": (
                        float(turn.diarization_confidence)
                        if turn.diarization_confidence is not None
                        else None
                    ),
                    "audio_snr_db": audio_snr,
                    "turn": turn.model_dump(mode="python"),
                },
            )
        )
    for tool in sorted(session.tool_calls, key=lambda tc: tc.requested_at_utc):
        events.append(
            MonitorEvent(
                event_id=tool.event_id,
                event_type="TOOL_CALL",
                turn_index=0,
                speaker=Speaker.AGENT,
                occurred_at_utc=tool.requested_at_utc,
                payload={
                    "tool_name": tool.tool_name,
                    "arguments": dict(tool.arguments or {}),
                    "status": tool.status.value,
                    "tool_call": tool.model_dump(mode="python"),
                },
            )
        )
    for sor in sorted(source_events, key=lambda s: s.effective_at_utc):
        events.append(
            MonitorEvent(
                event_id=sor.event_id,
                event_type="SOR_EVENT",
                turn_index=0,
                speaker=Speaker.SYSTEM,
                occurred_at_utc=sor.effective_at_utc,
                payload={
                    "sor_event": sor.model_dump(mode="python"),
                },
            )
        )
    events.sort(key=lambda e: (e.occurred_at_utc, e.turn_index))
    return tuple(events)


def _build_eval_context(session: CallSessionIngress) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "call_id": session.call_id,
        "vertical": session.vertical,
        "workflow_id": session.workflow_id,
        "agent_id": session.agent_metadata.agent_id,
        "financial_contexts": [fc.model_dump(mode="python") for fc in session.financial_contexts],
    }
    for fc in session.financial_contexts:
        for fact in fc.facts:
            val = (
                fact.monetary_value
                if fact.monetary_value is not None
                else fact.text_value
                if fact.text_value is not None
                else fact.date_value_utc
                if fact.date_value_utc is not None
                else fact.boolean_value
            )
            ctx.setdefault(fact.field_name, val)
    return ctx


def _scrub_text_pii(text: str) -> str:
    findings = detect_pii_in_text(text)
    if not findings:
        return text
    return redact_text(text, findings, lambda _cls, _val: "redacted")


def _scrub_verdict_pii(verdict: MonitorVerdict) -> MonitorVerdict:
    scrubbed_explanation = _scrub_text_pii(verdict.explanation)
    scrubbed_spans: list[EvidenceSpan] = []
    for span in verdict.evidence_spans:
        redacted_excerpt = _scrub_text_pii(span.redacted_excerpt)
        scrubbed_spans.append(span.model_copy(update={"redacted_excerpt": redacted_excerpt}))
    return verdict.model_copy(
        update={
            "explanation": scrubbed_explanation,
            "evidence_spans": scrubbed_spans,
        }
    )


def _compute_record_hash(record: CallAuditRecord) -> str:
    payload = record.model_dump(mode="json")
    payload.pop("record_hash", None)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    prefix = record.prev_hash or ("0" * 64)
    return hashlib.sha256(f"{prefix}|{canonical}".encode()).hexdigest()


def _turn_evidence_span(turn: TurnEvent) -> EvidenceSpan:
    text = turn.text or ""
    return EvidenceSpan(
        turn_index=turn.sequence_no,
        speaker=turn.speaker,
        redacted_excerpt=_scrub_text_pii(text),
        orig_start=0,
        orig_end=len(text),
        timestamp_utc=turn.occurred_at_utc,
        event_id=turn.event_id,
    )


class AuditService:
    """Warm Path call audit orchestration service."""

    def __init__(
        self,
        *,
        policy_service: PolicyService,
        ledger: LedgerStore,
        vault: EvidenceVault,
        telemetry: TelemetrySink,
        semantic_scorer: SemanticScorer | None = None,
        outbox: OutboxStore | None = None,
        aggregator: DecisionAggregator | None = None,
    ) -> None:
        self._policy_service = policy_service
        self._ledger = ledger
        self._vault = vault
        self._telemetry = telemetry
        self._semantic_scorer = semantic_scorer
        self._outbox = outbox
        self._aggregator = aggregator or DecisionAggregator()

    async def audit_call(
        self,
        session: CallSessionIngress,
        *,
        tenant: TenantContext,
        now_utc: datetime | None = None,
        semantic_timeout_ms: int = 250,
        allow_draft_for_local_eval: bool = False,
        legal_entity_type: str = "NBFC",
        regulatory_capacity: str = "LENDER",
        jurisdiction: str = "IN",
        product_type: str | None = None,
        source_events: Sequence[SoREventPayload] = (),
        reconciliation_status: ReconciliationStatus | None = None,
    ) -> CallAuditRecord:
        """Execute full Warm Path audit pipeline and persist hash-chained CallAuditRecord."""
        started = time.perf_counter()
        ts = now_utc or datetime.now(UTC)

        key = PolicyResolutionKey(
            tenant_id=tenant.tenant_id,
            jurisdiction=jurisdiction,
            legal_entity_type=legal_entity_type,
            regulatory_capacity=regulatory_capacity,
            business_unit_id=session.business_unit_id,
            vertical=session.vertical,
            product_type=product_type,
            workflow_id=session.workflow_id,
            event_ts_utc=session.started_at_utc,
        )
        compiled = await self._policy_service.resolve_for_call(
            tenant=tenant,
            key=key,
            call_ended_at_utc=session.ended_at_utc,
            allow_draft_for_local_eval=allow_draft_for_local_eval,
        )

        monitors = instantiate_monitors(compiled)
        eval_ctx = _build_eval_context(session)
        events = _build_monitor_events(session, source_events)

        for monitor in monitors:
            monitor.initialize(eval_ctx)
        for event in events:
            for monitor in monitors:
                monitor.on_event(event)
        raw_verdicts = [monitor.finalize() for monitor in monitors]

        semantic_verdicts, semantic_version = await self._evaluate_semantic_rules(
            compiled=compiled,
            session=session,
            tenant=tenant,
            timeout_ms=semantic_timeout_ms,
        )

        decision: AggregatedDecision = self._aggregator.aggregate(
            [*raw_verdicts, *semantic_verdicts],
            semantic_result=None,
            reconciliation_status=reconciliation_status,
            stream_complete=(session.ended_at_utc is not None),
        )
        scrubbed_verdicts = [_scrub_verdict_pii(v) for v in decision.verdicts]

        input_bytes = session.model_dump_json().encode("utf-8")
        input_sha = hashlib.sha256(input_bytes).hexdigest()
        evidence = await self._vault.store(
            tenant=tenant,
            payload=input_bytes,
            media_type="application/json",
            retention_class="audit_evidence",
            purpose="call_audit_execution",
        )

        partition_key = f"{tenant.tenant_id}:{session.vertical.value}"
        audit_id = make_ulid("aud")
        policy_ids = tuple(p.pack_id for p in compiled.composition.constituent_packs)
        record = await self._persist_audit_atomic(
            audit_id=audit_id,
            session=session,
            tenant=tenant,
            compiled=compiled,
            policy_ids=policy_ids,
            semantic_version=semantic_version,
            decision=decision,
            scrubbed_verdicts=scrubbed_verdicts,
            input_sha=input_sha,
            partition_key=partition_key,
            evidence_ref=evidence.evidence_reference,
            ts=ts,
            reconciliation_status=reconciliation_status,
        )

        latency_ms = max(0, int((time.perf_counter() - started) * 1000.0))
        await self._telemetry.observe_histogram(
            name="yvap.audit.latency_ms",
            value=float(latency_ms),
            labels={"vertical": session.vertical.value, "outcome": record.aggregate_outcome.value},
        )
        await self._telemetry.increment_counter(
            name="yvap.audit.completed_total",
            labels={"vertical": session.vertical.value, "outcome": record.aggregate_outcome.value},
        )
        await self._telemetry.emit_span(
            TelemetryRecord(
                event_name="audit.call.completed",
                tenant_id=tenant.tenant_id,
                correlation_id=session.call_id,
                attributes={
                    "audit_id": audit_id,
                    "call_id": session.call_id,
                    "outcome": record.aggregate_outcome.value,
                    "lifecycle_status": record.lifecycle_status.value,
                    "latency_ms": latency_ms,
                },
                occurred_at_utc=ts,
            )
        )
        return record

    async def _persist_audit_atomic(
        self,
        *,
        audit_id: str,
        session: CallSessionIngress,
        tenant: TenantContext,
        compiled: CompiledPolicyBundle,
        policy_ids: tuple[str, ...],
        semantic_version: str | None,
        decision: AggregatedDecision,
        scrubbed_verdicts: list[MonitorVerdict],
        input_sha: str,
        partition_key: str,
        evidence_ref: str,
        ts: datetime,
        reconciliation_status: ReconciliationStatus | None,
    ) -> CallAuditRecord:
        last_exc: Exception | None = None
        for _ in range(_MAX_LEDGER_RETRIES):
            try:
                async with self._ledger.transaction() as tx:
                    prev_hash = await self._ledger.get_partition_head(
                        tenant_id=tenant.tenant_id,
                        partition_key=partition_key,
                    )
                    _, existing_count = await self._ledger.query_audits(
                        tenant=tenant,
                        query=AuditQuery(vertical=session.vertical, limit=1, offset=0),
                    )
                    draft_record = CallAuditRecord(
                        audit_id=audit_id,
                        call_id=session.call_id,
                        tenant_id=tenant.tenant_id,
                        vertical=session.vertical,
                        workflow_id=session.workflow_id,
                        business_unit_id=session.business_unit_id,
                        agent_metadata=session.agent_metadata,
                        policy_bundle_sha256=compiled.canonical_sha256,
                        policy_ids=policy_ids,
                        rules_engine_version=compiled.rules_engine_version,
                        semantic_model_version=semantic_version,
                        lifecycle_status=decision.lifecycle_status,
                        aggregate_outcome=decision.aggregate_outcome,
                        verdicts=scrubbed_verdicts,
                        input_sha256=input_sha,
                        partition_key=partition_key,
                        sequence_in_partition=existing_count + 1,
                        prev_hash=prev_hash,
                        record_version=1,
                        previous_version_record_hash=None,
                        record_hash="0" * 64,
                        created_at_utc=ts,
                        updated_at_utc=ts,
                        finalized_at_utc=(
                            ts if decision.lifecycle_status.value == "FINALIZED" else None
                        ),
                        reconciliation_status=reconciliation_status,
                    )
                    record_hash = _compute_record_hash(draft_record)
                    record = draft_record.model_copy(update={"record_hash": record_hash})
                    await self._ledger.append_audit(tx, record)
                    if self._outbox is not None:
                        outbox_payload = json.dumps(
                            {
                                "audit_id": audit_id,
                                "call_id": session.call_id,
                                "aggregate_outcome": record.aggregate_outcome.value,
                                "evidence_reference": evidence_ref,
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        outbox_event = OutboxEvent(
                            event_id=make_ulid("evt"),
                            tenant_id=tenant.tenant_id,
                            aggregate_id=audit_id,
                            event_type="CALL_AUDIT_RECORDED",
                            payload_reference=evidence_ref,
                            payload_sha256=hashlib.sha256(outbox_payload).hexdigest(),
                            status=OutboxStatus.PENDING,
                            created_at_utc=ts,
                        )
                        await self._outbox.enqueue(tx, outbox_event)
                    return record
            except Exception as exc:
                msg = str(exc).lower()
                if "unique" in msg or "constraint" in msg or "sequence_in_partition" in msg:
                    last_exc = exc
                    continue
                raise
        raise RuntimeError(f"Failed atomic audit persistence after retries: {last_exc}")

    async def _evaluate_semantic_rules(
        self,
        *,
        compiled: CompiledPolicyBundle,
        session: CallSessionIngress,
        tenant: TenantContext,
        timeout_ms: int,
    ) -> tuple[list[MonitorVerdict], str | None]:
        semantic_pairs = [
            (plan, plan.rule)
            for plan in compiled.rule_plans
            if isinstance(plan.rule, SemanticModelRule)
        ]
        if not semantic_pairs or self._semantic_scorer is None:
            return [], None

        ordered_turns = sorted(session.turns, key=lambda t: (t.occurred_at_utc, t.sequence_no))
        model_version, model_sha = await self._semantic_scorer.get_model_version()
        score_cache: dict[str, SemanticScoreResult] = {}
        verdicts: list[MonitorVerdict] = []

        for plan, rule in semantic_pairs:
            target_speaker = Speaker(str(rule.parameters.speaker_scope).lower())
            matching = [
                (idx, t)
                for idx, t in enumerate(ordered_turns)
                if t.speaker == target_speaker and t.text
            ]
            if not matching:
                verdicts.append(
                    MonitorVerdict(
                        monitor_id=plan.monitor_id,
                        rule_id=rule.rule_id,
                        monitor_type="SEMANTIC_MODEL",
                        verdict=Verdict.SATISFIED,
                        severity=rule.severity,
                        is_mandatory=rule.mandatory_regulatory,
                        policy_id=compiled.pack_id,
                        policy_version=compiled.version,
                        explanation=f"No turns matching speaker_scope={target_speaker.value}.",
                        reason_code="SEMANTIC_NO_MATCHING_TURNS",
                    )
                )
                continue

            violated_spans: list[EvidenceSpan] = []
            violated_details: list[tuple[str, float]] = []
            inconclusive_spans: list[EvidenceSpan] = []
            inconclusive_reasons: list[str] = []

            for idx, turn in matching:
                if turn.diarization_confidence is not None and Decimal(
                    str(turn.diarization_confidence)
                ) < Decimal(str(rule.parameters.min_diarization_confidence)):
                    inconclusive_spans.append(_turn_evidence_span(turn))
                    inconclusive_reasons.append("LOW_DIARIZATION_CONFIDENCE")
                    continue

                if turn.event_id not in score_cache:
                    ctx_turns = tuple(
                        t.text or ""
                        for t in ordered_turns[max(0, idx - _MAX_SEMANTIC_CONTEXT_TURNS) : idx]
                        if t.text
                    )
                    req = SemanticScoreRequest(
                        tenant_id=tenant.tenant_id,
                        call_id=session.call_id,
                        workflow_id=session.workflow_id,
                        vertical=session.vertical,
                        text=turn.text or "",
                        speaker=turn.speaker,
                        language=turn.language,
                        context_text=ctx_turns,
                        asr_confidence=turn.asr_confidence,
                        diarization_confidence=turn.diarization_confidence,
                    )
                    try:
                        score_cache[turn.event_id] = await self._semantic_scorer.score(
                            req, timeout_ms=timeout_ms
                        )
                    except Exception:
                        score_cache[turn.event_id] = SemanticScoreResult(
                            model_version=model_version,
                            model_artifact_sha256=model_sha,
                            label_probabilities={},
                            conformal_set=(),
                            abstained=True,
                            attributions=({"reason": "semantic_scorer_error_fail_closed"},),
                            out_of_distribution=False,
                        )

                res = score_cache[turn.event_id]
                if (
                    res.abstained
                    or (rule.parameters.abstain_on_ood and res.out_of_distribution)
                    or len(res.conformal_set) != 1
                    or not res.label_probabilities
                ):
                    inconclusive_spans.append(_turn_evidence_span(turn))
                    inconclusive_reasons.append("SEMANTIC_ABSTAINED_OR_OOD")
                    continue

                predicted_label = max(
                    res.label_probabilities,
                    key=lambda k: float(res.label_probabilities[k]),
                )
                pred_prob = float(res.label_probabilities[predicted_label])
                if predicted_label in rule.parameters.target_labels:
                    violated_spans.append(_turn_evidence_span(turn))
                    violated_details.append((predicted_label, pred_prob))

            if violated_spans:
                top_label, top_prob = max(violated_details, key=lambda item: item[1])
                verdicts.append(
                    MonitorVerdict(
                        monitor_id=plan.monitor_id,
                        rule_id=rule.rule_id,
                        monitor_type="SEMANTIC_MODEL",
                        verdict=Verdict.VIOLATED,
                        severity=rule.severity,
                        is_mandatory=rule.mandatory_regulatory,
                        policy_id=compiled.pack_id,
                        policy_version=compiled.version,
                        evidence_spans=violated_spans,
                        confidence=Probability(top_prob),
                        explanation=(
                            f"Semantic rule {rule.rule_id} violated by predicted_label="
                            f"{top_label} (prob={top_prob:.4f})."
                        ),
                        reason_code=f"SEMANTIC_{top_label.upper()}",
                    )
                )
            elif inconclusive_spans:
                reason = (
                    "LOW_DIARIZATION_CONFIDENCE"
                    if "LOW_DIARIZATION_CONFIDENCE" in inconclusive_reasons
                    else "SEMANTIC_ABSTAINED_OR_OOD"
                )
                verdicts.append(
                    MonitorVerdict(
                        monitor_id=plan.monitor_id,
                        rule_id=rule.rule_id,
                        monitor_type="SEMANTIC_MODEL",
                        verdict=Verdict.INCONCLUSIVE,
                        severity=rule.severity,
                        is_mandatory=rule.mandatory_regulatory,
                        policy_id=compiled.pack_id,
                        policy_version=compiled.version,
                        evidence_spans=inconclusive_spans,
                        abstained=True,
                        explanation=f"Semantic rule {rule.rule_id} abstained ({reason}).",
                        reason_code=reason,
                    )
                )
            else:
                verdicts.append(
                    MonitorVerdict(
                        monitor_id=plan.monitor_id,
                        rule_id=rule.rule_id,
                        monitor_type="SEMANTIC_MODEL",
                        verdict=Verdict.SATISFIED,
                        severity=rule.severity,
                        is_mandatory=rule.mandatory_regulatory,
                        policy_id=compiled.pack_id,
                        policy_version=compiled.version,
                        explanation=(
                            f"Semantic rule {rule.rule_id} satisfied across matching turns."
                        ),
                        reason_code="SEMANTIC_SATISFIED",
                    )
                )

        return verdicts, model_version
