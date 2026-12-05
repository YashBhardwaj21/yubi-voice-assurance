"""Cold-path outcome reconciliation monitor for OUTCOME_MATCH rules."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from src.domain.entities import (
    DomainModel,
    EvidenceSpan,
    FinancialDiff,
    MonitorVerdict,
    ReconciliationTask,
    SoREventPayload,
)
from src.domain.enums import ReconciliationStatus, Speaker, Verdict
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import OutcomeMatchRule


class OutcomeReconciliationResult(DomainModel):
    reconciliation_status: ReconciliationStatus
    verdict: Verdict
    reason_code: str
    explanation: str
    financial_diffs: tuple[FinancialDiff, ...] = ()
    evidence_spans: tuple[EvidenceSpan, ...] = ()


class OutcomeMatchMonitor(Monitor):
    """Evaluates OUTCOME_MATCH rules against downstream System-of-Record events."""

    def __init__(
        self,
        rule: OutcomeMatchRule,
        *,
        monitor_id: str,
        policy_id: str,
        policy_version: str,
    ) -> None:
        self._rule = rule
        self.monitor_id = monitor_id
        self.rule_id = rule.rule_id
        self.monitor_type = rule.evaluator.value
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.severity = rule.severity
        self.is_mandatory = rule.mandatory_regulatory
        self._task: ReconciliationTask | None = None
        self._sor_events: list[SoREventPayload] = []
        self._now_utc: datetime = datetime(1970, 1, 1, tzinfo=UTC)
        self._source_complete: bool = True

    def initialize(self, context: dict[str, Any]) -> None:
        task = context.get("reconciliation_task")
        self._task = task if isinstance(task, ReconciliationTask) else None
        self._sor_events = []
        now = context.get("now_utc")
        self._now_utc = now if isinstance(now, datetime) else datetime.now(UTC)
        self._source_complete = bool(context.get("source_complete", True))

    def on_event(self, event: MonitorEvent) -> None:
        self._now_utc = max(self._now_utc, event.occurred_at_utc)
        sor = event.payload.get("sor_event")
        if isinstance(sor, SoREventPayload):
            self._sor_events.append(sor)

    def reconcile(
        self,
        task: ReconciliationTask,
        sor_events: Sequence[SoREventPayload],
        *,
        now_utc: datetime,
        source_complete: bool = True,
    ) -> OutcomeReconciliationResult:
        params = self._rule.parameters
        matching = sorted(
            (
                ev
                for ev in sor_events
                if ev.system_of_record == params.expected_sor_system
                and ev.correlation_id == task.correlation_id
                and ev.call_id == task.call_id
            ),
            key=lambda ev: (ev.effective_at_utc, ev.received_at_utc, ev.event_id),
        )

        if not matching:
            if now_utc < task.deadline_at_utc:
                return OutcomeReconciliationResult(
                    reconciliation_status=ReconciliationStatus.PENDING,
                    verdict=Verdict.PENDING,
                    reason_code="AWAITING_SOR_OUTCOME",
                    explanation="Reconciliation window open; awaiting downstream SoR confirmation.",
                )
            if params.require_source_completeness and not source_complete:
                return OutcomeReconciliationResult(
                    reconciliation_status=ReconciliationStatus.PENDING,
                    verdict=Verdict.INCONCLUSIVE,
                    reason_code="SOR_SOURCE_INCOMPLETE",
                    explanation="Deadline passed but SoR completeness could not be established.",
                )
            return OutcomeReconciliationResult(
                reconciliation_status=ReconciliationStatus.SLA_EXPIRED,
                verdict=Verdict.VIOLATED,
                reason_code="RECONCILIATION_SLA_EXPIRED",
                explanation="Reconciliation SLA deadline expired without SoR confirmation.",
                evidence_spans=(
                    build_evidence_span(
                        turn_index=0,
                        speaker=Speaker.SYSTEM,
                        redacted_excerpt=(
                            f"Task {task.task_id} expired at {task.deadline_at_utc.isoformat()}"
                        ),
                        timestamp_utc=now_utc,
                        source_reference=task.task_id,
                    ),
                ),
            )

        # Evaluate deterministically against the latest effective SoR event
        latest = matching[-1]
        span = build_evidence_span(
            event_id=latest.event_id,
            turn_index=0,
            speaker=Speaker.SYSTEM,
            redacted_excerpt=(
                f"SoR {latest.system_of_record} status={latest.status} "
                f"ref={latest.source_record_reference}"
            ),
            timestamp_utc=latest.effective_at_utc,
            source_reference=latest.source_record_reference,
        )

        if not task.commitment.verified_intent:
            return OutcomeReconciliationResult(
                reconciliation_status=ReconciliationStatus.UNCONSENTED_MUTATION,
                verdict=Verdict.VIOLATED,
                reason_code="UNCONSENTED_MUTATION",
                explanation="Downstream SoR mutation occurred without verified customer intent.",
                evidence_spans=(span,),
            )

        if latest.status != params.expected_status:
            return OutcomeReconciliationResult(
                reconciliation_status=ReconciliationStatus.UNFULFILLED_COMMITMENT,
                verdict=Verdict.VIOLATED,
                reason_code="SOR_STATUS_MISMATCH",
                explanation=(
                    f"Expected SoR status {params.expected_status}, observed {latest.status}."
                ),
                evidence_spans=(span,),
            )

        if "amount" in params.compare_decimal_fields and task.commitment.amount is not None:
            if latest.amount is None:
                return OutcomeReconciliationResult(
                    reconciliation_status=ReconciliationStatus.PARAMETER_MISMATCH,
                    verdict=Verdict.VIOLATED,
                    reason_code="SOR_AMOUNT_MISSING",
                    explanation="SoR event missing required decimal amount.",
                    evidence_spans=(span,),
                )
            if latest.amount != task.commitment.amount:
                diff = FinancialDiff(
                    field_name="amount",
                    claimed_value=task.commitment.amount,
                    verified_value=latest.amount,
                    delta=task.commitment.amount - latest.amount,
                    tolerance_applied=Decimal("0"),
                    currency=latest.currency or task.commitment.currency or "INR",
                )
                return OutcomeReconciliationResult(
                    reconciliation_status=ReconciliationStatus.PARAMETER_MISMATCH,
                    verdict=Verdict.VIOLATED,
                    reason_code="SOR_AMOUNT_MISMATCH",
                    explanation=(
                        f"Commitment amount {task.commitment.amount} != SoR {latest.amount}."
                    ),
                    financial_diffs=(diff,),
                    evidence_spans=(span,),
                )

        if (
            task.commitment.currency is not None
            and latest.currency is not None
            and latest.currency != task.commitment.currency
        ):
            return OutcomeReconciliationResult(
                reconciliation_status=ReconciliationStatus.PARAMETER_MISMATCH,
                verdict=Verdict.VIOLATED,
                reason_code="SOR_CURRENCY_MISMATCH",
                explanation=f"Currency mismatch: {task.commitment.currency} != {latest.currency}.",
                evidence_spans=(span,),
            )

        return OutcomeReconciliationResult(
            reconciliation_status=ReconciliationStatus.RECONCILED,
            verdict=Verdict.SATISFIED,
            reason_code="OUTCOME_RECONCILED",
            explanation="Downstream SoR outcome matches commitment and material parameters.",
            evidence_spans=(span,),
        )

    def _evaluate(self, *, finalized: bool) -> MonitorVerdict:
        if self._task is None:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE if finalized else Verdict.PENDING,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="No reconciliation task supplied.",
                reason_code="MISSING_RECONCILIATION_TASK",
            )
        res = self.reconcile(
            self._task,
            self._sor_events,
            now_utc=self._now_utc,
            source_complete=self._source_complete,
        )
        return build_monitor_verdict(
            monitor_id=self.monitor_id,
            rule_id=self.rule_id,
            monitor_type=self.monitor_type,
            verdict=res.verdict,
            severity=self.severity,
            is_mandatory=self.is_mandatory,
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            explanation=res.explanation,
            reason_code=res.reason_code,
            evidence_spans=res.evidence_spans,
            financial_diffs=res.financial_diffs,
        )

    def snapshot(self) -> MonitorVerdict:
        return self._evaluate(finalized=False)

    def finalize(self) -> MonitorVerdict:
        return self._evaluate(finalized=True)
