"""Module 21: Cold Path System-of-Record (SoR) reconciliation service."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from src.application.policy_service import make_ulid
from src.domain.entities import (
    EvidenceAccessDeniedError,
    ReconciliationAlert,
    ReconciliationTask,
    SoREventPayload,
    TelemetryRecord,
    TenantContext,
)
from src.domain.enums import SeverityLevel, Verdict
from src.domain.ports import LedgerStore, SoRConnector, TelemetrySink
from src.monitors.reconciliation import OutcomeMatchMonitor, OutcomeReconciliationResult
from src.policy.ast import (
    EvaluatorType,
    ExecutionPath,
    LegalConfirmationStatus,
    OutcomeMatchParameters,
    OutcomeMatchRule,
)


def _default_outcome_rule(task: ReconciliationTask) -> OutcomeMatchRule:
    return OutcomeMatchRule(
        rule_id=f"OUTCOME_MATCH_{task.source_system}",
        enabled=True,
        mandatory_regulatory=True,
        execution_path=ExecutionPath.COLD,
        severity=SeverityLevel.HIGH,
        guard_directive_on_violation=None,
        requires_evidence_types=("sor_event",),
        exceptions=(),
        legal_confirmation_status=LegalConfirmationStatus.VERIFY_WITH_LEGAL,
        evaluator=EvaluatorType.OUTCOME_MATCH,
        parameters=OutcomeMatchParameters(
            expected_sor_system=task.source_system,
            expected_status="CONFIRMED",
            material_fields=("status", "amount"),
            sla_window_seconds=86400,
            compare_decimal_fields=("amount",),
            require_source_completeness=True,
        ),
    )


class ReconciliationService:
    """Correlates promised call actions against CBS_LMS, OMS_RTA, and CRM_CKYC SoR events."""

    def __init__(
        self,
        *,
        ledger: LedgerStore,
        sor_connector: SoRConnector,
        telemetry: TelemetrySink,
    ) -> None:
        self._ledger = ledger
        self._sor = sor_connector
        self._telemetry = telemetry

    async def create_task(
        self,
        task: ReconciliationTask,
        *,
        tenant: TenantContext,
    ) -> ReconciliationTask:
        """Persist a new ReconciliationTask inside a ledger transaction."""
        if task.tenant_id != tenant.tenant_id:
            raise EvidenceAccessDeniedError("Cross-tenant reconciliation task creation denied.")
        async with self._ledger.transaction() as tx:
            await self._ledger.append_reconciliation_task(tx, task)
        return task

    async def reconcile_task(
        self,
        task: ReconciliationTask,
        *,
        tenant: TenantContext,
        rule: OutcomeMatchRule | None = None,
        sor_events: Sequence[SoREventPayload] | None = None,
        now_utc: datetime | None = None,
        source_complete: bool = True,
        policy_id: str = "outcome_reconciliation",
        policy_version: str = "1.0.0",
    ) -> tuple[ReconciliationTask, OutcomeReconciliationResult, ReconciliationAlert | None]:
        """Reconcile a task against SoR events using exact Decimal comparisons."""
        if task.tenant_id != tenant.tenant_id:
            raise EvidenceAccessDeniedError("Cross-tenant reconciliation access denied.")

        ts = now_utc or datetime.now(UTC)
        if sor_events is None:
            events = await self._sor.get_outcome_by_correlation(
                tenant=tenant,
                correlation_id=task.correlation_id,
                system_of_record=task.source_system,
            )
        else:
            events = tuple(sor_events)

        ordered = tuple(
            sorted(events, key=lambda ev: (ev.effective_at_utc, ev.received_at_utc, ev.event_id))
        )
        effective_rule = rule or _default_outcome_rule(task)
        monitor = OutcomeMatchMonitor(
            effective_rule,
            monitor_id=f"mon_recon_{task.source_system.lower()}",
            policy_id=policy_id,
            policy_version=policy_version,
        )
        monitor.initialize({"reconciliation_task": task, "now_utc": ts})
        result = monitor.reconcile(
            task,
            ordered,
            now_utc=ts,
            source_complete=source_complete,
        )

        matched_event_id = None
        if ordered:
            matching = [
                ev
                for ev in ordered
                if ev.system_of_record == effective_rule.parameters.expected_sor_system
                and ev.correlation_id == task.correlation_id
                and ev.call_id == task.call_id
            ]
            if matching:
                matched_event_id = matching[-1].event_id

        updated_task = task.model_copy(
            update={
                "status": result.reconciliation_status,
                "last_checked_at_utc": ts,
                "matched_event_id": matched_event_id or task.matched_event_id,
            }
        )

        alert: ReconciliationAlert | None = None
        if result.verdict in (Verdict.VIOLATED, Verdict.INCONCLUSIVE):
            observed_ref = (
                result.evidence_spans[-1].source_reference if result.evidence_spans else None
            )
            alert = ReconciliationAlert(
                alert_id=make_ulid("alrt"),
                tenant_id=tenant.tenant_id,
                audit_id=task.audit_id,
                call_id=task.call_id,
                task_id=task.task_id,
                correlation_id=task.correlation_id,
                status=result.reconciliation_status,
                severity=effective_rule.severity,
                reason_code=result.reason_code,
                expected_reference=task.commitment.commitment_id,
                observed_reference=observed_ref,
                opened_at_utc=ts,
                sla_expired_at_utc=ts if ts >= task.deadline_at_utc else None,
            )

        async with self._ledger.transaction() as tx:
            await self._ledger.append_reconciliation_transition(tx, updated_task, alert)

        await self._telemetry.increment_counter(
            name="yvap.reconciliation.transitions_total",
            labels={
                "system": task.source_system,
                "status": updated_task.status.value,
                "verdict": result.verdict.value,
            },
        )
        await self._telemetry.emit_span(
            TelemetryRecord(
                event_name="reconciliation.task.evaluated",
                tenant_id=tenant.tenant_id,
                correlation_id=task.correlation_id,
                attributes={
                    "task_id": task.task_id,
                    "audit_id": task.audit_id,
                    "status": updated_task.status.value,
                    "verdict": result.verdict.value,
                    "reason_code": result.reason_code,
                },
                occurred_at_utc=ts,
            )
        )
        return updated_task, result, alert
