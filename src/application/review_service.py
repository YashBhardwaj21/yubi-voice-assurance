"""Module 22: Human review queue & append-only review decision service."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from src.application.policy_service import make_ulid
from src.domain.entities import (
    AuditID,
    AuditQuery,
    CallAuditRecord,
    EvidenceNotFoundError,
    ReviewDecision,
    ReviewSubmissionRequest,
    TelemetryRecord,
    TenantContext,
)
from src.domain.enums import AuditOutcome, UserRole
from src.domain.pii import detect_pii_in_text, redact_text
from src.domain.ports import LedgerStore, TelemetrySink


def _scrub_reason(reason: str) -> str:
    findings = detect_pii_in_text(reason)
    if not findings:
        return reason
    return redact_text(reason, findings, lambda _cls, _val: "redacted")


class ReviewService:
    """Manages tenant-scoped review queues and immutable append-only ReviewDecisions."""

    def __init__(
        self,
        *,
        ledger: LedgerStore,
        telemetry: TelemetrySink,
    ) -> None:
        self._ledger = ledger
        self._telemetry = telemetry

    async def list_review_queue(
        self,
        *,
        tenant: TenantContext,
        query: AuditQuery | None = None,
    ) -> tuple[Sequence[CallAuditRecord], int]:
        """List tenant-scoped audit records requiring human review or alert triage."""
        effective_query = query or AuditQuery(limit=50, offset=0)
        records, _ = await self._ledger.query_audits(tenant=tenant, query=effective_query)
        if effective_query.outcome is not None:
            return records, len(records)
        filtered = tuple(
            r
            for r in records
            if r.aggregate_outcome in (AuditOutcome.REVIEW_REQUIRED, AuditOutcome.ALERT)
        )
        return filtered, len(filtered)

    async def submit_review(
        self,
        *,
        tenant: TenantContext,
        audit_id: AuditID,
        request: ReviewSubmissionRequest,
        export_to_golden: bool = False,
        now_utc: datetime | None = None,
    ) -> ReviewDecision:
        """Append an immutable ReviewDecision after verifying tenant ownership of audit_id."""
        audit = await self._ledger.get_audit(tenant=tenant, audit_id=audit_id)
        if audit is None:
            raise EvidenceNotFoundError(
                f"Audit record {audit_id} not found for tenant {tenant.tenant_id}."
            )

        ts = now_utc or datetime.now(UTC)
        reviewer_role = (
            next(iter(sorted(tenant.roles, key=lambda r: r.value)))
            if tenant.roles
            else UserRole.COMPLIANCE_OFFICER
        )
        scrubbed_reason = _scrub_reason(request.reason)
        decision = ReviewDecision(
            review_id=make_ulid("rev"),
            audit_id=audit_id,
            tenant_id=tenant.tenant_id,
            reviewer_id=tenant.principal_id,
            reviewer_role=reviewer_role,
            disposition=request.disposition,
            reason=scrubbed_reason,
            export_to_golden=export_to_golden,
            created_at_utc=ts,
        )
        await self._ledger.append_review_decision(decision)

        await self._telemetry.increment_counter(
            name="yvap.review.decisions_total",
            labels={"disposition": decision.disposition.value},
        )
        await self._telemetry.emit_span(
            TelemetryRecord(
                event_name="review.decision.appended",
                tenant_id=tenant.tenant_id,
                correlation_id=audit.call_id,
                attributes={
                    "review_id": decision.review_id,
                    "audit_id": audit_id,
                    "disposition": decision.disposition.value,
                    "export_to_golden": export_to_golden,
                },
                occurred_at_utc=ts,
            )
        )
        return decision

    async def get_review_history(
        self,
        *,
        tenant: TenantContext,
        audit_id: AuditID | None = None,
    ) -> Sequence[ReviewDecision]:
        """Return full append-only review history for the tenant (and optional audit_id)."""
        return await self._ledger.query_review_decisions(tenant=tenant, audit_id=audit_id)
