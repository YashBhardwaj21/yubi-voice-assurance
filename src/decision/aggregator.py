"""Fail-closed, non-lossy DecisionAggregator for Call Audit outcomes."""

from __future__ import annotations

from collections.abc import Sequence

from src.domain.entities import DomainModel, MonitorVerdict, SemanticScoreResult
from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    ReconciliationStatus,
    SeverityLevel,
    Verdict,
)

_SEVERITY_ORDER: dict[SeverityLevel, int] = {
    SeverityLevel.CRITICAL: 4,
    SeverityLevel.HIGH: 3,
    SeverityLevel.MEDIUM: 2,
    SeverityLevel.LOW: 1,
    SeverityLevel.INFO: 0,
}


class AggregatedDecision(DomainModel):
    lifecycle_status: AuditStatus
    aggregate_outcome: AuditOutcome
    highest_severity: SeverityLevel | None
    requires_human_review: bool
    reason_codes: tuple[str, ...]
    evidence_references: tuple[str, ...]
    verdicts: tuple[MonitorVerdict, ...]


class DecisionAggregator:
    """Non-lossy aggregator enforcing fail-closed precedence and abstention safety."""

    def aggregate(
        self,
        verdicts: Sequence[MonitorVerdict],
        *,
        semantic_result: SemanticScoreResult | None = None,
        reconciliation_status: ReconciliationStatus | None = None,
        stream_complete: bool = True,
    ) -> AggregatedDecision:
        preserved = tuple(verdicts)

        violated = [v for v in preserved if v.verdict == Verdict.VIOLATED]
        mandatory_inconclusive = any(
            v.is_mandatory and v.verdict == Verdict.INCONCLUSIVE for v in preserved
        )
        any_inconclusive = any(v.verdict == Verdict.INCONCLUSIVE for v in preserved)
        mandatory_pending = any(
            v.is_mandatory and v.verdict == Verdict.PENDING for v in preserved
        )

        semantic_abstained = semantic_result is not None and (
            semantic_result.abstained
            or semantic_result.out_of_distribution
            or len(semantic_result.conformal_set) != 1
        )
        recon_pending = reconciliation_status == ReconciliationStatus.PENDING
        still_pending = mandatory_pending or recon_pending or not stream_complete

        reason_codes_set: set[str] = {v.reason_code for v in preserved}
        if semantic_abstained:
            reason_codes_set.add("SEMANTIC_ABSTAINED_OR_OOD")
        if recon_pending:
            reason_codes_set.add("RECONCILIATION_PENDING")
        if not stream_complete:
            reason_codes_set.add("STREAM_INCOMPLETE")

        evidence_refs_set: set[str] = set()
        for v in preserved:
            for span in v.evidence_spans:
                if span.source_reference:
                    evidence_refs_set.add(span.source_reference)
                elif span.event_id:
                    evidence_refs_set.add(span.event_id)

        highest_severity: SeverityLevel | None = None
        if violated:
            highest_severity = max(
                (v.severity for v in violated),
                key=lambda s: _SEVERITY_ORDER[s],
            )
        elif any_inconclusive or semantic_abstained:
            relevant = [v.severity for v in preserved if v.verdict == Verdict.INCONCLUSIVE]
            if relevant:
                highest_severity = max(relevant, key=lambda s: _SEVERITY_ORDER[s])

        if violated:
            outcome = AuditOutcome.ALERT
            lifecycle = AuditStatus.PROVISIONAL if still_pending else AuditStatus.FINALIZED
            requires_review = True
        elif mandatory_inconclusive or semantic_abstained or any_inconclusive:
            outcome = AuditOutcome.REVIEW_REQUIRED
            lifecycle = AuditStatus.PROVISIONAL if still_pending else AuditStatus.FINALIZED
            requires_review = True
        elif still_pending:
            outcome = AuditOutcome.INCONCLUSIVE
            lifecycle = AuditStatus.PROVISIONAL
            requires_review = False
        else:
            outcome = AuditOutcome.PASS
            lifecycle = AuditStatus.FINALIZED
            requires_review = False

        return AggregatedDecision(
            lifecycle_status=lifecycle,
            aggregate_outcome=outcome,
            highest_severity=highest_severity,
            requires_human_review=requires_review,
            reason_codes=tuple(sorted(reason_codes_set)),
            evidence_references=tuple(sorted(evidence_refs_set)),
            verdicts=preserved,
        )
