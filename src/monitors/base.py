"""Base Monitor interface and deterministic EvidenceSpan / MonitorVerdict builders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

from src.domain.entities import (
    DomainModel,
    EvidenceSpan,
    FinancialDiff,
    MonitorVerdict,
)
from src.domain.enums import SeverityLevel, Speaker, Verdict


class MonitorEvent(DomainModel):
    """Normalized event envelope passed to monitors during evaluation."""

    event_id: str | None = None
    event_type: str
    turn_index: int = 0
    speaker: Speaker = Speaker.SYSTEM
    occurred_at_utc: datetime
    payload: dict[str, Any]


class Monitor(ABC):
    """Abstract base class for all deterministic and composite policy monitors."""

    monitor_id: str
    rule_id: str
    monitor_type: str
    policy_id: str
    policy_version: str
    severity: SeverityLevel
    is_mandatory: bool

    @abstractmethod
    def initialize(self, context: dict[str, Any]) -> None:
        """Initialize monitor state for a single call/request evaluation."""

    @abstractmethod
    def on_event(self, event: MonitorEvent) -> None:
        """Consume one ordered event into the monitor's state."""

    @abstractmethod
    def snapshot(self) -> MonitorVerdict:
        """Return the current four-valued MonitorVerdict without finalizing."""

    @abstractmethod
    def finalize(self) -> MonitorVerdict:
        """Finalize evaluation at stream/call end and return MonitorVerdict."""


def build_evidence_span(
    *,
    turn_index: int,
    speaker: Speaker,
    redacted_excerpt: str,
    timestamp_utc: datetime,
    event_id: str | None = None,
    orig_start: int | None = None,
    orig_end: int | None = None,
    norm_start: int | None = None,
    norm_end: int | None = None,
    source_reference: str | None = None,
) -> EvidenceSpan:
    """Construct a validated, immutable EvidenceSpan."""
    return EvidenceSpan(
        event_id=event_id,
        turn_index=turn_index,
        speaker=speaker,
        orig_start=orig_start,
        orig_end=orig_end,
        norm_start=norm_start,
        norm_end=norm_end,
        redacted_excerpt=redacted_excerpt[:1000] if redacted_excerpt else "[REDACTED]",
        timestamp_utc=timestamp_utc,
        source_reference=source_reference,
    )


def build_monitor_verdict(
    *,
    monitor_id: str,
    rule_id: str,
    monitor_type: str,
    verdict: Verdict,
    severity: SeverityLevel,
    is_mandatory: bool,
    policy_id: str,
    policy_version: str,
    explanation: str,
    reason_code: str,
    evidence_spans: Sequence[EvidenceSpan] = (),
    financial_diffs: Sequence[FinancialDiff] = (),
    confidence: float | None = None,
    conformal_set: tuple[Literal[0, 1], ...] = (),
    abstained: bool = False,
) -> MonitorVerdict:
    """Construct a validated, immutable MonitorVerdict."""
    return MonitorVerdict(
        monitor_id=monitor_id,
        rule_id=rule_id,
        monitor_type=monitor_type,
        verdict=verdict,
        severity=severity,
        is_mandatory=is_mandatory,
        policy_id=policy_id,
        policy_version=policy_version,
        evidence_spans=list(evidence_spans),
        financial_diffs=list(financial_diffs),
        confidence=confidence,
        conformal_set=conformal_set,
        abstained=abstained,
        explanation=explanation[:2000],
        reason_code=reason_code,
    )
