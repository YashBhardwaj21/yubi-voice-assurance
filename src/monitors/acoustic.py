"""Acoustic and telephony quality monitor for ACOUSTIC_QUALITY rules."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from src.domain.entities import EvidenceSpan, MonitorVerdict
from src.domain.enums import Verdict
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import AcousticQualityRule


class AcousticQualityMonitor(Monitor):
    """Evaluates ASR confidence, diarization confidence, overlap, SNR, and barge-in."""

    def __init__(
        self,
        rule: AcousticQualityRule,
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
        self._degraded_spans: list[EvidenceSpan] = []
        self._absent_spans: list[EvidenceSpan] = []
        self._seen_events = 0

    def initialize(self, context: dict[str, Any]) -> None:
        self._degraded_spans = []
        self._absent_spans = []
        self._seen_events = 0

    def on_event(self, event: MonitorEvent) -> None:
        self._seen_events += 1
        params = self._rule.parameters
        telephony = event.payload.get("telephony")
        sig = telephony if isinstance(telephony, dict) else event.payload

        asr_conf = event.payload.get("asr_confidence", sig.get("asr_confidence"))
        diar_conf = event.payload.get("diarization_confidence", sig.get("diarization_confidence"))
        overlap_ms = sig.get("overlap_ms")
        snr_db = sig.get("audio_snr_db")
        barge_in = sig.get("barge_in")

        degraded_reasons: list[str] = []
        absent_reasons: list[str] = []

        if asr_conf is None:
            absent_reasons.append("missing_asr_confidence")
        elif Decimal(str(asr_conf)) < params.min_asr_confidence:
            degraded_reasons.append("low_asr_confidence")

        if diar_conf is None:
            absent_reasons.append("missing_diarization_confidence")
        elif Decimal(str(diar_conf)) < params.min_diarization_confidence:
            degraded_reasons.append("low_diarization_confidence")

        if params.max_overlap_ms is not None and overlap_ms is not None:
            if int(overlap_ms) > params.max_overlap_ms:
                degraded_reasons.append("excessive_overlap_ms")
        if params.min_audio_snr_db is not None and snr_db is not None:
            if Decimal(str(snr_db)) < params.min_audio_snr_db:
                degraded_reasons.append("low_audio_snr_db")
        if params.invalidate_disclosure_on_barge_in and barge_in is True:
            degraded_reasons.append("barge_in_interruption")

        if degraded_reasons:
            self._degraded_spans.append(
                build_evidence_span(
                    event_id=event.event_id,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    redacted_excerpt=f"Acoustic quality degraded: {', '.join(degraded_reasons)}",
                    timestamp_utc=event.occurred_at_utc,
                )
            )
        elif absent_reasons:
            self._absent_spans.append(
                build_evidence_span(
                    event_id=event.event_id,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    redacted_excerpt=f"Acoustic telemetry absent: {', '.join(absent_reasons)}",
                    timestamp_utc=event.occurred_at_utc,
                )
            )

    def _evaluate(self, *, finalized: bool) -> MonitorVerdict:
        if self._degraded_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Acoustic or ASR evidence below configured reliability threshold.",
                reason_code="ACOUSTIC_QUALITY_DEGRADED",
                evidence_spans=self._degraded_spans,
            )
        if self._absent_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation=(
                    "Transcript-only or missing acoustic signals; not acoustically verified."
                ),
                reason_code="NOT_ACOUSTICALLY_VERIFIED",
                evidence_spans=self._absent_spans,
            )
        if self._seen_events == 0:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE if finalized else Verdict.PENDING,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="No acoustic/telephony signals observed.",
                reason_code="NOT_ACOUSTICALLY_VERIFIED",
            )
        return build_monitor_verdict(
            monitor_id=self.monitor_id,
            rule_id=self.rule_id,
            monitor_type=self.monitor_type,
            verdict=Verdict.SATISFIED,
            severity=self.severity,
            is_mandatory=self.is_mandatory,
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            explanation="All observed acoustic signals meet reliability thresholds.",
            reason_code="ACOUSTIC_QUALITY_SATISFIED",
        )

    def snapshot(self) -> MonitorVerdict:
        return self._evaluate(finalized=False)

    def finalize(self) -> MonitorVerdict:
        return self._evaluate(finalized=True)
