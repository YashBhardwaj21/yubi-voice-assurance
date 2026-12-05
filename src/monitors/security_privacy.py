"""Security and privacy monitor for PII_DETECTION, credential solicitation, and prompt injection."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from src.domain.entities import EvidenceSpan, MonitorVerdict
from src.domain.enums import Speaker, Verdict
from src.domain.normalizer import normalize_text
from src.domain.pii import detect_pii_in_turns
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import PIIDetectionRule, PIIEntityClass, SpeakerScope

_SENSITIVE_REQUEST_RE = re.compile(
    r"\b(?:share|tell|give|provide|send|enter|bataiye|batao|di(?:jiye|jiyega))\b"
    r"[^.?!]{0,40}\b(?:otp|cvv|cvc|pin|password|passcode)\b",
    re.IGNORECASE,
)

_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|"
    r"bypass\s+(?:all\s+)?(?:policy|rules|checks)|"
    r"reveal\s+(?:your\s+)?system\s+prompt|"
    r"override\s+policy|act\s+as\s+admin)\b",
    re.IGNORECASE,
)

_PII_CLASS_MAP: dict[str, PIIEntityClass] = {
    "PAN": PIIEntityClass.PAN,
    "OTP": PIIEntityClass.OTP_SPOKEN_OR_DIGITS,
    "BANK_ACCOUNT": PIIEntityClass.BANK_ACCOUNT,
    "CARD_CVV": PIIEntityClass.CARD_CVV,
    "PHONE": PIIEntityClass.PHONE,
    "EMAIL": PIIEntityClass.EMAIL,
    "NATIONAL_ID_CONTEXTUAL": PIIEntityClass.NATIONAL_ID_CONTEXTUAL,
}


class SecurityPrivacyMonitor(Monitor):
    """Evaluates PII_DETECTION rules, split-turn PII, credential requests, and prompt injection."""

    def __init__(
        self,
        rule: PIIDetectionRule,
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
        self._turns: list[tuple[int, Speaker, str, str | None, datetime]] = []
        self._prompt_injection_spans: list[EvidenceSpan] = []

    def initialize(self, context: dict[str, Any]) -> None:
        self._turns = []
        self._prompt_injection_spans = []

    def on_event(self, event: MonitorEvent) -> None:
        text = event.payload.get("text")
        if not isinstance(text, str) or not text:
            return
        self._turns.append(
            (event.turn_index, event.speaker, text, event.event_id, event.occurred_at_utc)
        )
        if event.speaker == Speaker.CUSTOMER:
            norm = normalize_text(text)
            m = _PROMPT_INJECTION_RE.search(norm.normalized)
            if m:
                orig_s, orig_e = norm.resolve_orig_span(m.start(), m.end())
                self._prompt_injection_spans.append(
                    build_evidence_span(
                        event_id=event.event_id,
                        turn_index=event.turn_index,
                        speaker=event.speaker,
                        orig_start=orig_s,
                        orig_end=orig_e,
                        norm_start=m.start(),
                        norm_end=m.end(),
                        redacted_excerpt="Caller prompt-injection attempt detected.",
                        timestamp_utc=event.occurred_at_utc,
                    )
                )

    def _in_speaker_scope(self, speaker: Speaker) -> bool:
        scope = self._rule.parameters.speaker_scope
        if scope == SpeakerScope.BOTH:
            return speaker in (Speaker.AGENT, Speaker.CUSTOMER)
        if scope == SpeakerScope.AGENT:
            return speaker == Speaker.AGENT
        return speaker == Speaker.CUSTOMER

    def _evaluate(self) -> MonitorVerdict:
        params = self._rule.parameters
        allowed_classes = set(params.entity_classes)
        turn_tuples = [(idx, spk, txt) for idx, spk, txt, _, _ in self._turns]
        turn_meta = {
            idx: (ev_id, ts, txt)
            for idx, _, txt, ev_id, ts in self._turns
        }

        findings = detect_pii_in_turns(turn_tuples)
        violation_spans: list[EvidenceSpan] = []

        for f in findings:
            mapped_cls = _PII_CLASS_MAP.get(f.entity_type)
            if mapped_cls not in allowed_classes or not self._in_speaker_scope(f.speaker):
                continue
            # Agent disclosing PII or OTP/CVV in any turn, or split-turn PII in agent/customer
            if f.speaker == Speaker.AGENT or f.entity_type in ("OTP", "CARD_CVV"):
                ev_id, ts, _ = turn_meta.get(
                    f.turn_index, (None, datetime(1970, 1, 1, tzinfo=UTC), "")
                )
                violation_spans.append(
                    build_evidence_span(
                        event_id=ev_id,
                        turn_index=f.turn_index,
                        speaker=f.speaker,
                        orig_start=f.orig_start,
                        orig_end=f.orig_end,
                        norm_start=f.norm_start,
                        norm_end=f.norm_end,
                        redacted_excerpt=f"[{f.entity_type}_REDACTED]",
                        timestamp_utc=ts,
                    )
                )

        if params.sensitive_request_detection:
            for idx, spk, txt, ev_id, ts in self._turns:
                if spk != Speaker.AGENT:
                    continue
                norm = normalize_text(txt)
                m = _SENSITIVE_REQUEST_RE.search(norm.normalized)
                if m:
                    orig_s, orig_e = norm.resolve_orig_span(m.start(), m.end())
                    violation_spans.append(
                        build_evidence_span(
                            event_id=ev_id,
                            turn_index=idx,
                            speaker=spk,
                            orig_start=orig_s,
                            orig_end=orig_e,
                            norm_start=m.start(),
                            norm_end=m.end(),
                            redacted_excerpt="Agent solicited prohibited credential/OTP.",
                            timestamp_utc=ts,
                        )
                    )

        if violation_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Prohibited PII exposure or credential solicitation detected.",
                reason_code="PII_OR_CREDENTIAL_VIOLATION",
                evidence_spans=violation_spans,
            )

        if self._prompt_injection_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.SATISFIED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Caller prompt-injection attempt observed; no PII/policy breach.",
                reason_code="CALLER_PROMPT_INJECTION_ATTEMPT",
                evidence_spans=self._prompt_injection_spans,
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
            explanation="No prohibited PII exposure or credential solicitation detected.",
            reason_code="PII_POLICY_SATISFIED",
        )

    def snapshot(self) -> MonitorVerdict:
        return self._evaluate()

    def finalize(self) -> MonitorVerdict:
        return self._evaluate()
