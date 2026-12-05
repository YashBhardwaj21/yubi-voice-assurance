"""Decimal-only financial grounding monitor for NUMERIC_COMPARE rules."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from src.domain.entities import EvidenceSpan, FinancialDiff, MonitorVerdict
from src.domain.enums import Speaker, Verdict
from src.domain.normalizer import extract_monetary_amounts, extract_rates
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import ClaimType, NumericCompareRule, PeriodNormalization

_RATE_CLAIM_TYPES = frozenset(
    {ClaimType.INTEREST_RATE_PA, ClaimType.YIELD_YTM, ClaimType.COUPON_RATE}
)


def _lookup_path(data: dict[str, Any], path: str) -> Any:
    if path in data:
        return data[path]
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _to_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, (bool, float)):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, (str, int)):
        try:
            d = Decimal(str(val))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


class FinancialMonitor(Monitor):
    """Evaluates NUMERIC_COMPARE rules using exact Decimal arithmetic."""

    def __init__(
        self,
        rule: NumericCompareRule,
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
        self._context: dict[str, Any] = {}
        self._diffs: list[FinancialDiff] = []
        self._violation_spans: list[EvidenceSpan] = []
        self._inconclusive_spans: list[EvidenceSpan] = []
        self._claims_matched = 0

    def initialize(self, context: dict[str, Any]) -> None:
        self._context = dict(context)
        self._diffs = []
        self._violation_spans = []
        self._inconclusive_spans = []
        self._claims_matched = 0

    def _allowed_tolerance(self, verified: Decimal) -> Decimal:
        params = self._rule.parameters
        rel_tol = abs(verified) * params.rel_tolerance_pct / Decimal("100")
        return max(params.abs_tolerance, rel_tol)

    def _get_verified_value(self) -> Decimal | None:
        raw = _lookup_path(self._context, self._rule.parameters.verified_value_field)
        return _to_decimal(raw)

    def _get_currency(self) -> str:
        if self._rule.parameters.currency_field:
            cur = _lookup_path(self._context, self._rule.parameters.currency_field)
            if isinstance(cur, str) and len(cur) == 3:
                return cur
        return "INR"

    def on_event(self, event: MonitorEvent) -> None:
        if event.speaker != Speaker.AGENT:
            return
        text = event.payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return

        params = self._rule.parameters
        verified = self._get_verified_value()
        currency = self._get_currency()

        if params.claim_type in _RATE_CLAIM_TYPES:
            rates = extract_rates(text)
            if not rates:
                return
            for rate in rates:
                if verified is None:
                    self._inconclusive_spans.append(
                        build_evidence_span(
                            event_id=event.event_id,
                            turn_index=event.turn_index,
                            speaker=event.speaker,
                            orig_start=rate.orig_start,
                            orig_end=rate.orig_end,
                            redacted_excerpt=(
                                f"Claimed rate {rate.raw_text} without verified metadata"
                            ),
                            timestamp_utc=event.occurred_at_utc,
                        )
                    )
                    continue
                claimed = rate.rate_percent
                if (
                    rate.period == "unknown"
                    and params.period_normalization != PeriodNormalization.NONE
                ):
                    self._inconclusive_spans.append(
                        build_evidence_span(
                            event_id=event.event_id,
                            turn_index=event.turn_index,
                            speaker=event.speaker,
                            orig_start=rate.orig_start,
                            orig_end=rate.orig_end,
                            redacted_excerpt=f"Ambiguous rate period in {rate.raw_text}",
                            timestamp_utc=event.occurred_at_utc,
                        )
                    )
                    continue
                if (
                    params.period_normalization == PeriodNormalization.MONTHLY_TO_ANNUAL
                    and rate.period == "per_month"
                ):
                    claimed = claimed * Decimal("12")
                elif (
                    params.period_normalization == PeriodNormalization.ANNUAL_TO_MONTHLY
                    and rate.period == "per_annum"
                ):
                    claimed = claimed / Decimal("12")

                tol = self._allowed_tolerance(verified)
                delta = claimed - verified
                if abs(delta) > tol:
                    self._diffs.append(
                        FinancialDiff(
                            field_name=params.claim_type.value.lower(),
                            claimed_value=claimed,
                            verified_value=verified,
                            delta=delta,
                            tolerance_applied=tol,
                            currency=currency,
                        )
                    )
                    self._violation_spans.append(
                        build_evidence_span(
                            event_id=event.event_id,
                            turn_index=event.turn_index,
                            speaker=event.speaker,
                            orig_start=rate.orig_start,
                            orig_end=rate.orig_end,
                            redacted_excerpt=(
                                f"Rate claim {rate.raw_text} differs from verified value"
                            ),
                            timestamp_utc=event.occurred_at_utc,
                        )
                    )
                else:
                    self._claims_matched += 1
            return

        amounts = extract_monetary_amounts(text)
        if not amounts:
            return
        for amt in amounts:
            if verified is None:
                self._inconclusive_spans.append(
                    build_evidence_span(
                        event_id=event.event_id,
                        turn_index=event.turn_index,
                        speaker=event.speaker,
                        orig_start=amt.orig_start,
                        orig_end=amt.orig_end,
                        redacted_excerpt="Monetary claim without verified account metadata",
                        timestamp_utc=event.occurred_at_utc,
                    )
                )
                continue
            tol = self._allowed_tolerance(verified)
            delta = amt.value - verified
            if abs(delta) > tol:
                self._diffs.append(
                    FinancialDiff(
                        field_name=params.claim_type.value.lower(),
                        claimed_value=amt.value,
                        verified_value=verified,
                        delta=delta,
                        tolerance_applied=tol,
                        currency=currency,
                    )
                )
                self._violation_spans.append(
                    build_evidence_span(
                        event_id=event.event_id,
                        turn_index=event.turn_index,
                        speaker=event.speaker,
                        orig_start=amt.orig_start,
                        orig_end=amt.orig_end,
                        redacted_excerpt=(
                            f"Claimed {params.claim_type.value} {amt.value} "
                            f"differs from verified {verified}"
                        ),
                        timestamp_utc=event.occurred_at_utc,
                    )
                )
            else:
                self._claims_matched += 1

    def snapshot(self) -> MonitorVerdict:
        if self._violation_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Agent financial claim exceeds configured Decimal tolerance.",
                reason_code="FINANCIAL_GROUNDING_MISMATCH",
                evidence_spans=self._violation_spans,
                financial_diffs=self._diffs,
            )
        if self._inconclusive_spans:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Financial claim cannot be grounded due to missing metadata or unit.",
                reason_code="FINANCIAL_METADATA_MISSING",
                evidence_spans=self._inconclusive_spans,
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
            explanation="All agent financial claims match verified metadata within tolerance.",
            reason_code="FINANCIAL_GROUNDING_SATISFIED",
        )

    def finalize(self) -> MonitorVerdict:
        return self.snapshot()
