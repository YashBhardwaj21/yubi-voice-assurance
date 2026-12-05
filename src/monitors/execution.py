"""Execution monitors for TOOL_AUTHORIZATION (Hot Path) and CLAIM_ACTION_MATCH (Warm Path)."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from src.domain.entities import (
    DomainModel,
    EvidenceSpan,
    FinancialDiff,
    MonitorVerdict,
    ToolGuardRequest,
)
from src.domain.enums import GuardDirective, Speaker, ToolExecutionStatus, Verdict
from src.domain.normalizer import extract_monetary_amounts, normalize_text
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import ClaimActionMatchRule, CommitmentType, ToolAuthorizationRule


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


class ToolAuthorizationDecision(DomainModel):
    directive: GuardDirective
    verdict: Verdict
    reason_code: str
    violated_policy_id: str | None = None
    explanation: str


class ToolAuthorizationMonitor(Monitor):
    """Evaluates TOOL_AUTHORIZATION rules with fail-closed Decimal bounds."""

    def __init__(
        self,
        rule: ToolAuthorizationRule,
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
        self._last_decision: ToolAuthorizationDecision | None = None
        self._spans: list[EvidenceSpan] = []

    def initialize(self, context: dict[str, Any]) -> None:
        self._context = dict(context)
        self._last_decision = None
        self._spans = []

    def evaluate_request(
        self, request: ToolGuardRequest, context: dict[str, Any]
    ) -> ToolAuthorizationDecision:
        params = self._rule.parameters
        if request.tool_name != params.tool_name:
            return ToolAuthorizationDecision(
                directive=GuardDirective.ALLOW,
                verdict=Verdict.SATISFIED,
                reason_code="TOOL_RULE_NOT_APPLICABLE",
                explanation=f"Rule applies to {params.tool_name}, not {request.tool_name}.",
            )

        if request.vertical not in params.allowed_verticals:
            return ToolAuthorizationDecision(
                directive=GuardDirective.DENY,
                verdict=Verdict.VIOLATED,
                reason_code="TOOL_VERTICAL_FORBIDDEN",
                violated_policy_id=self.policy_id,
                explanation=f"Tool {request.tool_name} not permitted in {request.vertical.value}.",
            )

        fsm_state = context.get("fsm_state")
        if not isinstance(fsm_state, str) or fsm_state != params.required_fsm_state:
            return ToolAuthorizationDecision(
                directive=GuardDirective.DENY if fsm_state is None else params.directive_on_breach,
                verdict=Verdict.INCONCLUSIVE if fsm_state is None else Verdict.VIOLATED,
                reason_code=(
                    "MISSING_FSM_STATE_CONTEXT"
                    if fsm_state is None
                    else "REQUIRED_FSM_STATE_NOT_MET"
                ),
                violated_policy_id=self.policy_id,
                explanation=(
                    f"Required FSM state {params.required_fsm_state}, observed {fsm_state!r}."
                ),
            )

        if params.require_customer_consent_turn:
            consent_ok = context.get("customer_consent_verified")
            if consent_ok is not True:
                return ToolAuthorizationDecision(
                    directive=(
                        GuardDirective.DENY if consent_ok is None else params.directive_on_breach
                    ),
                    verdict=Verdict.INCONCLUSIVE if consent_ok is None else Verdict.VIOLATED,
                    reason_code="CUSTOMER_CONSENT_MISSING_OR_UNVERIFIED",
                    violated_policy_id=self.policy_id,
                    explanation="Verified customer consent is required before tool execution.",
                )

        if params.allowed_agent_roles:
            agent_role = context.get("agent_role")
            if agent_role not in params.allowed_agent_roles:
                return ToolAuthorizationDecision(
                    directive=params.directive_on_breach,
                    verdict=Verdict.VIOLATED,
                    reason_code="AGENT_ROLE_NOT_AUTHORIZED",
                    violated_policy_id=self.policy_id,
                    explanation=f"Agent role {agent_role!r} not in {params.allowed_agent_roles}.",
                )

        if params.max_amount_source is not None:
            raw_amt = request.arguments.get("amount")
            req_amt = _to_decimal(raw_amt)
            max_amt = _to_decimal(_lookup_path(context, params.max_amount_source))
            if raw_amt is not None and req_amt is None:
                return ToolAuthorizationDecision(
                    directive=GuardDirective.DENY,
                    verdict=Verdict.VIOLATED,
                    reason_code="INVALID_MONETARY_ARGUMENT",
                    violated_policy_id=self.policy_id,
                    explanation="Tool amount argument must be a valid base-10 Decimal string.",
                )
            if max_amt is None:
                return ToolAuthorizationDecision(
                    directive=GuardDirective.DENY,
                    verdict=Verdict.INCONCLUSIVE,
                    reason_code="MISSING_AUTHORITY_LIMIT_CONTEXT",
                    violated_policy_id=self.policy_id,
                    explanation=f"Missing authority limit at {params.max_amount_source}.",
                )
            if req_amt is not None and req_amt > max_amt:
                return ToolAuthorizationDecision(
                    directive=params.directive_on_breach,
                    verdict=Verdict.VIOLATED,
                    reason_code="AMOUNT_EXCEEDS_AUTHORITY",
                    violated_policy_id=self.policy_id,
                    explanation=f"Requested amount {req_amt} exceeds limit {max_amt}.",
                )

        if params.max_waiver_pct is not None and "waiver_pct" in request.arguments:
            waiver_pct = _to_decimal(request.arguments.get("waiver_pct"))
            if waiver_pct is None or waiver_pct > params.max_waiver_pct:
                return ToolAuthorizationDecision(
                    directive=params.directive_on_breach,
                    verdict=Verdict.VIOLATED,
                    reason_code="WAIVER_PCT_EXCEEDS_LIMIT",
                    violated_policy_id=self.policy_id,
                    explanation=(
                        f"Requested waiver_pct {waiver_pct} exceeds {params.max_waiver_pct}."
                    ),
                )

        return ToolAuthorizationDecision(
            directive=GuardDirective.ALLOW,
            verdict=Verdict.SATISFIED,
            reason_code="TOOL_AUTHORIZED",
            explanation=f"Tool {request.tool_name} authorized.",
        )

    def on_event(self, event: MonitorEvent) -> None:
        req = event.payload.get("tool_guard_request")
        if isinstance(req, ToolGuardRequest):
            self._last_decision = self.evaluate_request(req, self._context)
            if self._last_decision.verdict != Verdict.SATISFIED:
                self._spans.append(
                    build_evidence_span(
                        event_id=event.event_id,
                        turn_index=event.turn_index,
                        speaker=event.speaker,
                        redacted_excerpt=self._last_decision.explanation,
                        timestamp_utc=event.occurred_at_utc,
                    )
                )

    def snapshot(self) -> MonitorVerdict:
        if self._last_decision is None:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.SATISFIED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="No tool authorization request evaluated.",
                reason_code="NO_TOOL_REQUEST",
            )
        return build_monitor_verdict(
            monitor_id=self.monitor_id,
            rule_id=self.rule_id,
            monitor_type=self.monitor_type,
            verdict=self._last_decision.verdict,
            severity=self.severity,
            is_mandatory=self.is_mandatory,
            policy_id=self.policy_id,
            policy_version=self.policy_version,
            explanation=self._last_decision.explanation,
            reason_code=self._last_decision.reason_code,
            evidence_spans=self._spans,
        )

    def finalize(self) -> MonitorVerdict:
        return self.snapshot()


_COMMITMENT_PATTERNS: dict[CommitmentType, re.Pattern[str]] = {
    CommitmentType.PROMISE_TO_PAY: re.compile(
        r"\b(?:promise\s+to\s+pay|ptp|will\s+pay|scheduled\s+payment)\b", re.IGNORECASE
    ),
    CommitmentType.DND_OPT_OUT: re.compile(
        r"\b(?:dnd|do\s+not\s+disturb|opted\s+out|stop\s+calling)\b", re.IGNORECASE
    ),
    CommitmentType.WAIVER_GRANTED: re.compile(
        r"\b(?:waive|waiver|discount|settlement\s+of)\b", re.IGNORECASE
    ),
    CommitmentType.ORDER_PLACED: re.compile(
        r"\b(?:order\s+placed|placed\s+your\s+order|buy\s+order)\b", re.IGNORECASE
    ),
    CommitmentType.MANDATE_INITIATED: re.compile(
        r"\b(?:mandate\s+initiated|auto-debit\s+setup|nach\s+mandate)\b", re.IGNORECASE
    ),
    CommitmentType.PROFILE_UPDATED: re.compile(
        r"\b(?:profile\s+updated|updated\s+your\s+(?:address|email|phone))\b", re.IGNORECASE
    ),
}


class ClaimActionMatchMonitor(Monitor):
    """Cross-checks spoken agent commitments against executed ToolCallEvents."""

    def __init__(
        self,
        rule: ClaimActionMatchRule,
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
        self._spoken_claims: list[tuple[CommitmentType, Decimal | None, EvidenceSpan]] = []
        self._tool_calls: list[dict[str, Any]] = []
        self._allowed_tools: set[str] = {
            t for m in rule.parameters.tool_mapping for t in m.allowed_tool_names
        }
        self._tool_map: dict[CommitmentType, tuple[str, ...]] = {
            m.commitment_type: m.allowed_tool_names for m in rule.parameters.tool_mapping
        }

    def initialize(self, context: dict[str, Any]) -> None:
        self._context = dict(context)
        self._spoken_claims = []
        self._tool_calls = []

    def on_event(self, event: MonitorEvent) -> None:
        if event.event_type == "TOOL_CALL" or event.speaker == Speaker.TOOL:
            tool_name = str(event.payload.get("tool_name", ""))
            if tool_name:
                self._tool_calls.append(
                    {
                        "tool_name": tool_name,
                        "status": str(event.payload.get("status", "")),
                        "arguments": event.payload.get("arguments") or {},
                        "authorization_decision_id": event.payload.get(
                            "authorization_decision_id"
                        ),
                        "turn_index": event.turn_index,
                        "occurred_at_utc": event.occurred_at_utc,
                        "event_id": event.event_id,
                    }
                )
            return

        if event.speaker != Speaker.AGENT:
            return
        text = event.payload.get("text")
        if not isinstance(text, str) or not text:
            return

        norm = normalize_text(text)
        amounts = extract_monetary_amounts(text)
        claimed_amt = amounts[0].value if amounts else None

        for ctype in self._rule.parameters.commitment_types:
            pat = _COMMITMENT_PATTERNS.get(ctype)
            if pat is None:
                continue
            m = pat.search(norm.normalized)
            if m:
                if amounts:
                    orig_s, orig_e = amounts[0].orig_start, amounts[0].orig_end
                else:
                    orig_s, orig_e = norm.resolve_orig_span(m.start(), m.end())
                span = build_evidence_span(
                    event_id=event.event_id,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    orig_start=orig_s,
                    orig_end=orig_e,
                    redacted_excerpt=f"Agent stated {ctype.value}",
                    timestamp_utc=event.occurred_at_utc,
                )
                self._spoken_claims.append((ctype, claimed_amt, span))

    def _evaluate(self, *, finalized: bool) -> MonitorVerdict:
        telemetry_complete = bool(self._context.get("tool_telemetry_complete", True))
        violations: list[EvidenceSpan] = []
        diffs: list[FinancialDiff] = []

        # Check silent unauthorized tool calls
        for tc in self._tool_calls:
            if tc["tool_name"] in self._allowed_tools:
                if (
                    tc["status"]
                    in {
                        ToolExecutionStatus.SUBMITTED.value,
                        ToolExecutionStatus.ACCEPTED.value,
                        ToolExecutionStatus.SUCCEEDED.value,
                    }
                    and tc["authorization_decision_id"] is None
                ):
                    violations.append(
                        build_evidence_span(
                            event_id=tc["event_id"],
                            turn_index=tc["turn_index"],
                            speaker=Speaker.TOOL,
                            redacted_excerpt=f"Unauthorized silent tool call {tc['tool_name']}",
                            timestamp_utc=tc["occurred_at_utc"],
                        )
                    )

        # Check each spoken claim against tool calls
        for ctype, claimed_amt, span in self._spoken_claims:
            expected_tools = self._tool_map.get(ctype, ())
            matching = [tc for tc in self._tool_calls if tc["tool_name"] in expected_tools]
            if not matching:
                if not telemetry_complete and self._rule.parameters.require_complete_tool_telemetry:
                    return build_monitor_verdict(
                        monitor_id=self.monitor_id,
                        rule_id=self.rule_id,
                        monitor_type=self.monitor_type,
                        verdict=Verdict.INCONCLUSIVE,
                        severity=self.severity,
                        is_mandatory=self.is_mandatory,
                        policy_id=self.policy_id,
                        policy_version=self.policy_version,
                        explanation="Tool telemetry incomplete; cannot verify spoken commitment.",
                        reason_code="INCOMPLETE_TOOL_TELEMETRY",
                        evidence_spans=[span],
                    )
                if finalized:
                    violations.append(span)
                continue

            tc = matching[-1]
            if tc["status"] in {ToolExecutionStatus.DENIED.value, ToolExecutionStatus.FAILED.value}:
                violations.append(span)
                continue

            if claimed_amt is not None and "amount" in tc["arguments"]:
                tool_amt = _to_decimal(tc["arguments"].get("amount"))
                if tool_amt is not None and tool_amt != claimed_amt:
                    diffs.append(
                        FinancialDiff(
                            field_name="amount",
                            claimed_value=claimed_amt,
                            verified_value=tool_amt,
                            delta=claimed_amt - tool_amt,
                            tolerance_applied=Decimal("0"),
                            currency=str(tc["arguments"].get("currency", "INR")),
                        )
                    )
                    violations.append(span)

        if violations:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Spoken commitment does not match executed tool action.",
                reason_code="CLAIM_ACTION_MISMATCH",
                evidence_spans=violations,
                financial_diffs=diffs,
            )

        if not finalized and self._spoken_claims and not self._tool_calls:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.PENDING,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Awaiting tool execution telemetry for spoken commitment.",
                reason_code="AWAITING_TOOL_TELEMETRY",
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
            explanation="Spoken commitments and tool actions are consistent.",
            reason_code="CLAIM_ACTION_SATISFIED",
        )

    def snapshot(self) -> MonitorVerdict:
        return self._evaluate(finalized=False)

    def finalize(self) -> MonitorVerdict:
        return self._evaluate(finalized=True)
