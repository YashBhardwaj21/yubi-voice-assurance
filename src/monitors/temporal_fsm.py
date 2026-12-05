"""Temporal window, bounded-operator sequence, and conversation FSM monitors."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.domain.entities import EvidenceSpan, MonitorVerdict
from src.domain.enums import Verdict
from src.monitors.base import (
    Monitor,
    MonitorEvent,
    build_evidence_span,
    build_monitor_verdict,
)
from src.policy.ast import (
    AlwaysWithinExpression,
    BoundaryMode,
    ConversationFSMRule,
    EventuallyWithinExpression,
    MustNotFollowExpression,
    PrecedesExpression,
    SequenceRule,
    TimeWindowRule,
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


class TimeWindowMonitor(Monitor):
    """Evaluates TIME_WINDOW rules in the rule's configured IANA timezone."""

    def __init__(
        self, rule: TimeWindowRule, *, monitor_id: str, policy_id: str, policy_version: str
    ) -> None:
        self._rule = rule
        self.monitor_id = monitor_id
        self.rule_id = rule.rule_id
        self.monitor_type = rule.evaluator.value
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.severity = rule.severity
        self.is_mandatory = rule.mandatory_regulatory
        self._tz = ZoneInfo(rule.parameters.timezone)
        self._context: dict[str, Any] = {}
        self._events: list[MonitorEvent] = []
        self._violations: list[EvidenceSpan] = []
        self._inconclusive_spans: list[EvidenceSpan] = []
        self._exception_used = False

    def initialize(self, context: dict[str, Any]) -> None:
        self._context = dict(context)
        self._events = []
        self._violations = []
        self._inconclusive_spans = []
        self._exception_used = False

    def _is_within_window(self, ts_utc: datetime) -> bool:
        local_dt = ts_utc.astimezone(self._tz)
        hhmm = local_dt.strftime("%H:%M")
        params = self._rule.parameters
        if params.allowed_weekdays and local_dt.isoweekday() not in params.allowed_weekdays:
            return False
        if params.start_local <= params.end_local:
            return params.start_local <= hhmm < params.end_local
        return hhmm >= params.start_local or hhmm < params.end_local

    def _check_consent_exception(self, event: MonitorEvent) -> str:
        params = self._rule.parameters
        consent_field = params.exception_consent_field
        if not consent_field and not self._rule.exceptions:
            return "NONE"

        claimed = bool(
            _lookup_path(event.payload, "consent.out_of_window_contact_authorized")
            or _lookup_path(self._context, "consent.out_of_window_contact_authorized")
        )
        proof = (_lookup_path(event.payload, consent_field) if consent_field else None) or (
            _lookup_path(self._context, consent_field) if consent_field else None
        )

        if proof:
            return "VERIFIED"
        if claimed:
            return "UNVERIFIED"
        return "NONE"

    def on_event(self, event: MonitorEvent) -> None:
        params = self._rule.parameters
        if params.boundary_mode == BoundaryMode.CALL_START and self._events:
            self._events.append(event)
            return

        if params.contact_event_types and event.event_type not in params.contact_event_types:
            self._events.append(event)
            return

        self._events.append(event)
        if not self._is_within_window(event.occurred_at_utc):
            consent_status = self._check_consent_exception(event)
            local_str = event.occurred_at_utc.astimezone(self._tz).strftime("%H:%M %Z")
            if consent_status == "VERIFIED":
                self._exception_used = True
                return
            span = build_evidence_span(
                event_id=event.event_id,
                turn_index=event.turn_index,
                speaker=event.speaker,
                redacted_excerpt=(
                    f"Contact at {local_str} outside "
                    f"{params.start_local}-{params.end_local} {params.timezone}"
                ),
                timestamp_utc=event.occurred_at_utc,
            )
            if consent_status == "UNVERIFIED":
                self._inconclusive_spans.append(span)
            else:
                self._violations.append(span)

    def snapshot(self) -> MonitorVerdict:
        if self._violations:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Contact occurred outside permitted local time window.",
                reason_code="OUTSIDE_ALLOWED_TIME_WINDOW",
                evidence_spans=self._violations,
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
                explanation="Out-of-window consent exception claimed without verified proof.",
                reason_code="UNVERIFIED_TIME_WINDOW_EXCEPTION",
                evidence_spans=self._inconclusive_spans,
            )
        if not self._events:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.PENDING,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Awaiting contact timestamp events.",
                reason_code="AWAITING_CONTACT_EVENT",
            )
        note = (
            "Contact permitted via verified express consent exception."
            if self._exception_used
            else "All evaluated contact events fall within permitted local time window."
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
            explanation=note,
            reason_code="TIME_WINDOW_SATISFIED",
        )

    def finalize(self) -> MonitorVerdict:
        if not self._events:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="No contact events observed before call finalization.",
                reason_code="MISSING_TIME_WINDOW_EVIDENCE",
            )
        return self.snapshot()


class SequenceMonitor(Monitor):
    """Evaluates SEQUENCE rules and all 4 bounded temporal operators."""

    def __init__(
        self, rule: SequenceRule, *, monitor_id: str, policy_id: str, policy_version: str
    ) -> None:
        self._rule = rule
        self.monitor_id = monitor_id
        self.rule_id = rule.rule_id
        self.monitor_type = rule.evaluator.value
        self.policy_id = policy_id
        self.policy_version = policy_version
        self.severity = rule.severity
        self.is_mandatory = rule.mandatory_regulatory
        self._seen_events: list[tuple[str, MonitorEvent]] = []
        self._violations: list[EvidenceSpan] = []
        self._has_gap = False
        self._last_turn_idx: int | None = None

    def initialize(self, context: dict[str, Any]) -> None:
        self._seen_events = []
        self._violations = []
        self._has_gap = False
        self._last_turn_idx = None

    def on_event(self, event: MonitorEvent) -> None:
        if self._last_turn_idx is not None and event.turn_index > self._last_turn_idx + 1:
            self._has_gap = True
        self._last_turn_idx = max(self._last_turn_idx or 0, event.turn_index)

        ev_name = str(event.payload.get("milestone") or event.event_type)
        self._seen_events.append((ev_name, event))
        self._evaluate_incremental(ev_name, event)

    def _span(self, event: MonitorEvent, msg: str) -> EvidenceSpan:
        return build_evidence_span(
            event_id=event.event_id,
            turn_index=event.turn_index,
            speaker=event.speaker,
            redacted_excerpt=msg,
            timestamp_utc=event.occurred_at_utc,
        )

    def _evaluate_incremental(self, ev_name: str, event: MonitorEvent) -> None:
        temporal = self._rule.temporal
        if temporal is None:
            params = self._rule.parameters
            seen_names = {name for name, _ in self._seen_events[:-1]}
            if ev_name == params.target_event:
                missing = [req for req in params.required_before if req not in seen_names]
                invalidated = any(inv in seen_names for inv in params.invalidation_events)
                if missing or invalidated:
                    self._violations.append(
                        self._span(
                            event,
                            f"{params.target_event} occurred without valid prerequisites {missing}",
                        )
                    )
            return

        if isinstance(temporal, PrecedesExpression):
            prior = [name for name, _ in self._seen_events[:-1]]
            if ev_name == temporal.event_b:
                if temporal.event_a not in prior:
                    self._violations.append(
                        self._span(event, f"{temporal.event_b} preceded {temporal.event_a}")
                    )
                else:
                    last_a = max(i for i, n in enumerate(prior) if n == temporal.event_a)
                    invalidated_after_a = any(
                        n in temporal.invalidation_events for n in prior[last_a + 1 :]
                    )
                    if invalidated_after_a:
                        self._violations.append(
                            self._span(
                                event,
                                f"{temporal.event_a} was invalidated before {temporal.event_b}",
                            )
                        )
        elif isinstance(temporal, MustNotFollowExpression):
            prior = [name for name, _ in self._seen_events[:-1]]
            if temporal.trigger_event in prior and ev_name == temporal.prohibited_event:
                last_trig = max(i for i, n in enumerate(prior) if n == temporal.trigger_event)
                until_seen = (
                    temporal.until_state is not None
                    and temporal.until_state in prior[last_trig + 1 :]
                )
                if not until_seen:
                    self._violations.append(
                        self._span(
                            event,
                            (
                                f"Prohibited {temporal.prohibited_event} followed "
                                f"{temporal.trigger_event}"
                            ),
                        )
                    )
        elif isinstance(temporal, EventuallyWithinExpression):
            triggers = [ev for n, ev in self._seen_events[:-1] if n == temporal.trigger_event]
            if ev_name == temporal.expected_event and triggers:
                t0 = triggers[0].occurred_at_utc
                if event.occurred_at_utc - t0 > timedelta(seconds=temporal.window_seconds):
                    self._violations.append(
                        self._span(
                            event,
                            (
                                f"{temporal.expected_event} arrived after "
                                f"{temporal.window_seconds}s SLA"
                            ),
                        )
                    )
        elif isinstance(temporal, AlwaysWithinExpression):
            cond_map = event.payload.get("conditions", {})
            cond_ok = (
                cond_map.get(temporal.condition_rule_id) if isinstance(cond_map, dict) else None
            )
            if cond_ok is None:
                cond_ok = event.payload.get("condition_satisfied")
            if cond_ok is False:
                self._violations.append(
                    self._span(
                        event,
                        f"ALWAYS_WITHIN condition {temporal.condition_rule_id} violated",
                    )
                )

    def _eval_verdict(self, *, finalized: bool) -> MonitorVerdict:
        if self._violations:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Temporal/sequence invariant violated.",
                reason_code="SEQUENCE_OR_TEMPORAL_VIOLATION",
                evidence_spans=self._violations,
            )

        if self._has_gap:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Turn sequence gap prevents conclusive temporal verification.",
                reason_code="SEQUENCE_GAP_INCONCLUSIVE",
            )

        temporal = self._rule.temporal
        seen_names = [n for n, _ in self._seen_events]

        if isinstance(temporal, EventuallyWithinExpression):
            triggers = [ev for n, ev in self._seen_events if n == temporal.trigger_event]
            expected = [ev for n, ev in self._seen_events if n == temporal.expected_event]
            if triggers and not expected:
                if finalized:
                    return build_monitor_verdict(
                        monitor_id=self.monitor_id,
                        rule_id=self.rule_id,
                        monitor_type=self.monitor_type,
                        verdict=Verdict.VIOLATED,
                        severity=self.severity,
                        is_mandatory=self.is_mandatory,
                        policy_id=self.policy_id,
                        policy_version=self.policy_version,
                        explanation=f"{temporal.expected_event} did not occur within window.",
                        reason_code="EVENTUALLY_WITHIN_EXPIRED",
                        evidence_spans=[
                            self._span(
                                triggers[0],
                                f"{temporal.trigger_event} missing {temporal.expected_event}",
                            )
                        ],
                    )
                return build_monitor_verdict(
                    monitor_id=self.monitor_id,
                    rule_id=self.rule_id,
                    monitor_type=self.monitor_type,
                    verdict=Verdict.PENDING,
                    severity=self.severity,
                    is_mandatory=self.is_mandatory,
                    policy_id=self.policy_id,
                    policy_version=self.policy_version,
                    explanation=f"Waiting for {temporal.expected_event}.",
                    reason_code="AWAITING_EXPECTED_EVENT",
                )

        if not finalized:
            if isinstance(temporal, (MustNotFollowExpression, AlwaysWithinExpression)):
                return build_monitor_verdict(
                    monitor_id=self.monitor_id,
                    rule_id=self.rule_id,
                    monitor_type=self.monitor_type,
                    verdict=Verdict.PENDING,
                    severity=self.severity,
                    is_mandatory=self.is_mandatory,
                    policy_id=self.policy_id,
                    policy_version=self.policy_version,
                    explanation="Stream still open; monitoring ongoing events.",
                    reason_code="TEMPORAL_WINDOW_OPEN",
                )
            target = (
                temporal.event_b
                if isinstance(temporal, PrecedesExpression)
                else self._rule.parameters.target_event
            )
            if target not in seen_names:
                return build_monitor_verdict(
                    monitor_id=self.monitor_id,
                    rule_id=self.rule_id,
                    monitor_type=self.monitor_type,
                    verdict=Verdict.PENDING,
                    severity=self.severity,
                    is_mandatory=self.is_mandatory,
                    policy_id=self.policy_id,
                    policy_version=self.policy_version,
                    explanation="Target milestone not yet observed.",
                    reason_code="AWAITING_TARGET_MILESTONE",
                )

        if not self._seen_events and finalized:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Empty event stream cannot satisfy sequence rule.",
                reason_code="MISSING_SEQUENCE_EVIDENCE",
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
            explanation="Sequence and temporal constraints satisfied.",
            reason_code="SEQUENCE_SATISFIED",
        )

    def snapshot(self) -> MonitorVerdict:
        return self._eval_verdict(finalized=False)

    def finalize(self) -> MonitorVerdict:
        return self._eval_verdict(finalized=True)


class ConversationFSMMonitor(Monitor):
    """Deterministic finite-state monitor for CONVERSATION_FSM rules."""

    def __init__(
        self,
        rule: ConversationFSMRule,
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
        self._transitions: dict[tuple[str, str], str] = {
            (t.from_state, t.event): t.to_state for t in rule.parameters.allowed_transitions
        }
        self._known_transition_events: set[str] = {
            t.event for t in rule.parameters.allowed_transitions
        }
        self._state = rule.parameters.initial_state
        self._violations: list[EvidenceSpan] = []
        self._has_gap = False
        self._last_turn_idx: int | None = None
        self._seen_any = False

    def initialize(self, context: dict[str, Any]) -> None:
        self._state = self._rule.parameters.initial_state
        self._violations = []
        self._has_gap = False
        self._last_turn_idx = None
        self._seen_any = False

    def on_event(self, event: MonitorEvent) -> None:
        self._seen_any = True
        if self._last_turn_idx is not None and event.turn_index > self._last_turn_idx + 1:
            self._has_gap = True
        self._last_turn_idx = max(self._last_turn_idx or 0, event.turn_index)

        action = str(
            event.payload.get("fsm_event") or event.payload.get("action") or event.event_type
        )
        if action in self._rule.parameters.prohibited_next_actions:
            self._violations.append(
                build_evidence_span(
                    event_id=event.event_id,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    redacted_excerpt=f"Prohibited action {action} in state {self._state}",
                    timestamp_utc=event.occurred_at_utc,
                )
            )
            return

        next_state = self._transitions.get((self._state, action))
        if next_state is not None:
            self._state = next_state
        elif action in self._known_transition_events:
            self._violations.append(
                build_evidence_span(
                    event_id=event.event_id,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    redacted_excerpt=f"Illegal transition {action} from state {self._state}",
                    timestamp_utc=event.occurred_at_utc,
                )
            )

    def _eval_verdict(self, *, finalized: bool) -> MonitorVerdict:
        if self._violations:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.VIOLATED,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="Conversation FSM prohibited action or illegal state transition.",
                reason_code="FSM_TRANSITION_VIOLATED",
                evidence_spans=self._violations,
            )
        if self._has_gap or (finalized and not self._seen_any):
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.INCONCLUSIVE,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation="FSM evaluation inconclusive due to missing/gapped events.",
                reason_code="FSM_EVIDENCE_INCOMPLETE",
            )
        if not finalized:
            return build_monitor_verdict(
                monitor_id=self.monitor_id,
                rule_id=self.rule_id,
                monitor_type=self.monitor_type,
                verdict=Verdict.PENDING,
                severity=self.severity,
                is_mandatory=self.is_mandatory,
                policy_id=self.policy_id,
                policy_version=self.policy_version,
                explanation=f"Conversation FSM in state {self._state}.",
                reason_code="FSM_IN_PROGRESS",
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
            explanation=f"Conversation FSM completed validly in state {self._state}.",
            reason_code="FSM_SATISFIED",
        )

    def snapshot(self) -> MonitorVerdict:
        return self._eval_verdict(finalized=False)

    def finalize(self) -> MonitorVerdict:
        return self._eval_verdict(finalized=True)
