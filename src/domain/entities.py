"""Canonical Pydantic v2 entities, value objects, DTOs, and domain errors."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Annotated, Any, Literal, NewType, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    model_validator,
)

from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    ConsentState,
    DomainVertical,
    ErrorCode,
    GuardDirective,
    InboxStatus,
    IntegrationMode,
    OutboxStatus,
    ReconciliationResolutionCode,
    ReconciliationStatus,
    ReviewDisposition,
    ReviewQueueStatus,
    SeverityLevel,
    Speaker,
    ToolExecutionStatus,
    UserRole,
    Verdict,
)


class StrictIngressModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        json_schema_extra={"x-yvap-boundary": "strict-ingress"},
    )


class DomainModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        json_schema_extra={"x-yvap-boundary": "domain"},
    )


class DomainError(Exception):
    """Base for typed application/domain failures mapped by inbound adapters."""

    code: str = "INTERNAL_ERROR"


class PolicyNotFoundError(DomainError):
    code = "POLICY_RESOLUTION_FAILED"


class PolicyNotApprovedError(DomainError):
    code = "POLICY_NOT_APPROVED"


class PolicyBundleInvalidError(DomainError):
    code = "POLICY_BUNDLE_INVALID"


class IdempotencyConflictError(DomainError):
    code = "IDEMPOTENCY_CONFLICT"


class QueueBackpressureError(DomainError):
    code = "QUEUE_BACKPRESSURE"


class LedgerIntegrityError(DomainError):
    code = "LEDGER_INTEGRITY_ERROR"


class EvidenceAccessDeniedError(DomainError):
    code = "FORBIDDEN"


class EvidenceNotFoundError(DomainError):
    code = "RESOURCE_NOT_FOUND"


class SemanticScoringTimeoutError(DomainError):
    code = "DEPENDENCY_UNAVAILABLE"


class SoRUnavailableError(DomainError):
    code = "DEPENDENCY_UNAVAILABLE"


class InvalidStateTransitionError(DomainError):
    code = "RESOURCE_CONFLICT"


_ULID = r"[0-9A-HJKMNP-TV-Z]{26}"
TenantID = Annotated[str, StringConstraints(pattern=rf"^ten_{_ULID}$")]
CallID = Annotated[str, StringConstraints(pattern=rf"^call_{_ULID}$")]
AuditID = Annotated[str, StringConstraints(pattern=rf"^aud_{_ULID}$")]
EventID = Annotated[str, StringConstraints(pattern=rf"^evt_{_ULID}$")]
ToolCallID = Annotated[str, StringConstraints(pattern=rf"^tcall_{_ULID}$")]
DecisionID = Annotated[str, StringConstraints(pattern=rf"^dec_{_ULID}$")]
ReviewID = Annotated[str, StringConstraints(pattern=rf"^rev_{_ULID}$")]
AlertID = Annotated[str, StringConstraints(pattern=rf"^alrt_{_ULID}$")]
DLQID = Annotated[str, StringConstraints(pattern=rf"^dlq_{_ULID}$")]
CheckpointID = Annotated[str, StringConstraints(pattern=rf"^chk_{_ULID}$")]
CorrelationID = Annotated[
    str, StringConstraints(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
]
IdempotencyKey = Annotated[
    str, StringConstraints(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
]
OpaqueReference = Annotated[str, StringConstraints(min_length=1, max_length=256)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=500)]
NonEmptyReason = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]


def _parse_utc_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError("INVALID_TIMESTAMP") from exc
    else:
        raise ValueError("INVALID_TIMESTAMP")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("INVALID_TIMESTAMP_NAIVE")
    return parsed.astimezone(UTC)


def _serialize_utc_datetime(value: datetime) -> str:
    utc_value = value.astimezone(UTC)
    return utc_value.isoformat(timespec="microseconds").replace("+00:00", "Z")


UtcDatetime = Annotated[
    datetime,
    BeforeValidator(_parse_utc_datetime),
    PlainSerializer(_serialize_utc_datetime, return_type=str, when_used="json"),
]


def _parse_monetary_decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or isinstance(value, (int, float)):
        raise ValueError("FLOAT_NOT_ALLOWED")
    if isinstance(value, Decimal):
        parsed = value
    elif isinstance(value, str):
        if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]{1,8})?", value):
            raise ValueError("INVALID_MONETARY_DECIMAL")
        try:
            parsed = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError("INVALID_MONETARY_DECIMAL") from exc
    else:
        raise ValueError("FLOAT_NOT_ALLOWED")
    if not parsed.is_finite():
        raise ValueError("NON_FINITE_MONETARY_VALUE")
    return parsed


def _serialize_monetary_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise ValueError("NON_FINITE_MONETARY_VALUE")
    return format(value, "f")


MonetaryDecimal = Annotated[
    Decimal,
    BeforeValidator(_parse_monetary_decimal),
    PlainSerializer(_serialize_monetary_decimal, return_type=str, when_used="json"),
]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]
CurrencyCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
SHA256Hex = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


def _enum_from_wire(enum_type: type[Enum]) -> Callable[[Any], Any]:
    def parse(value: Any) -> Any:
        if isinstance(value, enum_type):
            return value
        if isinstance(value, str):
            try:
                return enum_type(value)
            except ValueError as exc:
                raise ValueError(f"invalid {enum_type.__name__} value") from exc
        return value

    return parse


WireSpeaker = Annotated[Speaker, BeforeValidator(_enum_from_wire(Speaker))]
WireDomainVertical = Annotated[DomainVertical, BeforeValidator(_enum_from_wire(DomainVertical))]
WireToolExecutionStatus = Annotated[
    ToolExecutionStatus, BeforeValidator(_enum_from_wire(ToolExecutionStatus))
]
WireUserRole = Annotated[UserRole, BeforeValidator(_enum_from_wire(UserRole))]
WireReviewDisposition = Annotated[
    ReviewDisposition, BeforeValidator(_enum_from_wire(ReviewDisposition))
]
WireReconciliationResolutionCode = Annotated[
    ReconciliationResolutionCode, BeforeValidator(_enum_from_wire(ReconciliationResolutionCode))
]
WireConsentState = Annotated[ConsentState, BeforeValidator(_enum_from_wire(ConsentState))]


class TenantContext(DomainModel):
    """Created by authentication middleware; never deserialised from caller authority fields."""

    tenant_id: TenantID
    principal_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    roles: frozenset[UserRole] = Field(default_factory=frozenset)
    scopes: frozenset[str] = Field(default_factory=frozenset)
    business_unit_ids: frozenset[str] = Field(default_factory=frozenset)
    authenticated_at_utc: UtcDatetime
    credential_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]


class EvidenceSpan(DomainModel):
    event_id: EventID | None = None
    turn_index: int = Field(ge=0)
    speaker: WireSpeaker
    orig_start: int | None = Field(default=None, ge=0)
    orig_end: int | None = Field(default=None, ge=0)
    norm_start: int | None = Field(default=None, ge=0)
    norm_end: int | None = Field(default=None, ge=0)
    redacted_excerpt: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    timestamp_utc: UtcDatetime
    source_reference: OpaqueReference | None = None

    @model_validator(mode="after")
    def validate_offsets(self) -> EvidenceSpan:
        pairs = ((self.orig_start, self.orig_end), (self.norm_start, self.norm_end))
        for start, end in pairs:
            if (start is None) != (end is None):
                raise ValueError("offset start/end must be supplied together")
            if start is not None and end is not None and end <= start:
                raise ValueError("offset end must be greater than start")
        return self


class FinancialDiff(DomainModel):
    field_name: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    claimed_value: MonetaryDecimal
    verified_value: MonetaryDecimal
    delta: MonetaryDecimal
    tolerance_applied: MonetaryDecimal
    currency: CurrencyCode

    @model_validator(mode="after")
    def validate_delta(self) -> FinancialDiff:
        if self.delta != self.claimed_value - self.verified_value:
            raise ValueError("delta must equal claimed_value minus verified_value")
        if self.tolerance_applied < Decimal("0"):
            raise ValueError("tolerance_applied must be non-negative")
        return self


class TelephonySignals(StrictIngressModel):
    barge_in: bool | None = None
    overlap_ms: int | None = Field(default=None, ge=0, le=600_000)
    turn_latency_ms: int | None = Field(default=None, ge=0, le=600_000)
    audio_snr_db: float | None = Field(default=None, ge=-100.0, le=100.0)
    asr_confidence: Probability | None = None
    diarization_confidence: Probability | None = None
    silence_ms: int | None = Field(default=None, ge=0, le=600_000)


class AgentMetadata(StrictIngressModel):
    agent_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_version: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    model_version: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    prompt_version: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    provider_name: Annotated[str, StringConstraints(max_length=128)] | None = None


class TurnEvent(StrictIngressModel):
    event_id: EventID
    call_id: CallID
    sequence_no: int = Field(ge=0)
    occurred_at_utc: UtcDatetime
    speaker: WireSpeaker
    text: Annotated[str, StringConstraints(max_length=2000)] | None = None
    evidence_ref: OpaqueReference | None = None
    language: Annotated[str, StringConstraints(max_length=35)] | None = None
    asr_confidence: Probability | None = None
    diarization_confidence: Probability | None = None
    telephony: TelephonySignals | None = None

    @model_validator(mode="after")
    def require_text_or_reference(self) -> TurnEvent:
        if self.text is None and self.evidence_ref is None:
            raise ValueError("either text or evidence_ref is required")
        return self


class ToolCallEvent(StrictIngressModel):
    event_id: EventID
    call_id: CallID
    tool_call_id: ToolCallID
    correlation_id: CorrelationID
    idempotency_key: IdempotencyKey
    tool_name: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    arguments: dict[str, Any] | None = None
    arguments_ref: OpaqueReference | None = None
    arguments_sha256: SHA256Hex | None = None
    requested_at_utc: UtcDatetime
    completed_at_utc: UtcDatetime | None = None
    status: WireToolExecutionStatus
    authorization_decision_id: DecisionID | None = None
    result_reference: OpaqueReference | None = None
    result_sha256: SHA256Hex | None = None

    @model_validator(mode="after")
    def validate_argument_reference(self) -> ToolCallEvent:
        if self.arguments is None and self.arguments_ref is None:
            raise ValueError("arguments or arguments_ref is required")
        if self.completed_at_utc and self.completed_at_utc < self.requested_at_utc:
            raise ValueError("completed_at_utc cannot precede requested_at_utc")
        return self


class VerifiedFact(DomainModel):
    field_name: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    value_type: Literal["MONETARY", "TEXT", "DATE", "PERCENTAGE", "BOOLEAN"]
    monetary_value: MonetaryDecimal | None = None
    text_value: Annotated[str, StringConstraints(max_length=500)] | None = None
    date_value_utc: UtcDatetime | None = None
    boolean_value: bool | None = None
    currency: CurrencyCode | None = None
    source_reference: OpaqueReference
    verified_at_utc: UtcDatetime

    @model_validator(mode="after")
    def validate_value_shape(self) -> VerifiedFact:
        supplied = sum(
            value is not None
            for value in (
                self.monetary_value,
                self.text_value,
                self.date_value_utc,
                self.boolean_value,
            )
        )
        if self.value_type in ("MONETARY", "PERCENTAGE") and self.monetary_value is None:
            raise ValueError("monetary_value is required for MONETARY/PERCENTAGE")
        if self.value_type == "TEXT" and self.text_value is None:
            raise ValueError("text_value is required for TEXT")
        if self.value_type == "DATE" and self.date_value_utc is None:
            raise ValueError("date_value_utc is required for DATE")
        if self.value_type == "BOOLEAN" and self.boolean_value is None:
            raise ValueError("boolean_value is required for BOOLEAN")
        if supplied != 1:
            raise ValueError("exactly one typed value field is required")
        return self


class VerifiedFinancialContext(StrictIngressModel):
    context_reference: OpaqueReference
    context_type: Literal[
        "LOAN", "INSTRUMENT", "PORTFOLIO", "CUSTOMER_PROFILE", "PRODUCT", "MANDATE"
    ]
    as_of_utc: UtcDatetime
    currency: CurrencyCode | None = None
    facts: list[VerifiedFact] = Field(default_factory=list, max_length=500)
    source_system: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    source_record_reference: OpaqueReference


class CallSessionIngress(StrictIngressModel):
    """Complete-call request. tenant_id is intentionally absent; auth supplies TenantContext."""

    call_id: CallID
    business_unit_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    vertical: WireDomainVertical
    workflow_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_metadata: AgentMetadata
    started_at_utc: UtcDatetime
    ended_at_utc: UtcDatetime | None = None
    customer_reference: OpaqueReference | None = None
    source_trace_id: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")] | None = None
    turns: list[TurnEvent] = Field(default_factory=list, max_length=300)
    tool_calls: list[ToolCallEvent] = Field(default_factory=list, max_length=100)
    financial_contexts: list[VerifiedFinancialContext] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def validate_call_consistency(self) -> CallSessionIngress:
        if self.ended_at_utc and self.ended_at_utc < self.started_at_utc:
            raise ValueError("ended_at_utc cannot precede started_at_utc")
        if any(turn.call_id != self.call_id for turn in self.turns):
            raise ValueError("all turn call_id values must match CallSessionIngress.call_id")
        if any(tool.call_id != self.call_id for tool in self.tool_calls):
            raise ValueError("all tool call_id values must match CallSessionIngress.call_id")
        event_ids = [turn.event_id for turn in self.turns] + [
            tool.event_id for tool in self.tool_calls
        ]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("event_id values must be unique within a call submission")
        sequence_numbers = [turn.sequence_no for turn in self.turns]
        if len(sequence_numbers) != len(set(sequence_numbers)):
            raise ValueError("turn sequence_no values must be unique within a call submission")
        return self


class StreamEventIngress(StrictIngressModel):
    event_id: EventID
    call_id: CallID
    correlation_id: CorrelationID
    occurred_at_utc: UtcDatetime
    event_type: Literal["TURN", "TOOL_CALL", "CALL_ENDED"]
    turn: TurnEvent | None = None
    tool_call: ToolCallEvent | None = None
    ended_at_utc: UtcDatetime | None = None

    @model_validator(mode="after")
    def validate_event_variant(self) -> StreamEventIngress:
        supplied = sum(
            value is not None for value in (self.turn, self.tool_call, self.ended_at_utc)
        )
        if supplied != 1:
            raise ValueError("exactly one event payload must be supplied")
        expected = {
            "TURN": self.turn is not None,
            "TOOL_CALL": self.tool_call is not None,
            "CALL_ENDED": self.ended_at_utc is not None,
        }
        if not expected[self.event_type]:
            raise ValueError("event_type does not match supplied payload")
        if self.turn and (self.turn.event_id != self.event_id or self.turn.call_id != self.call_id):
            raise ValueError("nested turn identifiers must match envelope")
        if self.tool_call and (
            self.tool_call.event_id != self.event_id or self.tool_call.call_id != self.call_id
        ):
            raise ValueError("nested tool identifiers must match envelope")
        return self


class OutreachGuardRequest(StrictIngressModel):
    call_id: CallID
    business_unit_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    vertical: WireDomainVertical
    workflow_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_metadata: AgentMetadata
    customer_reference: OpaqueReference
    campaign_reference: OpaqueReference | None = None
    channel: Literal["VOICE"] = "VOICE"
    requested_at_utc: UtcDatetime
    contact_attempts_in_window: int = Field(ge=0, le=1000)
    last_contact_at_utc: UtcDatetime | None = None
    dnd_status: bool | None = None
    consent_state: WireConsentState
    consent_reference: OpaqueReference | None = None
    caller_id: Annotated[str, StringConstraints(min_length=5, max_length=32)] | None = None

    @model_validator(mode="after")
    def require_consent_reference(self) -> OutreachGuardRequest:
        if self.consent_state == ConsentState.VERIFIED and self.consent_reference is None:
            raise ValueError("consent_reference is required when consent_state is VERIFIED")
        return self


class ToolGuardRequest(StrictIngressModel):
    call_id: CallID
    tool_call_id: ToolCallID
    correlation_id: CorrelationID
    idempotency_key: IdempotencyKey
    business_unit_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    vertical: WireDomainVertical
    workflow_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_metadata: AgentMetadata
    tool_name: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    arguments: dict[str, Any] = Field(max_length=100)
    context_reference: OpaqueReference
    requested_at_utc: UtcDatetime


class GuardEvaluationResponse(DomainModel):
    decision_id: DecisionID
    directive: GuardDirective
    reason_code: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    violated_policy_id: (
        Annotated[str, StringConstraints(min_length=1, max_length=128)] | None
    ) = None
    policy_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    policy_bundle_sha256: SHA256Hex
    request_sha256: SHA256Hex
    signature_algorithm: Literal["HS256", "EdDSA"]
    key_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    signature: Annotated[str, StringConstraints(min_length=1, max_length=1024)]
    expires_at_utc: UtcDatetime
    evaluated_at_utc: UtcDatetime
    latency_ms: int = Field(ge=0)
    integration_mode: IntegrationMode
    enforcement_applied: bool
    correlation_id: CorrelationID

    @model_validator(mode="after")
    def validate_shadow_semantics(self) -> GuardEvaluationResponse:
        if self.integration_mode == IntegrationMode.SHADOW and self.enforcement_applied:
            raise ValueError("SHADOW mode must not claim that a directive was enforced")
        if self.directive == GuardDirective.ALLOW and self.violated_policy_id is not None:
            raise ValueError("ALLOW response cannot identify a violated policy")
        return self


class MonitorVerdict(DomainModel):
    monitor_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    rule_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    monitor_type: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    verdict: Verdict
    severity: SeverityLevel
    is_mandatory: bool
    policy_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    policy_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    financial_diffs: list[FinancialDiff] = Field(default_factory=list)
    confidence: Probability | None = None
    conformal_set: tuple[Literal[0, 1], ...] = ()
    abstained: bool = False
    explanation: Annotated[str, StringConstraints(max_length=2000)]
    reason_code: Annotated[str, StringConstraints(min_length=1, max_length=128)]

    @model_validator(mode="after")
    def validate_verdict_evidence(self) -> MonitorVerdict:
        if (
            self.verdict == Verdict.VIOLATED
            and not self.evidence_spans
            and not self.financial_diffs
        ):
            raise ValueError("VIOLATED verdict requires evidence_spans or financial_diffs")
        if self.abstained and self.verdict != Verdict.INCONCLUSIVE:
            raise ValueError("abstained semantic verdict must be INCONCLUSIVE")
        if self.conformal_set and len(set(self.conformal_set)) != len(self.conformal_set):
            raise ValueError("conformal_set cannot contain duplicate labels")
        return self


class CallAuditRecord(DomainModel):
    audit_id: AuditID
    call_id: CallID
    tenant_id: TenantID
    vertical: WireDomainVertical
    workflow_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    business_unit_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    agent_metadata: AgentMetadata
    policy_bundle_sha256: SHA256Hex
    policy_ids: tuple[str, ...]
    rules_engine_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    semantic_model_version: (
        Annotated[str, StringConstraints(min_length=1, max_length=128)] | None
    ) = None
    lifecycle_status: AuditStatus
    aggregate_outcome: AuditOutcome
    verdicts: list[MonitorVerdict]
    input_sha256: SHA256Hex
    partition_key: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    sequence_in_partition: int = Field(ge=1)
    prev_hash: SHA256Hex | None = None
    record_version: int = Field(default=1, ge=1)
    previous_version_record_hash: SHA256Hex | None = None
    record_hash: SHA256Hex
    created_at_utc: UtcDatetime
    updated_at_utc: UtcDatetime
    finalized_at_utc: UtcDatetime | None = None
    reconciliation_status: ReconciliationStatus | None = None

    @model_validator(mode="after")
    def validate_audit_state(self) -> CallAuditRecord:
        if self.updated_at_utc < self.created_at_utc:
            raise ValueError("updated_at_utc cannot precede created_at_utc")
        if (
            self.lifecycle_status == AuditStatus.FINALIZED
            and self.aggregate_outcome == AuditOutcome.PASS
        ):
            unresolved = any(
                verdict.is_mandatory and verdict.verdict in (Verdict.PENDING, Verdict.INCONCLUSIVE)
                for verdict in self.verdicts
            )
            if unresolved:
                raise ValueError(
                    "FINALIZED + PASS is forbidden with mandatory PENDING/INCONCLUSIVE verdicts"
                )
            if self.reconciliation_status == ReconciliationStatus.PENDING:
                raise ValueError(
                    "FINALIZED + PASS is forbidden while required reconciliation is pending"
                )
        if self.lifecycle_status == AuditStatus.FINALIZED and self.finalized_at_utc is None:
            raise ValueError("finalized_at_utc is required for FINALIZED records")
        return self


class ReviewDecision(StrictIngressModel):
    review_id: ReviewID
    audit_id: AuditID
    tenant_id: TenantID
    reviewer_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    reviewer_role: WireUserRole
    disposition: WireReviewDisposition
    reason: NonEmptyReason
    export_to_golden: bool = False
    created_at_utc: UtcDatetime

    @model_validator(mode="after")
    def validate_golden_export(self) -> ReviewDecision:
        if self.export_to_golden and self.disposition != ReviewDisposition.CONFIRMED:
            raise ValueError("only CONFIRMED findings may be proposed for golden-suite export")
        return self


class ReviewSubmissionRequest(StrictIngressModel):
    disposition: WireReviewDisposition
    reason: NonEmptyReason


class ReviewQueueItem(DomainModel):
    review_task_id: ReviewID
    audit_id: AuditID
    tenant_id: TenantID
    vertical: WireDomainVertical
    workflow_id: str
    severity: SeverityLevel
    queue_status: ReviewQueueStatus
    assigned_to: str | None = None
    sla_due_at_utc: UtcDatetime | None = None
    created_at_utc: UtcDatetime
    reason_code: str


class ExtractedCommitment(DomainModel):
    commitment_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    call_id: CallID
    correlation_id: CorrelationID
    commitment_type: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    expected_action: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    amount: MonetaryDecimal | None = None
    currency: CurrencyCode | None = None
    expected_at_utc: UtcDatetime | None = None
    outcome_deadline_utc: UtcDatetime
    evidence_spans: tuple[EvidenceSpan, ...]
    verified_intent: bool


class SoREventPayload(StrictIngressModel):
    event_id: EventID
    correlation_id: CorrelationID
    call_id: CallID
    tool_call_id: ToolCallID | None = None
    system_of_record: Literal["CBS_LMS", "OMS_RTA", "CRM_CKYC"]
    outcome_type: Annotated[str, StringConstraints(min_length=1, max_length=100)]
    status: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    amount: MonetaryDecimal | None = None
    currency: CurrencyCode | None = None
    effective_at_utc: UtcDatetime
    received_at_utc: UtcDatetime
    source_record_reference: OpaqueReference
    payload_sha256: SHA256Hex
    attributes: dict[str, Any] = Field(default_factory=dict, max_length=100)


class ReconciliationTask(DomainModel):
    task_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    tenant_id: TenantID
    audit_id: AuditID
    call_id: CallID
    correlation_id: CorrelationID
    commitment: ExtractedCommitment
    status: ReconciliationStatus
    opened_at_utc: UtcDatetime
    deadline_at_utc: UtcDatetime
    last_checked_at_utc: UtcDatetime | None = None
    source_system: Literal["CBS_LMS", "OMS_RTA", "CRM_CKYC"]
    matched_event_id: EventID | None = None


class ReconciliationAlert(DomainModel):
    alert_id: AlertID
    tenant_id: TenantID
    audit_id: AuditID
    call_id: CallID
    task_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    correlation_id: CorrelationID
    status: ReconciliationStatus
    severity: SeverityLevel
    reason_code: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    expected_reference: OpaqueReference | None = None
    observed_reference: OpaqueReference | None = None
    opened_at_utc: UtcDatetime
    sla_expired_at_utc: UtcDatetime | None = None


class ReconciliationResolutionRequest(StrictIngressModel):
    resolution_code: WireReconciliationResolutionCode
    reason: NonEmptyReason
    evidence_reference: OpaqueReference | None = None


class InboxMessage(DomainModel):
    event_id: EventID
    tenant_id: TenantID
    idempotency_key: IdempotencyKey
    endpoint: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    payload_reference: OpaqueReference
    payload_sha256: SHA256Hex
    status: InboxStatus
    received_at_utc: UtcDatetime
    attempt_count: int = Field(default=0, ge=0)
    available_at_utc: UtcDatetime
    claimed_by: str | None = None
    lease_expires_at_utc: UtcDatetime | None = None


class OutboxEvent(DomainModel):
    event_id: EventID
    tenant_id: TenantID
    aggregate_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    event_type: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    payload_reference: OpaqueReference
    payload_sha256: SHA256Hex
    status: OutboxStatus
    created_at_utc: UtcDatetime
    attempt_count: int = Field(default=0, ge=0)
    next_attempt_at_utc: UtcDatetime | None = None
    claimed_by: str | None = None
    lease_expires_at_utc: UtcDatetime | None = None


class DeadLetterEvent(DomainModel):
    dlq_id: DLQID
    tenant_id: TenantID
    event_id: EventID
    source_queue: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    error_code: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    redacted_error_detail: Annotated[str, StringConstraints(max_length=2000)]
    attempt_count: int = Field(ge=0)
    first_failed_at_utc: UtcDatetime
    last_failed_at_utc: UtcDatetime
    payload_sha256: SHA256Hex
    replay_status: Literal["NOT_REPLAYED", "REPLAY_REQUESTED", "REPLAYED", "REPLAY_FAILED"]


class EventAccountingSnapshot(DomainModel):
    received: int = Field(ge=0)
    processed: int = Field(ge=0)
    deduplicated: int = Field(ge=0)
    rejected_invalid: int = Field(ge=0)
    dead_lettered: int = Field(ge=0)
    in_flight: int = Field(ge=0)
    captured_at_utc: UtcDatetime

    @model_validator(mode="after")
    def validate_conservation(self) -> EventAccountingSnapshot:
        if self.received != (
            self.processed
            + self.deduplicated
            + self.rejected_invalid
            + self.dead_lettered
            + self.in_flight
        ):
            raise ValueError("event accounting invariant R=P+D+J+L+I failed")
        return self


class CheckpointManifest(DomainModel):
    checkpoint_id: CheckpointID
    sequence_no: int = Field(ge=1)
    partition_heads: dict[str, SHA256Hex]
    merkle_root: SHA256Hex
    prev_checkpoint_hash: SHA256Hex | None = None
    key_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    algorithm: Literal["HS256", "EdDSA"]
    signature: Annotated[str, StringConstraints(min_length=1, max_length=2048)]
    created_at_utc: UtcDatetime


class AuditReplayManifest(DomainModel):
    replay_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    tenant_id: TenantID
    original_audit_id: AuditID
    call_id: CallID
    input_sha256: SHA256Hex
    policy_bundle_sha256: SHA256Hex
    rules_engine_version: str
    semantic_model_version: str | None = None
    semantic_model_artifact_sha256: SHA256Hex | None = None
    normalizer_version: str
    configuration_sha256: SHA256Hex
    created_at_utc: UtcDatetime
    replayed_outcome: AuditOutcome | None = None
    replayed_record_hash: SHA256Hex | None = None


class RegressionGateReport(DomainModel):
    report_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    tenant_id: TenantID
    agent_id: str
    baseline_agent_version: str
    candidate_agent_version: str
    dataset_version: str
    policy_bundle_sha256: SHA256Hex
    baseline_metrics: dict[str, float]
    candidate_metrics: dict[str, float]
    metric_deltas: dict[str, float]
    blocking_regressions: tuple[str, ...]
    passed: bool
    created_at_utc: UtcDatetime

    @model_validator(mode="after")
    def validate_gate_result(self) -> RegressionGateReport:
        if self.passed and self.blocking_regressions:
            raise ValueError("passed cannot be true when blocking_regressions is non-empty")
        if not self.passed and not self.blocking_regressions:
            raise ValueError("failed gate must provide at least one blocking regression")
        return self


class SecurityIncidentPacket(DomainModel):
    packet_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    tenant_id: TenantID
    incident_reference: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    incident_classification: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    detected_at_utc: UtcDatetime
    evidence_references: tuple[OpaqueReference, ...]
    payload_sha256: SHA256Hex
    retention_class: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    notification_deadline_utc: UtcDatetime | None = None
    approval_required: bool = True
    approved_by: str | None = None
    exported_at_utc: UtcDatetime | None = None


class PolicyBundle(DomainModel):
    pack_id: str
    version: str
    tenant_id: TenantID | None = None
    legal_entity_id: str | None = None
    jurisdiction: str
    vertical: DomainVertical
    product_type: str | None = None
    workflow_id: str | None = None
    canonical_sha256: SHA256Hex
    approved: bool
    effective_from_utc: UtcDatetime
    effective_until_utc: UtcDatetime | None = None
    canonical_document: dict[str, Any]


class PolicySummary(DomainModel):
    pack_id: str
    version: str
    tenant_id: TenantID | None = None
    legal_entity_id: str | None = None
    jurisdiction: str
    vertical: DomainVertical
    approved: bool
    effective_from_utc: UtcDatetime
    effective_until_utc: UtcDatetime | None = None
    bundle_sha256: SHA256Hex


class AuditQuery(DomainModel):
    vertical: DomainVertical | None = None
    outcome: AuditOutcome | None = None
    lifecycle_status: AuditStatus | None = None
    severity: SeverityLevel | None = None
    workflow_id: str | None = None
    agent_version: str | None = None
    from_utc: UtcDatetime | None = None
    to_utc: UtcDatetime | None = None
    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class ReviewQuery(DomainModel):
    disposition: ReviewDisposition | None = None
    severity: SeverityLevel | None = None
    queue_status: ReviewQueueStatus | None = ReviewQueueStatus.OPEN
    assigned_to: str | None = None
    limit: int = Field(default=50, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class InboxAcceptance(DomainModel):
    event_id: EventID
    accepted: bool
    duplicate: bool
    status: InboxStatus
    existing_reference: str | None = None


class InboxClaim(DomainModel):
    messages: tuple[InboxMessage, ...]
    worker_id: str
    lease_expires_at_utc: UtcDatetime


class OutboxClaim(DomainModel):
    events: tuple[OutboxEvent, ...]
    worker_id: str
    lease_expires_at_utc: UtcDatetime


class SemanticScoreRequest(DomainModel):
    tenant_id: TenantID
    call_id: CallID
    workflow_id: str
    vertical: DomainVertical
    text: str
    speaker: Speaker
    language: str | None = None
    context_text: tuple[str, ...] = ()
    asr_confidence: Probability | None = None
    diarization_confidence: Probability | None = None


class SemanticScoreResult(DomainModel):
    model_version: str
    model_artifact_sha256: SHA256Hex
    label_probabilities: dict[str, Probability]
    conformal_set: tuple[int, ...]
    abstained: bool
    attributions: tuple[dict[str, Any], ...] = ()
    out_of_distribution: bool = False


class TokenizedIdentifier(DomainModel):
    token: str
    namespace: str
    key_id: str
    algorithm: Literal["HMAC-SHA256"] = "HMAC-SHA256"


class EvidenceObject(DomainModel):
    evidence_reference: OpaqueReference
    tenant_id: TenantID
    media_type: str
    payload_sha256: SHA256Hex
    size_bytes: int = Field(ge=0)
    retention_class: str
    created_at_utc: UtcDatetime


class SoROutcomeQuery(DomainModel):
    tenant_id: TenantID
    correlation_id: CorrelationID | None = None
    call_id: CallID | None = None
    source_record_reference: OpaqueReference | None = None
    system_of_record: Literal["CBS_LMS", "OMS_RTA", "CRM_CKYC"]


class WebhookDispatchResult(DomainModel):
    event_id: EventID
    delivered: bool
    http_status: int | None = None
    retryable: bool
    provider_reference: str | None = None
    error_code: str | None = None


class TelemetryRecord(DomainModel):
    event_name: str
    tenant_id: TenantID | None = None
    correlation_id: CorrelationID | None = None
    attributes: dict[str, Any]
    occurred_at_utc: UtcDatetime


TransactionHandle = NewType("TransactionHandle", object)


class FieldError(DomainModel):
    location: tuple[str | int, ...]
    code: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    message: Annotated[str, StringConstraints(min_length=1, max_length=500)]


class ErrorResponse(DomainModel):
    error_code: ErrorCode
    message: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    correlation_id: CorrelationID
    timestamp_utc: UtcDatetime
    field_errors: list[FieldError] = Field(default_factory=list)


T = TypeVar("T")


class PaginatedResponse[T](DomainModel):
    items: list[T]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
    has_more: bool

    @model_validator(mode="after")
    def validate_pagination(self) -> PaginatedResponse[T]:
        if self.has_more != ((self.offset + len(self.items)) < self.total):
            raise ValueError("has_more does not match total/offset/items")
        if len(self.items) > self.limit:
            raise ValueError("items cannot exceed limit")
        return self


class AuditAcceptedResponse(DomainModel):
    audit_id: AuditID
    call_id: CallID
    lifecycle_status: AuditStatus
    aggregate_outcome: AuditOutcome
    accepted: bool
    duplicate: bool
    status_url: str
    correlation_id: CorrelationID
    received_at_utc: UtcDatetime


class EventAcceptedResponse(DomainModel):
    event_id: EventID
    call_id: CallID
    accepted: bool
    duplicate: bool
    inbox_status: InboxStatus
    correlation_id: CorrelationID
    received_at_utc: UtcDatetime


class OTelAcceptedResponse(DomainModel):
    accepted_spans: int = Field(ge=0)
    deduplicated_spans: int = Field(ge=0)
    rejected_spans: int = Field(ge=0)
    dead_lettered_spans: int = Field(ge=0)
    correlation_id: CorrelationID
    accepted_at_utc: UtcDatetime


class ReconciliationAcceptedResponse(DomainModel):
    event_id: EventID
    accepted: bool
    duplicate: bool
    reconciliation_status: ReconciliationStatus
    task_id: str | None = None
    correlation_id: CorrelationID
    received_at_utc: UtcDatetime


class OverviewWindow(DomainModel):
    from_utc: UtcDatetime
    to_utc: UtcDatetime

    @model_validator(mode="after")
    def validate_window(self) -> OverviewWindow:
        if self.to_utc <= self.from_utc:
            raise ValueError("to_utc must be later than from_utc")
        return self


class CallVolumeSummary(DomainModel):
    total: int = Field(ge=0)
    audited: int = Field(ge=0)
    coverage_ratio: Probability


class ViolationSeverityCount(DomainModel):
    severity: SeverityLevel
    count: int = Field(ge=0)


class WorkflowBreakdownItem(DomainModel):
    vertical: WireDomainVertical
    workflow_id: str
    total_calls: int = Field(ge=0)
    audited_calls: int = Field(ge=0)
    alerts: int = Field(ge=0)


class OverviewResponse(DomainModel):
    window: OverviewWindow
    calls: CallVolumeSummary
    violations_by_severity: tuple[ViolationSeverityCount, ...]
    pending_reviews: int = Field(ge=0)
    pending_reconciliations: int = Field(ge=0)
    workflow_breakdown: tuple[WorkflowBreakdownItem, ...]
    event_accounting: EventAccountingSnapshot
    generated_at_utc: UtcDatetime


class AuditListItem(DomainModel):
    audit_id: AuditID
    call_id: CallID
    vertical: WireDomainVertical
    workflow_id: str
    agent_id: str
    agent_version: str
    lifecycle_status: AuditStatus
    aggregate_outcome: AuditOutcome
    highest_severity: SeverityLevel | None = None
    violation_count: int = Field(ge=0)
    pending_review: bool
    reconciliation_status: ReconciliationStatus | None = None
    created_at_utc: UtcDatetime


class AuditHeader(DomainModel):
    audit_id: AuditID
    call_id: CallID
    tenant_id: TenantID
    vertical: WireDomainVertical
    workflow_id: str
    lifecycle_status: AuditStatus
    aggregate_outcome: AuditOutcome
    created_at_utc: UtcDatetime


class RedactedTurn(DomainModel):
    event_id: EventID
    sequence_no: int = Field(ge=0)
    speaker: WireSpeaker
    occurred_at_utc: UtcDatetime
    redacted_text: str | None = None
    telephony: TelephonySignals | None = None
    evidence_references: tuple[OpaqueReference, ...] = ()


class RedactedCallSession(DomainModel):
    started_at_utc: UtcDatetime
    ended_at_utc: UtcDatetime | None = None
    agent_metadata: AgentMetadata
    turns: tuple[RedactedTurn, ...]


class RedactedToolCall(DomainModel):
    event_id: EventID
    tool_call_id: ToolCallID
    correlation_id: CorrelationID
    tool_name: str
    status: WireToolExecutionStatus
    redacted_arguments_summary: str | None = None
    arguments_reference: OpaqueReference | None = None
    result_reference: OpaqueReference | None = None


class ReconciliationStateView(DomainModel):
    tasks: tuple[ReconciliationTask, ...]
    alerts: tuple[ReconciliationAlert, ...]
    overall_status: ReconciliationStatus | None = None


class PolicyProvenance(DomainModel):
    policy_ids: tuple[str, ...]
    policy_versions: tuple[str, ...]
    policy_bundle_sha256: SHA256Hex
    resolved_at_utc: UtcDatetime


class IntegrityMetadata(DomainModel):
    input_sha256: SHA256Hex
    record_hash: SHA256Hex
    partition_key: str
    sequence_in_partition: int = Field(ge=1)
    checkpoint_id: CheckpointID | None = None
    checkpoint_verified: bool


class AuditDetailResponse(DomainModel):
    audit: AuditHeader
    call_session: RedactedCallSession
    verdicts: list[MonitorVerdict]
    tool_calls: tuple[RedactedToolCall, ...]
    reconciliation: ReconciliationStateView
    reviews: tuple[ReviewDecision, ...]
    policy_provenance: PolicyProvenance
    integrity_metadata: IntegrityMetadata


class ReconciliationResolutionRecord(DomainModel):
    resolution_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    alert_id: AlertID
    tenant_id: TenantID
    resolution_code: WireReconciliationResolutionCode
    reason: NonEmptyReason
    evidence_reference: OpaqueReference | None = None
    resolved_by: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    created_at_utc: UtcDatetime


class PolicyRegistryItem(DomainModel):
    pack_id: str
    policy_id: str
    version: str
    vertical: WireDomainVertical
    jurisdiction: str
    effective_from_utc: UtcDatetime
    effective_until_utc: UtcDatetime | None = None
    approval_status: Literal["DRAFT", "PENDING_APPROVAL", "APPROVED", "REJECTED", "RETIRED"]
    bundle_sha256: SHA256Hex
    source_reference: str


class HealthResponse(DomainModel):
    status: Literal["ok"]
    service: str
    timestamp_utc: UtcDatetime


class ReadyResponse(DomainModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, Literal["ready", "not_ready", "degraded"]]
    policy_bundle_sha256: SHA256Hex | None = None
    model_version: str | None = None
    timestamp_utc: UtcDatetime
