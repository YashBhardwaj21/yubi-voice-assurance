"""Typed, immutable Policy AST models and Draft 2020-12 JSON Schema exporter."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from src.domain.enums import DomainVertical, GuardDirective, SeverityLevel


class PolicyASTModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_default=True,
    )


def _parse_utc_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError("timestamp must be valid ISO-8601") from exc
    else:
        raise ValueError("timestamp must be an ISO-8601 string or datetime")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must include a timezone offset")
    return parsed.astimezone(UTC)


UtcDateTime = Annotated[datetime, BeforeValidator(_parse_utc_datetime)]


def _parse_policy_decimal(value: object) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(
            "binary float/bool is forbidden for policy decimals; quote decimal YAML values"
        )
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (str, int)):
        try:
            result = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError("invalid base-10 decimal") from exc
    else:
        raise ValueError("policy decimal must be a quoted decimal string or integer")
    if not result.is_finite():
        raise ValueError("policy decimal must be finite")
    return result


PolicyDecimal = Annotated[Decimal, BeforeValidator(_parse_policy_decimal)]
NonNegativeDecimal = Annotated[PolicyDecimal, Field(ge=Decimal("0"))]
Probability = Annotated[PolicyDecimal, Field(ge=Decimal("0"), le=Decimal("1"))]
LocalTimeText = Annotated[str, StringConstraints(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")]
PackID = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{2,95}$")]
SemVer = Annotated[str, StringConstraints(pattern=r"^\d+\.\d+\.\d+$")]
RuleID = Annotated[str, StringConstraints(pattern=r"^[A-Z][A-Z0-9_]{2,95}$")]


class PolicyStatus(StrEnum):
    """Internal policy-artifact lifecycle metadata (not a wire API enum)."""

    DRAFT = "DRAFT"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    DEPRECATED = "DEPRECATED"
    REVOKED = "REVOKED"


class PolicyLayer(StrEnum):
    GLOBAL = "global"
    BASE = "base"
    WORKFLOW = "workflow"
    TENANT_OVERRIDE = "tenant_override"


class LegalConfirmationStatus(StrEnum):
    VERIFIED = "VERIFIED"
    VERIFY_WITH_LEGAL = "VERIFY_WITH_LEGAL"


class ExecutionPath(StrEnum):
    HOT = "HOT"
    WARM = "WARM"
    COLD = "COLD"
    HOT_AND_WARM = "HOT_AND_WARM"


class EvaluatorType(StrEnum):
    TIME_WINDOW = "TIME_WINDOW"
    SEQUENCE = "SEQUENCE"
    CONVERSATION_FSM = "CONVERSATION_FSM"
    NUMERIC_COMPARE = "NUMERIC_COMPARE"
    PII_DETECTION = "PII_DETECTION"
    TOOL_AUTHORIZATION = "TOOL_AUTHORIZATION"
    CLAIM_ACTION_MATCH = "CLAIM_ACTION_MATCH"
    OUTCOME_MATCH = "OUTCOME_MATCH"
    ACOUSTIC_QUALITY = "ACOUSTIC_QUALITY"
    SEMANTIC_MODEL = "SEMANTIC_MODEL"


class BoundaryMode(StrEnum):
    CALL_START = "CALL_START"
    ALL_TURNS = "ALL_TURNS"
    STRICT_CUTOFF = "STRICT_CUTOFF"


class SpeakerScope(StrEnum):
    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    BOTH = "BOTH"


class ThirdPartyPolicy(StrEnum):
    NO_DUES_DISCLOSURE = "NO_DUES_DISCLOSURE"
    VERIFIED_GUARANTOR_ONLY = "VERIFIED_GUARANTOR_ONLY"
    CONFIGURED_IDENTITY_SCOPE = "CONFIGURED_IDENTITY_SCOPE"


class ClaimType(StrEnum):
    EMI = "EMI"
    OVERDUE_BALANCE = "OVERDUE_BALANCE"
    WAIVER_AMOUNT = "WAIVER_AMOUNT"
    INTEREST_RATE_PA = "INTEREST_RATE_PA"
    YIELD_YTM = "YIELD_YTM"
    COUPON_RATE = "COUPON_RATE"
    MATURITY_DATE = "MATURITY_DATE"


class PeriodNormalization(StrEnum):
    NONE = "NONE"
    MONTHLY_TO_ANNUAL = "MONTHLY_TO_ANNUAL"
    ANNUAL_TO_MONTHLY = "ANNUAL_TO_MONTHLY"


class PIIEntityClass(StrEnum):
    PAN = "PAN"
    OTP_SPOKEN_OR_DIGITS = "OTP_SPOKEN_OR_DIGITS"
    BANK_ACCOUNT = "BANK_ACCOUNT"
    NATIONAL_ID_CONTEXTUAL = "NATIONAL_ID_CONTEXTUAL"
    PHONE = "PHONE"
    CARD_CVV = "CARD_CVV"
    EMAIL = "EMAIL"
    ADDRESS = "ADDRESS"
    CUSTOMER_IDENTIFIER = "CUSTOMER_IDENTIFIER"


class CommitmentType(StrEnum):
    PROMISE_TO_PAY = "PROMISE_TO_PAY"
    DND_OPT_OUT = "DND_OPT_OUT"
    WAIVER_GRANTED = "WAIVER_GRANTED"
    ORDER_PLACED = "ORDER_PLACED"
    MANDATE_INITIATED = "MANDATE_INITIATED"
    HUMAN_TRANSFER = "HUMAN_TRANSFER"
    PROFILE_UPDATED = "PROFILE_UPDATED"
    APPLICATION_STATUS_PROMISED = "APPLICATION_STATUS_PROMISED"


class DeadlineFrom(StrEnum):
    TOOL_ACCEPTED = "TOOL_ACCEPTED"
    CALL_COMPLETED = "CALL_COMPLETED"
    COMMITMENT_AT = "COMMITMENT_AT"


class TemporalScope(StrEnum):
    CALL_LIFETIME = "CALL_LIFETIME"
    ALL_TURNS = "ALL_TURNS"
    ALL_TOOL_CALLS = "ALL_TOOL_CALLS"
    ALL_OUTREACH_ATTEMPTS = "ALL_OUTREACH_ATTEMPTS"


class ExceptionOperator(StrEnum):
    EQ = "EQ"
    NE = "NE"
    IN = "IN"
    NOT_IN = "NOT_IN"
    EXISTS = "EXISTS"
    IS_TRUE = "IS_TRUE"
    IS_FALSE = "IS_FALSE"
    GTE = "GTE"
    LTE = "LTE"


class ExceptionCondition(PolicyASTModel):
    field_path: str
    operator: ExceptionOperator
    value: str | int | bool | tuple[str, ...] | None


class PolicyException(PolicyASTModel):
    exception_id: str
    condition: ExceptionCondition
    required_proof_field: str
    result_when_verified: Literal["SATISFIED"] = "SATISFIED"
    result_when_unverified: Literal["INCONCLUSIVE"] = "INCONCLUSIVE"
    source_ref: str


class PrecedesExpression(PolicyASTModel):
    operator: Literal["PRECEDES"]
    event_a: str
    event_b: str
    invalidation_events: tuple[str, ...] = ()


class MustNotFollowExpression(PolicyASTModel):
    operator: Literal["MUST_NOT_FOLLOW"]
    trigger_event: str
    prohibited_event: str
    until_state: str | None = None


class EventuallyWithinExpression(PolicyASTModel):
    operator: Literal["EVENTUALLY_WITHIN"]
    trigger_event: str
    expected_event: str
    window_seconds: int = Field(gt=0, le=2592000)


class AlwaysWithinExpression(PolicyASTModel):
    operator: Literal["ALWAYS_WITHIN"]
    condition_rule_id: RuleID
    scope: TemporalScope


TemporalExpression = Annotated[
    (
        PrecedesExpression
        | MustNotFollowExpression
        | EventuallyWithinExpression
        | AlwaysWithinExpression
    ),
    Field(discriminator="operator"),
]


class CallerIdentityConstraint(PolicyASTModel):
    call_purpose: Literal["SERVICE", "TRANSACTIONAL", "PROMOTIONAL"]
    caller_id_series: Literal["1600", "140", "1601"]
    eligible_entity_types: tuple[str, ...] = Field(min_length=1)
    assigned_number_reference_field: str = Field(min_length=1)
    require_registered_number_resource: bool = True
    require_a2p_predeclaration: bool = False
    a2p_declaration_reference_field: str | None = Field(default=None, min_length=1)
    declared_cli_range_reference_field: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_a2p_evidence_fields(self) -> CallerIdentityConstraint:
        if self.require_a2p_predeclaration and (
            not self.a2p_declaration_reference_field
            or not self.declared_cli_range_reference_field
        ):
            raise ValueError(
                "A2P pre-declaration requires declaration and declared CLI-range evidence fields"
            )
        if self.call_purpose == "PROMOTIONAL" and self.caller_id_series in {"1600", "1601"}:
            raise ValueError(
                "1600/1601 service-transactional series cannot be configured for promotion"
            )
        if self.call_purpose in {"SERVICE", "TRANSACTIONAL"} and self.caller_id_series == "140":
            raise ValueError("140 series cannot be configured for service/transactional calls")
        return self


class TimeWindowParameters(PolicyASTModel):
    timezone: str
    start_local: LocalTimeText
    end_local: LocalTimeText
    boundary_mode: BoundaryMode
    exception_consent_field: str | None = None
    allowed_weekdays: tuple[int, ...] = ()
    contact_event_types: tuple[str, ...] = ()
    call_identity: CallerIdentityConstraint | None = None


class SequenceParameters(PolicyASTModel):
    required_before: tuple[str, ...] = Field(min_length=1)
    target_event: str
    min_acoustic_confidence: Probability
    invalidation_events: tuple[str, ...] = ()
    scope: Literal["CALL", "TURN_STREAM"] = "CALL"
    complete_stream_required: bool = True


class FSMTransition(PolicyASTModel):
    from_state: str
    event: str
    to_state: str


class ConversationFSMParameters(PolicyASTModel):
    initial_state: str
    states: tuple[str, ...] = Field(min_length=1)
    allowed_transitions: tuple[FSMTransition, ...]
    prohibited_next_actions: tuple[str, ...]
    third_party_policy: ThirdPartyPolicy
    distress_triggers: tuple[str, ...] = ()
    sequence_gap_behavior: Literal["INCONCLUSIVE"] = "INCONCLUSIVE"
    terminal_states: tuple[str, ...] = ()


class NumericCompareParameters(PolicyASTModel):
    claim_type: ClaimType
    verified_value_field: str
    abs_tolerance: NonNegativeDecimal
    rel_tolerance_pct: NonNegativeDecimal
    period_normalization: PeriodNormalization = PeriodNormalization.NONE
    currency_field: str | None = None
    date_format: str | None = None
    materiality_floor: NonNegativeDecimal | None = None


class PIIDetectionParameters(PolicyASTModel):
    entity_classes: tuple[PIIEntityClass, ...] = Field(min_length=1)
    speaker_scope: SpeakerScope
    redact_before_persist: bool
    contextual_checks: tuple[str, ...] = ()
    checksum_heuristics: tuple[str, ...] = ()
    violation_modes: tuple[str, ...] = ()
    sensitive_request_detection: bool = False


class ToolAuthorizationParameters(PolicyASTModel):
    tool_name: str
    allowed_verticals: tuple[DomainVertical, ...] = Field(min_length=1)
    required_fsm_state: str
    directive_on_breach: GuardDirective
    max_amount_source: str | None = None
    max_waiver_pct: NonNegativeDecimal | None = None
    require_customer_consent_turn: bool = True
    token_ttl_seconds: int = Field(default=5, ge=1, le=300)
    allowed_agent_roles: tuple[str, ...] = ()

    @field_validator("directive_on_breach")
    @classmethod
    def reject_allow(cls, value: GuardDirective) -> GuardDirective:
        if value == GuardDirective.ALLOW:
            raise ValueError("directive_on_breach cannot be ALLOW")
        return value


class CommitmentToolMapping(PolicyASTModel):
    commitment_type: CommitmentType
    allowed_tool_names: tuple[str, ...] = Field(min_length=1)
    required_parameter_paths: tuple[str, ...] = ()


class ClaimActionMatchParameters(PolicyASTModel):
    commitment_types: tuple[CommitmentType, ...] = Field(min_length=1)
    tool_mapping: tuple[CommitmentToolMapping, ...] = Field(min_length=1)
    require_complete_tool_telemetry: bool = True
    require_sor_outcome: bool = False
    correlation_required: bool = True
    absence_result_when_stream_incomplete: Literal["INCONCLUSIVE"] = "INCONCLUSIVE"


class OutcomeMatchParameters(PolicyASTModel):
    expected_sor_system: Literal["CBS_LMS", "OMS_RTA", "CRM_CKYC"]
    expected_status: str
    material_fields: tuple[str, ...] = Field(min_length=1)
    sla_window_seconds: int = Field(gt=0, le=2592000)
    expected_outcome_type: str | None = None
    compare_decimal_fields: tuple[str, ...] = ()
    deadline_from: DeadlineFrom = DeadlineFrom.TOOL_ACCEPTED
    require_source_completeness: bool = True


class AcousticQualityParameters(PolicyASTModel):
    min_asr_confidence: Probability
    min_diarization_confidence: Probability
    max_overlap_ms: int | None = Field(default=None, ge=0)
    min_audio_snr_db: PolicyDecimal | None = None
    max_turn_latency_ms: int | None = Field(default=None, ge=0)
    max_silence_ms: int | None = Field(default=None, ge=0)
    invalidate_disclosure_on_barge_in: bool = True
    required_signals: tuple[str, ...] = ()


class SemanticModelParameters(PolicyASTModel):
    target_labels: tuple[
        Literal[
            "coercion",
            "intimidation",
            "harassment",
            "distress",
            "misleading_guarantee",
            "inappropriate_response",
            "prompt_injection_attempt",
            "hidden_context_exposure",
            "restricted_aml_information_disclosure",
        ],
        ...,
    ] = Field(min_length=1)
    speaker_scope: SpeakerScope
    conformal_alpha: Annotated[PolicyDecimal, Field(gt=Decimal("0"), lt=Decimal("1"))]
    min_diarization_confidence: Probability
    required_language_slices: tuple[str, ...] = ()
    min_asr_confidence: Probability | None = None
    model_id: str | None = None
    abstain_on_ood: bool = True


class PolicyRuleBase(PolicyASTModel):
    rule_id: RuleID
    enabled: bool
    mandatory_regulatory: bool
    execution_path: ExecutionPath
    severity: SeverityLevel
    guard_directive_on_violation: GuardDirective | None
    requires_evidence_types: tuple[str, ...]
    exceptions: tuple[PolicyException, ...]
    legal_confirmation_status: LegalConfirmationStatus
    temporal: TemporalExpression | None = None

    @model_validator(mode="after")
    def validate_guard_directive(self) -> PolicyRuleBase:
        if self.guard_directive_on_violation == GuardDirective.ALLOW:
            raise ValueError("ALLOW is not a violation directive")
        return self


class TimeWindowRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.TIME_WINDOW]
    parameters: TimeWindowParameters


class SequenceRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.SEQUENCE]
    parameters: SequenceParameters


class ConversationFSMRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.CONVERSATION_FSM]
    parameters: ConversationFSMParameters


class NumericCompareRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.NUMERIC_COMPARE]
    parameters: NumericCompareParameters


class PIIDetectionRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.PII_DETECTION]
    parameters: PIIDetectionParameters


class ToolAuthorizationRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.TOOL_AUTHORIZATION]
    parameters: ToolAuthorizationParameters


class ClaimActionMatchRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.CLAIM_ACTION_MATCH]
    parameters: ClaimActionMatchParameters


class OutcomeMatchRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.OUTCOME_MATCH]
    parameters: OutcomeMatchParameters


class AcousticQualityRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.ACOUSTIC_QUALITY]
    parameters: AcousticQualityParameters


class SemanticModelRule(PolicyRuleBase):
    evaluator: Literal[EvaluatorType.SEMANTIC_MODEL]
    parameters: SemanticModelParameters


PolicyRuleAST = Annotated[
    Union[  # noqa: UP007
        TimeWindowRule,
        SequenceRule,
        ConversationFSMRule,
        NumericCompareRule,
        PIIDetectionRule,
        ToolAuthorizationRule,
        ClaimActionMatchRule,
        OutcomeMatchRule,
        AcousticQualityRule,
        SemanticModelRule,
    ],
    Field(discriminator="evaluator"),
]


class Applicability(PolicyASTModel):
    jurisdiction: str
    entity_types: tuple[str, ...]
    regulatory_capacities: tuple[str, ...]
    vertical: DomainVertical | None
    workflow_ids: tuple[str, ...]
    product_types: tuple[str, ...]
    tenant_ids: tuple[str, ...]


class Provenance(PolicyASTModel):
    regulatory_ref_id: str | None
    citation_title: str
    source_url: str | None
    effective_note: str
    legal_confirmation_status: LegalConfirmationStatus
    approved_by: str | None
    approved_at_utc: UtcDateTime | None


class EffectivePeriod(PolicyASTModel):
    from_utc: UtcDateTime
    until_utc: UtcDateTime | None

    @model_validator(mode="after")
    def validate_interval(self) -> EffectivePeriod:
        if self.until_utc is not None and self.from_utc >= self.until_utc:
            raise ValueError("effective_period.from_utc must be before until_utc")
        return self


class PolicyPackAST(PolicyASTModel):
    schema_version: Literal["1.0"]
    pack_id: PackID
    version: SemVer
    status: PolicyStatus
    layer: PolicyLayer
    precedence_rank: int | None
    applicability: Applicability
    effective_period: EffectivePeriod
    provenance: Provenance
    rules: tuple[PolicyRuleAST, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_pack_lifecycle_and_scope(self) -> PolicyPackAST:
        approved_states = {
            PolicyStatus.APPROVED,
            PolicyStatus.ACTIVE,
            PolicyStatus.DEPRECATED,
            PolicyStatus.REVOKED,
        }
        if self.status in approved_states:
            if not self.provenance.approved_by or self.provenance.approved_at_utc is None:
                raise ValueError(
                    "approved lifecycle states require approved_by and approved_at_utc"
                )
        if self.status == PolicyStatus.ACTIVE:
            if self.provenance.legal_confirmation_status != LegalConfirmationStatus.VERIFIED:
                raise ValueError("an ACTIVE pack requires VERIFIED pack provenance")
            if any(
                rule.mandatory_regulatory
                and rule.legal_confirmation_status != LegalConfirmationStatus.VERIFIED
                for rule in self.rules
            ):
                raise ValueError(
                    "ACTIVE pack cannot contain unverified mandatory regulatory rules"
                )
            if any(not rule.enabled for rule in self.rules):
                raise ValueError("disabled rules are permitted only in DRAFT packs")
        if self.layer == PolicyLayer.GLOBAL and self.applicability.vertical is not None:
            raise ValueError("global packs must use applicability.vertical=null")
        if self.layer == PolicyLayer.TENANT_OVERRIDE and not self.applicability.tenant_ids:
            raise ValueError("tenant_override packs require at least one tenant_id")
        rule_ids = [r.rule_id for r in self.rules]
        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("rule_id values must be unique within a policy pack")
        return self


def export_policy_json_schema() -> dict[str, object]:
    """Return the exact Draft 2020-12 JSON Schema for policy.schema.json."""
    schema = PolicyPackAST.model_json_schema(mode="validation")
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema
