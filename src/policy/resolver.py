"""Deterministic multi-dimensional policy resolver."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import Field

from src.domain.entities import PolicyBundleInvalidError, PolicyNotFoundError
from src.domain.enums import DomainVertical, GuardDirective, SeverityLevel
from src.policy.ast import (
    PolicyASTModel,
    PolicyLayer,
    PolicyPackAST,
    PolicyRuleAST,
    PolicyStatus,
    TimeWindowRule,
    UtcDateTime,
)

_LAYER_ORDER: dict[PolicyLayer, int] = {
    PolicyLayer.GLOBAL: 0,
    PolicyLayer.BASE: 1,
    PolicyLayer.WORKFLOW: 2,
    PolicyLayer.TENANT_OVERRIDE: 3,
}

_SEVERITY_RANK: dict[SeverityLevel, int] = {
    SeverityLevel.CRITICAL: 4,
    SeverityLevel.HIGH: 3,
    SeverityLevel.MEDIUM: 2,
    SeverityLevel.LOW: 1,
    SeverityLevel.INFO: 0,
}

_DIRECTIVE_RANK: dict[GuardDirective | None, int] = {
    GuardDirective.DENY: 2,
    GuardDirective.REQUIRE_HUMAN_APPROVAL: 1,
    GuardDirective.ALLOW: 0,
    None: 0,
}


class PolicyOverlapConflictError(PolicyNotFoundError):
    """Raised when active policy candidates overlap without unique precedence_rank."""


class PolicyWeakeningError(PolicyBundleInvalidError):
    """Raised when a tenant override attempts to weaken a global or mandatory rule."""


class PolicyResolutionKey(PolicyASTModel):
    tenant_id: str
    jurisdiction: str
    legal_entity_type: str
    regulatory_capacity: str
    business_unit_id: str
    vertical: DomainVertical
    product_type: str | None = None
    workflow_id: str
    event_ts_utc: UtcDateTime


class ResolvedPolicyComposition(PolicyASTModel):
    key: PolicyResolutionKey
    constituent_packs: tuple[PolicyPackAST, ...] = Field(min_length=1)
    effective_rules: tuple[PolicyRuleAST, ...] = Field(min_length=1)
    boundary_crossings: tuple[str, ...] = ()


def _matches_applicability(pack: PolicyPackAST, key: PolicyResolutionKey) -> bool:
    app = pack.applicability
    if app.jurisdiction not in (key.jurisdiction, "GLOBAL"):
        return False
    if key.legal_entity_type not in app.entity_types:
        return False
    if key.regulatory_capacity not in app.regulatory_capacities:
        return False
    if app.vertical is not None and app.vertical != key.vertical:
        return False
    if app.workflow_ids and key.workflow_id not in app.workflow_ids:
        return False
    if app.product_types:
        if key.product_type is None or key.product_type not in app.product_types:
            return False
    if pack.layer == PolicyLayer.TENANT_OVERRIDE or app.tenant_ids:
        if key.tenant_id not in app.tenant_ids:
            return False
    return True


def _is_effective_at(pack: PolicyPackAST, ts_utc: datetime) -> bool:
    ep = pack.effective_period
    if ts_utc < ep.from_utc:
        return False
    return ep.until_utc is None or ts_utc < ep.until_utc


def _validate_override_not_weakening(
    base_rule: PolicyRuleAST, override_rule: PolicyRuleAST
) -> None:
    if not override_rule.enabled:
        raise PolicyWeakeningError(
            f"POLICY_WEAKENING_FORBIDDEN: override cannot disable {base_rule.rule_id}"
        )
    if _SEVERITY_RANK[override_rule.severity] < _SEVERITY_RANK[base_rule.severity]:
        raise PolicyWeakeningError(
            f"POLICY_WEAKENING_FORBIDDEN: override cannot lower severity of {base_rule.rule_id}"
        )
    if (
        _DIRECTIVE_RANK[override_rule.guard_directive_on_violation]
        < _DIRECTIVE_RANK[base_rule.guard_directive_on_violation]
    ):
        raise PolicyWeakeningError(
            f"POLICY_WEAKENING_FORBIDDEN: override cannot weaken guard directive of "
            f"{base_rule.rule_id}"
        )
    if isinstance(base_rule, TimeWindowRule) and isinstance(override_rule, TimeWindowRule):
        if (
            override_rule.parameters.start_local < base_rule.parameters.start_local
            or override_rule.parameters.end_local > base_rule.parameters.end_local
        ):
            raise PolicyWeakeningError(
                f"POLICY_WEAKENING_FORBIDDEN: override cannot widen time window of "
                f"{base_rule.rule_id}"
            )


def resolve_policies(
    packs: Sequence[PolicyPackAST],
    key: PolicyResolutionKey,
    *,
    allow_draft_for_local_eval: bool = False,
    call_ended_at_utc: datetime | None = None,
) -> ResolvedPolicyComposition:
    """Resolve applicable policy packs deterministically for a point-in-time key."""
    allowed_statuses = {PolicyStatus.ACTIVE}
    if allow_draft_for_local_eval:
        allowed_statuses.add(PolicyStatus.DRAFT)

    candidates = [
        p
        for p in packs
        if p.status in allowed_statuses
        and _matches_applicability(p, key)
        and _is_effective_at(p, key.event_ts_utc)
    ]

    if not candidates:
        raise PolicyNotFoundError(
            f"POLICY_RESOLUTION_FAILED: no applicable policy for "
            f"{key.vertical.value}/{key.workflow_id}"
        )

    # Check for same-layer / same-pack_id ambiguity without unique precedence_rank
    by_layer: dict[PolicyLayer, list[PolicyPackAST]] = {}
    for p in candidates:
        by_layer.setdefault(p.layer, []).append(p)

    for layer, layer_packs in by_layer.items():
        if len(layer_packs) > 1:
            ranks = [p.precedence_rank for p in layer_packs]
            if any(r is None for r in ranks) or len(set(ranks)) != len(ranks):
                ids = sorted(f"{p.pack_id}@{p.version}" for p in layer_packs)
                raise PolicyOverlapConflictError(
                    f"POLICY_OVERLAP_CONFLICT: ambiguous {layer.value} candidates {ids}"
                )

    ordered_packs = tuple(
        sorted(
            candidates,
            key=lambda p: (
                _LAYER_ORDER[p.layer],
                p.precedence_rank if p.precedence_rank is not None else 0,
                p.pack_id,
                p.version,
            ),
        )
    )

    has_vertical_pack = any(p.applicability.vertical == key.vertical for p in ordered_packs)
    if not has_vertical_pack:
        raise PolicyNotFoundError(
            f"POLICY_RESOLUTION_FAILED: no vertical-specific pack for "
            f"{key.vertical.value}/{key.legal_entity_type}/{key.workflow_id}"
        )

    # Merge rules deterministically; protect global and mandatory_regulatory rules
    rule_map: dict[str, PolicyRuleAST] = {}
    protected_layers: dict[str, bool] = {}

    for pack in ordered_packs:
        for rule in pack.rules:
            if not rule.enabled and not allow_draft_for_local_eval:
                continue
            existing = rule_map.get(rule.rule_id)
            if existing is None:
                rule_map[rule.rule_id] = rule
                protected_layers[rule.rule_id] = (
                    pack.layer == PolicyLayer.GLOBAL or rule.mandatory_regulatory
                )
            else:
                if pack.layer == PolicyLayer.TENANT_OVERRIDE and protected_layers.get(
                    rule.rule_id, False
                ):
                    _validate_override_not_weakening(existing, rule)
                    rule_map[rule.rule_id] = rule
                elif existing != rule:
                    raise PolicyOverlapConflictError(
                        f"POLICY_OVERLAP_CONFLICT: duplicate rule_id {rule.rule_id} with "
                        f"conflicting definitions"
                    )

    boundary_crossings: list[str] = []
    if call_ended_at_utc is not None:
        for pack in ordered_packs:
            until = pack.effective_period.until_utc
            if until is not None and call_ended_at_utc >= until:
                boundary_crossings.append(
                    f"POLICY_BOUNDARY_CROSSED:{pack.pack_id}@{pack.version}:{until.isoformat()}"
                )

    return ResolvedPolicyComposition(
        key=key,
        constituent_packs=ordered_packs,
        effective_rules=tuple(rule_map.values()),
        boundary_crossings=tuple(boundary_crossings),
    )
