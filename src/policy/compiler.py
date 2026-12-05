"""Deterministic Policy AST compiler and canonical SHA-256 bundle hasher."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from src.domain.entities import PolicyBundle, PolicyBundleInvalidError
from src.policy.ast import (
    EvaluatorType,
    PolicyASTModel,
    PolicyPackAST,
    PolicyRuleAST,
    PolicyStatus,
)
from src.policy.resolver import ResolvedPolicyComposition

RULES_ENGINE_VERSION = "1.0.0"

SUPPORTED_EVALUATORS: frozenset[EvaluatorType] = frozenset(EvaluatorType)
SUPPORTED_TEMPORAL_OPERATORS: frozenset[str] = frozenset(
    {"PRECEDES", "MUST_NOT_FOLLOW", "EVENTUALLY_WITHIN", "ALWAYS_WITHIN"}
)


class PolicyCompilationError(PolicyBundleInvalidError):
    """Raised when a policy AST fails compilation checks."""


def _canonicalize_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, datetime):
        return value.isoformat(timespec="microseconds").replace("+00:00", "Z")
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(v) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda x: str(x[0]))
        }
    if isinstance(value, PolicyASTModel):
        return _canonicalize_value(value.model_dump())
    return value


def _canonical_json_bytes(obj: Any) -> bytes:
    canonical = _canonicalize_value(obj)
    text = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return text.encode("utf-8")


def compute_pack_canonical_sha256(pack: PolicyPackAST) -> str:
    """Compute canonical SHA-256 over immutable semantic fields (excluding mutable approval)."""
    raw = pack.model_dump()
    raw.pop("status", None)
    if "provenance" in raw and isinstance(raw["provenance"], dict):
        raw["provenance"].pop("approved_by", None)
        raw["provenance"].pop("approved_at_utc", None)
    return hashlib.sha256(_canonical_json_bytes(raw)).hexdigest()


def compute_bundle_canonical_sha256(composition: ResolvedPolicyComposition) -> str:
    """Compute deterministic canonical SHA-256 for a composed effective policy bundle."""
    payload = {
        "constituent_packs": [
            {
                "pack_id": p.pack_id,
                "version": p.version,
                "pack_sha256": compute_pack_canonical_sha256(p),
            }
            for p in composition.constituent_packs
        ],
        "effective_rules": [r.model_dump() for r in composition.effective_rules],
        "vertical": composition.key.vertical.value,
    }
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


class CompiledRulePlan(PolicyASTModel):
    monitor_id: str
    rule_id: str
    evaluator: EvaluatorType
    rule: PolicyRuleAST


class CompiledPolicyBundle(PolicyASTModel):
    pack_id: str
    version: str
    rules_engine_version: str
    canonical_sha256: str
    composition: ResolvedPolicyComposition
    rule_plans: tuple[CompiledRulePlan, ...]

    def to_policy_bundle(self) -> PolicyBundle:
        approved = all(
            p.status
            in {
                PolicyStatus.APPROVED,
                PolicyStatus.ACTIVE,
                PolicyStatus.DEPRECATED,
                PolicyStatus.REVOKED,
            }
            for p in self.composition.constituent_packs
        )
        from_utc = max(p.effective_period.from_utc for p in self.composition.constituent_packs)
        untils = [
            p.effective_period.until_utc
            for p in self.composition.constituent_packs
            if p.effective_period.until_utc is not None
        ]
        until_utc = min(untils) if untils else None

        return PolicyBundle(
            pack_id=self.pack_id,
            version=self.version,
            tenant_id=self.composition.key.tenant_id,
            legal_entity_id=self.composition.key.legal_entity_type,
            jurisdiction=self.composition.key.jurisdiction,
            vertical=self.composition.key.vertical,
            product_type=self.composition.key.product_type,
            workflow_id=self.composition.key.workflow_id,
            canonical_sha256=self.canonical_sha256,
            approved=approved,
            effective_from_utc=from_utc,
            effective_until_utc=until_utc,
            canonical_document={
                "rules_engine_version": self.rules_engine_version,
                "constituent_packs": [
                    {
                        "pack_id": p.pack_id,
                        "version": p.version,
                        "status": p.status.value,
                        "pack_sha256": compute_pack_canonical_sha256(p),
                    }
                    for p in self.composition.constituent_packs
                ],
                "rule_ids": [r.rule_id for r in self.composition.effective_rules],
                "boundary_crossings": list(self.composition.boundary_crossings),
            },
        )


def compile_policy_composition(
    composition: ResolvedPolicyComposition,
) -> CompiledPolicyBundle:
    """Compile a resolved policy composition into validated monitor plans."""
    plans: list[CompiledRulePlan] = []
    for idx, rule in enumerate(composition.effective_rules):
        if rule.evaluator not in SUPPORTED_EVALUATORS:
            raise PolicyCompilationError(
                f"POLICY_COMPILATION_ERROR: unsupported evaluator {rule.evaluator}"
            )
        if rule.temporal is not None and rule.temporal.operator not in SUPPORTED_TEMPORAL_OPERATORS:
            raise PolicyCompilationError(
                f"POLICY_COMPILATION_ERROR: unsupported temporal operator {rule.temporal.operator}"
            )
        plans.append(
            CompiledRulePlan(
                monitor_id=f"mon_{rule.evaluator.value.lower()}_{idx:03d}",
                rule_id=rule.rule_id,
                evaluator=rule.evaluator,
                rule=rule,
            )
        )

    primary_pack = composition.constituent_packs[-1]
    bundle_sha = compute_bundle_canonical_sha256(composition)
    return CompiledPolicyBundle(
        pack_id=primary_pack.pack_id,
        version=primary_pack.version,
        rules_engine_version=RULES_ENGINE_VERSION,
        canonical_sha256=bundle_sha,
        composition=composition,
        rule_plans=tuple(plans),
    )
