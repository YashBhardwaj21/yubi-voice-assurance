"""Safe YAML PolicyRepository adapter using yaml.safe_load and duplicate-key rejection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from src.domain.entities import (
    PolicyBundle,
    PolicyBundleInvalidError,
    PolicySummary,
    TenantContext,
)
from src.domain.enums import DomainVertical
from src.policy.ast import PolicyPackAST, PolicyStatus
from src.policy.compiler import (
    CompiledPolicyBundle,
    compile_policy_composition,
    compute_pack_canonical_sha256,
)
from src.policy.resolver import PolicyResolutionKey, resolve_policies


class _StrictSafeLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys and aliases."""


def _construct_mapping_no_duplicates(
    loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise PolicyBundleInvalidError(f"POLICY_BUNDLE_INVALID: duplicate YAML key {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_duplicates,
)


def parse_policy_yaml_text(raw_yaml: str) -> PolicyPackAST:
    """Parse a single YAML policy_pack document using yaml.safe_load-equivalent SafeLoader."""
    try:
        docs = list(yaml.load_all(raw_yaml, Loader=_StrictSafeLoader))  # noqa: S506
    except yaml.YAMLError as exc:
        raise PolicyBundleInvalidError(
            f"POLICY_BUNDLE_INVALID: unsafe or malformed YAML: {exc}"
        ) from exc

    if len(docs) != 1:
        raise PolicyBundleInvalidError(
            "POLICY_BUNDLE_INVALID: exactly one policy_pack document is required per YAML file"
        )
    doc = docs[0]
    if not isinstance(doc, dict) or set(doc.keys()) != {"policy_pack"}:
        raise PolicyBundleInvalidError(
            "POLICY_BUNDLE_INVALID: top-level mapping must contain only 'policy_pack'"
        )
    try:
        return PolicyPackAST.model_validate(doc["policy_pack"])
    except ValidationError as exc:
        raise PolicyBundleInvalidError(f"POLICY_BUNDLE_INVALID: {exc}") from exc


class YamlPolicyRepository:
    """File-backed PolicyRepository reading validated YAML packs from a directory tree."""

    def __init__(self, policies_dir: Path) -> None:
        self._policies_dir = policies_dir
        self._packs: tuple[PolicyPackAST, ...] = self._load_directory(policies_dir)

    @staticmethod
    def _load_directory(policies_dir: Path) -> tuple[PolicyPackAST, ...]:
        if not policies_dir.is_dir():
            raise PolicyBundleInvalidError(
                f"POLICY_BUNDLE_INVALID: policies directory not found: {policies_dir}"
            )
        yaml_files = sorted(
            p for p in policies_dir.rglob("*.yaml") if p.is_file()
        )
        packs = [parse_policy_yaml_text(p.read_text(encoding="utf-8")) for p in yaml_files]
        return tuple(packs)

    @property
    def packs(self) -> tuple[PolicyPackAST, ...]:
        return self._packs

    def resolve_and_compile(
        self,
        key: PolicyResolutionKey,
        *,
        allow_draft_for_local_eval: bool = False,
    ) -> CompiledPolicyBundle:
        """Authoritative multi-layer policy resolution (global -> base -> workflow -> override)."""
        composition = resolve_policies(
            self._packs,
            key,
            allow_draft_for_local_eval=allow_draft_for_local_eval,
        )
        return compile_policy_composition(composition)

    async def get_bundle(
        self,
        *,
        tenant: TenantContext,
        pack_id: str,
        version: str | None = None,
    ) -> PolicyBundle:
        """Return a single raw pack artifact for registry inspection or replay only.

        Do not use this method for runtime policy evaluation; use ``resolve_and_compile``
        so global, base, workflow, and tenant_override layers are composed deterministically.
        """
        matches = [
            p
            for p in self._packs
            if p.pack_id == pack_id
            and (version is None or p.version == version)
            and (not p.applicability.tenant_ids or tenant.tenant_id in p.applicability.tenant_ids)
        ]
        if not matches:
            raise KeyError(f"Policy pack not found: {pack_id}@{version or 'latest'}")

        selected = sorted(matches, key=lambda p: p.version)[-1]
        vertical = selected.applicability.vertical or DomainVertical.COLLECTIONS
        return PolicyBundle(
            pack_id=selected.pack_id,
            version=selected.version,
            tenant_id=tenant.tenant_id,
            legal_entity_id=selected.applicability.entity_types[0]
            if selected.applicability.entity_types
            else None,
            jurisdiction=selected.applicability.jurisdiction,
            vertical=vertical,
            product_type=selected.applicability.product_types[0]
            if selected.applicability.product_types
            else None,
            workflow_id=selected.applicability.workflow_ids[0]
            if selected.applicability.workflow_ids
            else None,
            canonical_sha256=compute_pack_canonical_sha256(selected),
            approved=selected.status
            in {
                PolicyStatus.APPROVED,
                PolicyStatus.ACTIVE,
                PolicyStatus.DEPRECATED,
                PolicyStatus.REVOKED,
            },
            effective_from_utc=selected.effective_period.from_utc,
            effective_until_utc=selected.effective_period.until_utc,
            canonical_document=selected.model_dump(mode="json"),
        )

    async def list_bundles(
        self,
        *,
        tenant: TenantContext,
        vertical: str | None = None,
        include_historical: bool = True,
    ) -> Sequence[PolicySummary]:
        summaries: list[PolicySummary] = []
        for p in self._packs:
            if p.applicability.tenant_ids and tenant.tenant_id not in p.applicability.tenant_ids:
                continue
            if not include_historical and p.status in {
                PolicyStatus.DEPRECATED,
                PolicyStatus.REVOKED,
            }:
                continue
            pack_vertical = p.applicability.vertical
            if vertical is not None:
                if pack_vertical is not None and pack_vertical.value != vertical:
                    continue
                target_vertical = DomainVertical(vertical)
            else:
                target_vertical = pack_vertical or DomainVertical.COLLECTIONS

            summaries.append(
                PolicySummary(
                    pack_id=p.pack_id,
                    version=p.version,
                    tenant_id=tenant.tenant_id,
                    legal_entity_id=p.applicability.entity_types[0]
                    if p.applicability.entity_types
                    else None,
                    jurisdiction=p.applicability.jurisdiction,
                    vertical=target_vertical,
                    approved=p.status
                    in {
                        PolicyStatus.APPROVED,
                        PolicyStatus.ACTIVE,
                        PolicyStatus.DEPRECATED,
                        PolicyStatus.REVOKED,
                    },
                    effective_from_utc=p.effective_period.from_utc,
                    effective_until_utc=p.effective_period.until_utc,
                    bundle_sha256=compute_pack_canonical_sha256(p),
                )
            )
        return tuple(summaries)
