"""Module 17: Policy resolution, snapshot management, and governance query service."""

from __future__ import annotations

import secrets
import time
from collections.abc import Sequence
from datetime import datetime

from src.domain.entities import (
    PolicyBundle,
    PolicyBundleInvalidError,
    PolicySummary,
    TenantContext,
)
from src.domain.ports import PolicyRepository
from src.policy.ast import PolicyPackAST
from src.policy.compiler import (
    CompiledPolicyBundle,
    compile_policy_composition,
    compute_bundle_canonical_sha256,
    compute_pack_canonical_sha256,
)
from src.policy.resolver import PolicyResolutionKey, resolve_policies

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def make_ulid(prefix: str) -> str:
    """Generate a Crockford base32 ULID-compatible identifier with the required prefix."""
    ts_ms = time.time_ns() // 1_000_000
    chars: list[str] = []
    for shift in range(9, -1, -1):
        chars.append(_CROCKFORD[(ts_ms >> (shift * 5)) & 31])
    for _ in range(16):
        chars.append(_CROCKFORD[secrets.randbelow(32)])
    return f"{prefix}_{''.join(chars)}"


class PolicyService:
    """Authoritative 4-layer policy resolution and governance query service."""

    def __init__(self, repository: PolicyRepository) -> None:
        self._repo = repository
        self._pack_cache: dict[tuple[str, str, str], PolicyPackAST] = {}
        self._compiled_snapshots: dict[str, CompiledPolicyBundle] = {}

    async def _load_all_packs(self, *, tenant: TenantContext) -> tuple[PolicyPackAST, ...]:
        summaries = await self._repo.list_bundles(
            tenant=tenant,
            vertical=None,
            include_historical=True,
        )
        packs: list[PolicyPackAST] = []
        for summary in summaries:
            cache_key = (summary.pack_id, summary.version, summary.bundle_sha256)
            cached = self._pack_cache.get(cache_key)
            if cached is None:
                bundle = await self._repo.get_bundle(
                    tenant=tenant,
                    pack_id=summary.pack_id,
                    version=summary.version,
                )
                pack = PolicyPackAST.model_validate(bundle.canonical_document)
                actual_sha = compute_pack_canonical_sha256(pack)
                if actual_sha != bundle.canonical_sha256:
                    raise PolicyBundleInvalidError(
                        f"POLICY_BUNDLE_INVALID: canonical SHA-256 mismatch for "
                        f"{summary.pack_id}@{summary.version}"
                    )
                self._pack_cache[cache_key] = pack
                cached = pack
            packs.append(cached)
        return tuple(packs)

    async def resolve_for_call(
        self,
        *,
        tenant: TenantContext,
        key: PolicyResolutionKey,
        call_ended_at_utc: datetime | None = None,
        allow_draft_for_local_eval: bool = False,
    ) -> CompiledPolicyBundle:
        """Resolve and compile 4-layer policy composition (global->base->workflow->override)."""
        packs = await self._load_all_packs(tenant=tenant)
        composition = resolve_policies(
            packs,
            key,
            call_ended_at_utc=call_ended_at_utc,
            allow_draft_for_local_eval=allow_draft_for_local_eval,
        )
        compiled = compile_policy_composition(composition)
        self._compiled_snapshots[compiled.canonical_sha256] = compiled
        return compiled

    async def list_policies(
        self,
        *,
        tenant: TenantContext,
        vertical: str | None = None,
        include_historical: bool = True,
    ) -> Sequence[PolicySummary]:
        """List policy pack summaries visible to the authenticated tenant."""
        return await self._repo.list_bundles(
            tenant=tenant,
            vertical=vertical,
            include_historical=include_historical,
        )

    async def get_policy_for_inspection(
        self,
        *,
        tenant: TenantContext,
        pack_id: str,
        version: str | None = None,
    ) -> PolicyBundle:
        """Fetch a single raw policy pack for registry inspection or replay only.

        Never use this for runtime call or guard evaluation; use ``resolve_for_call``.
        """
        return await self._repo.get_bundle(
            tenant=tenant,
            pack_id=pack_id,
            version=version,
        )

    def verify_bundle_hash(self, compiled: CompiledPolicyBundle) -> bool:
        """Verify that the compiled bundle's canonical SHA-256 matches its composition."""
        return compute_bundle_canonical_sha256(compiled.composition) == compiled.canonical_sha256

    def get_cached_snapshot(self, bundle_sha256: str) -> CompiledPolicyBundle | None:
        return self._compiled_snapshots.get(bundle_sha256)

    def invalidate_cache(self) -> None:
        self._pack_cache.clear()
        self._compiled_snapshots.clear()
