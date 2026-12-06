"""Module 23: Checkpoint signing, ledger verification, export, and crypto-shredding."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Literal

from src.application.policy_service import make_ulid
from src.domain.entities import CheckpointManifest, TelemetryRecord, TenantContext
from src.domain.ports import CheckpointSigner, EvidenceVault, LedgerStore, TelemetrySink


def _normalize_alg(alg: str) -> Literal["HS256", "EdDSA"]:
    return "EdDSA" if alg == "EdDSA" else "HS256"


def _compute_merkle_root(leaves: Sequence[str]) -> str:
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    layer = [hashlib.sha256(item.encode("utf-8")).hexdigest() for item in leaves]
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        next_layer: list[str] = []
        for idx in range(0, len(layer), 2):
            combined = f"{layer[idx]}:{layer[idx + 1]}".encode()
            next_layer.append(hashlib.sha256(combined).hexdigest())
        layer = next_layer
    return layer[0]


def _canonical_checkpoint_payload(
    *,
    checkpoint_id: str,
    sequence_no: int,
    partition_heads: dict[str, str],
    merkle_root: str,
    prev_checkpoint_hash: str | None,
    created_at_utc: datetime,
) -> bytes:
    payload = {
        "checkpoint_id": checkpoint_id,
        "sequence_no": sequence_no,
        "partition_heads": dict(sorted(partition_heads.items())),
        "merkle_root": merkle_root,
        "prev_checkpoint_hash": prev_checkpoint_hash,
        "created_at_utc": created_at_utc.astimezone(UTC).isoformat(),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


class ReplayGateService:
    """Manages Ed25519 checkpoints, hash-chain verification, JSONL export, and shredding."""

    def __init__(
        self,
        *,
        ledger: LedgerStore,
        signer: CheckpointSigner,
        vault: EvidenceVault,
        telemetry: TelemetrySink,
        signing_key_id: str = "yvap-checkpoint-ed25519-v1",
    ) -> None:
        self._ledger = ledger
        self._signer = signer
        self._vault = vault
        self._telemetry = telemetry
        self._key_id = signing_key_id

    async def create_checkpoint(
        self,
        *,
        tenant: TenantContext,
        partition_keys: Sequence[str],
        sequence_no: int = 1,
        prev_checkpoint_hash: str | None = None,
        now_utc: datetime | None = None,
    ) -> CheckpointManifest:
        """Build and sign a CheckpointManifest over current tenant partition heads."""
        ts = now_utc or datetime.now(UTC)
        heads: dict[str, str] = {}
        for pk in sorted(set(partition_keys)):
            head = await self._ledger.get_partition_head(
                tenant_id=tenant.tenant_id,
                partition_key=pk,
            )
            heads[pk] = head or ("0" * 64)

        leaves = [f"{pk}:{heads[pk]}" for pk in sorted(heads.keys())]
        merkle_root = _compute_merkle_root(leaves)
        checkpoint_id = make_ulid("chk")
        canonical_payload = _canonical_checkpoint_payload(
            checkpoint_id=checkpoint_id,
            sequence_no=sequence_no,
            partition_heads=heads,
            merkle_root=merkle_root,
            prev_checkpoint_hash=prev_checkpoint_hash,
            created_at_utc=ts,
        )
        raw_alg, signature = self._signer.sign_checkpoint(
            canonical_payload=canonical_payload,
            key_id=self._key_id,
        )
        manifest = CheckpointManifest(
            checkpoint_id=checkpoint_id,
            sequence_no=sequence_no,
            partition_heads=heads,
            merkle_root=merkle_root,
            prev_checkpoint_hash=prev_checkpoint_hash,
            key_id=self._key_id,
            algorithm=_normalize_alg(raw_alg),
            signature=signature,
            created_at_utc=ts,
        )
        await self._telemetry.increment_counter(
            name="yvap.checkpoints.created_total",
            labels={"algorithm": manifest.algorithm},
        )
        return manifest

    async def verify_partition_and_checkpoint(
        self,
        *,
        tenant: TenantContext,
        partition_key: str,
        checkpoint: CheckpointManifest | None = None,
    ) -> bool:
        """Verify both SQLite SHA-256 hash chain and optional Ed25519 CheckpointManifest."""
        chain_ok = await self._ledger.verify_partition(
            tenant=tenant,
            partition_key=partition_key,
        )
        if not chain_ok:
            return False

        if checkpoint is None:
            return True

        current_head = await self._ledger.get_partition_head(
            tenant_id=tenant.tenant_id,
            partition_key=partition_key,
        )
        expected_head = checkpoint.partition_heads.get(partition_key)
        if expected_head is None or (current_head or ("0" * 64)) != expected_head:
            return False

        leaves = [
            f"{pk}:{checkpoint.partition_heads[pk]}"
            for pk in sorted(checkpoint.partition_heads.keys())
        ]
        if _compute_merkle_root(leaves) != checkpoint.merkle_root:
            return False

        canonical_payload = _canonical_checkpoint_payload(
            checkpoint_id=checkpoint.checkpoint_id,
            sequence_no=checkpoint.sequence_no,
            partition_heads=checkpoint.partition_heads,
            merkle_root=checkpoint.merkle_root,
            prev_checkpoint_hash=checkpoint.prev_checkpoint_hash,
            created_at_utc=checkpoint.created_at_utc,
        )
        return self._signer.verify_checkpoint(
            canonical_payload=canonical_payload,
            algorithm=checkpoint.algorithm,
            key_id=checkpoint.key_id,
            signature=checkpoint.signature,
        )

    async def export_tenant_audit_jsonl(self, *, tenant: TenantContext) -> bytes:
        """Export tenant-scoped PII-safe JSONL audit records."""
        return await self._ledger.export_jsonl(tenant=tenant)

    async def crypto_shred_evidence(
        self,
        *,
        tenant: TenantContext,
        evidence_reference: str,
        reason: str,
    ) -> None:
        """Delete raw encrypted evidence in EvidenceVault without mutating ledger chain."""
        await self._vault.delete(
            tenant=tenant,
            evidence_reference=evidence_reference,
            reason=reason,
        )
        await self._telemetry.emit_span(
            TelemetryRecord(
                event_name="evidence.crypto_shredded",
                tenant_id=tenant.tenant_id,
                attributes={"evidence_reference": evidence_reference, "reason": reason[:128]},
                occurred_at_utc=datetime.now(UTC),
            )
        )
