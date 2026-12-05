from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from src.adapters.outbound.crypto_signer import CryptoCheckpointSigner, LocalEvidenceVault
from src.adapters.outbound.sqlite_ledger import (
    SqliteLedgerStore,
    SqliteOutboxAdapter,
    compute_audit_record_hash,
)
from src.domain.entities import (
    AgentMetadata,
    AuditQuery,
    CallAuditRecord,
    DeadLetterEvent,
    EvidenceNotFoundError,
    IdempotencyConflictError,
    InboxMessage,
    LedgerIntegrityError,
    OutboxEvent,
    ReviewDecision,
    TenantContext,
)
from src.domain.enums import (
    AuditOutcome,
    AuditStatus,
    DomainVertical,
    InboxStatus,
    OutboxStatus,
    ReviewDisposition,
    UserRole,
)

ULID_A = "01JGF2Q8S7V4K9M3N6P1R5T2WX"
ULID_B = "01JGF2Q8S7V4K9M3N6P1R5T2WY"
ULID_C = "01JGF2Q8S7V4K9M3N6P1R5T2WZ"
SHA256_A = "a" * 64
SHA256_B = "b" * 64
T0 = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _tenant(ulid: str = ULID_A) -> TenantContext:
    return TenantContext(
        tenant_id=f"ten_{ulid}",
        principal_id="user_01",
        roles=frozenset({UserRole.COMPLIANCE_OFFICER}),
        authenticated_at_utc=T0,
        credential_id="cred_01",
    )


def _make_audit(
    *,
    tenant_id: str,
    audit_id: str,
    seq: int,
    prev_hash: str | None,
) -> CallAuditRecord:
    base = CallAuditRecord(
        audit_id=audit_id,
        call_id=f"call_{ULID_A}",
        tenant_id=tenant_id,
        vertical=DomainVertical.COLLECTIONS,
        workflow_id="recovery_outbound",
        business_unit_id="collections_ops",
        agent_metadata=AgentMetadata(
            agent_id="a1",
            agent_version="1.0.0",
            model_version="m1",
            prompt_version="p1",
        ),
        policy_bundle_sha256=SHA256_A,
        policy_ids=("POL_1",),
        rules_engine_version="1.0.0",
        lifecycle_status=AuditStatus.FINALIZED,
        aggregate_outcome=AuditOutcome.PASS,
        verdicts=[],
        input_sha256=SHA256_B,
        partition_key=f"{tenant_id}:shard_0",
        sequence_in_partition=seq,
        prev_hash=prev_hash,
        record_hash=SHA256_A,
        created_at_utc=T0,
        updated_at_utc=T0,
        finalized_at_utc=T0,
    )
    return base.model_copy(update={"record_hash": compute_audit_record_hash(base)})


@pytest.mark.asyncio
async def test_sqlite_wal_hash_chain_tamper_detection_and_tenant_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / "yvap_test.db"
    store = SqliteLedgerStore(db_path)
    try:
        # 1. Verify WAL & foreign_keys active
        mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk = store._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(fk) == 1

        tenant_a = _tenant(ULID_A)
        tenant_b = _tenant(ULID_B)
        part_a = f"{tenant_a.tenant_id}:shard_0"

        rec1 = _make_audit(
            tenant_id=tenant_a.tenant_id,
            audit_id=f"aud_{ULID_A}",
            seq=1,
            prev_hash=None,
        )
        rec2 = _make_audit(
            tenant_id=tenant_a.tenant_id,
            audit_id=f"aud_{ULID_B}",
            seq=2,
            prev_hash=rec1.record_hash,
        )
        async with store.transaction() as tx:
            await store.append_audit(tx, rec1)
            await store.append_audit(tx, rec2)

        assert await store.verify_partition(tenant=tenant_a, partition_key=part_a) is True
        assert await store.get_partition_head(
            tenant_id=tenant_a.tenant_id, partition_key=part_a
        ) == rec2.record_hash

        # 2. Tenant B cannot see Tenant A's audit
        assert await store.get_audit(tenant=tenant_b, audit_id=f"aud_{ULID_A}") is None
        rows_b, total_b = await store.query_audits(tenant=tenant_b, query=AuditQuery())
        assert total_b == 0 and len(rows_b) == 0

        # 3. Append-only reviews
        rev1 = ReviewDecision(
            review_id=f"rev_{ULID_A}",
            audit_id=f"aud_{ULID_A}",
            tenant_id=tenant_a.tenant_id,
            reviewer_id="user_1",
            reviewer_role=UserRole.COMPLIANCE_OFFICER,
            disposition=ReviewDisposition.ESCALATED,
            reason="Initial escalation.",
            export_to_golden=False,
            created_at_utc=T0,
        )
        rev2 = ReviewDecision(
            review_id=f"rev_{ULID_B}",
            audit_id=f"aud_{ULID_A}",
            tenant_id=tenant_a.tenant_id,
            reviewer_id="user_2",
            reviewer_role=UserRole.COMPLIANCE_OFFICER,
            disposition=ReviewDisposition.CONFIRMED,
            reason="Confirmed violation.",
            export_to_golden=True,
            created_at_utc=T0 + timedelta(minutes=5),
        )
        await store.append_review_decision(rev1)
        await store.append_review_decision(rev2)
        revs = await store.query_review_decisions(tenant=tenant_a, audit_id=f"aud_{ULID_A}")
        assert len(revs) == 2

        # 4. Raw sqlite3 tamper -> verify_partition immediately fails
        raw_conn = sqlite3.connect(db_path)
        raw_conn.execute(
            "UPDATE audit_ledger SET payload_json = replace(payload_json, 'PASS', 'ALERT') "
            "WHERE audit_id = ?",
            (f"aud_{ULID_A}",),
        )
        raw_conn.commit()
        raw_conn.close()

        assert await store.verify_partition(tenant=tenant_a, partition_key=part_a) is False
    finally:
        store.close()


@pytest.mark.asyncio
async def test_inbox_outbox_idempotency_dlq_and_conservation(tmp_path: Path) -> None:
    store = SqliteLedgerStore(tmp_path / "inbox.db")
    outbox = SqliteOutboxAdapter(store)
    tenant = _tenant(ULID_A)
    try:
        msg1 = InboxMessage(
            event_id=f"evt_{ULID_A}",
            tenant_id=tenant.tenant_id,
            idempotency_key="idem_key_0001",
            endpoint="/v1/calls/audit",
            payload_reference="ev_ref_1",
            payload_sha256=SHA256_A,
            status=InboxStatus.RECEIVED,
            received_at_utc=T0,
            available_at_utc=T0,
        )
        acc1 = await store.accept_event(msg1)
        assert acc1.duplicate is False
        assert acc1.status == InboxStatus.QUEUED

        # Duplicate delivery with same idempotency key + same hash -> deduplicated
        acc_dup = await store.accept_event(msg1)
        assert acc_dup.duplicate is True
        assert acc_dup.status == InboxStatus.DEDUPLICATED

        # Conflicting hash with same idempotency key -> IdempotencyConflictError
        conflict = msg1.model_copy(
            update={"event_id": f"evt_{ULID_B}", "payload_sha256": SHA256_B}
        )
        with pytest.raises(IdempotencyConflictError):
            await store.accept_event(conflict)

        # Second distinct event -> claim -> DLQ
        msg2 = msg1.model_copy(
            update={"event_id": f"evt_{ULID_C}", "idempotency_key": "idem_key_0002"}
        )
        await store.accept_event(msg2)

        claim = await store.claim_batch(worker_id="w1", limit=10, lease=timedelta(seconds=30))
        assert len(claim.messages) == 2
        await store.mark_processed(
            tenant_id=tenant.tenant_id, event_id=f"evt_{ULID_A}", result_reference="aud_1"
        )
        await store.move_to_dlq(
            DeadLetterEvent(
                dlq_id=f"dlq_{ULID_C}",
                tenant_id=tenant.tenant_id,
                event_id=f"evt_{ULID_C}",
                source_queue="inbox",
                error_code="SCHEMA_VALIDATION_FAILED",
                redacted_error_detail="Invalid turn",
                attempt_count=1,
                first_failed_at_utc=T0,
                last_failed_at_utc=T0,
                payload_sha256=SHA256_A,
                replay_status="NOT_REPLAYED",
            )
        )

        snap = await store.get_accounting_snapshot(tenant=tenant)
        assert snap.received == (
            snap.processed
            + snap.deduplicated
            + snap.rejected_invalid
            + snap.dead_lettered
            + snap.in_flight
        )
        assert (
            snap.received,
            snap.processed,
            snap.deduplicated,
            snap.dead_lettered,
        ) == (3, 1, 1, 1)

        # Outbox transactional enqueue & dispatch
        async with store.transaction() as tx:
            await outbox.enqueue(
                tx,
                OutboxEvent(
                    event_id=f"evt_{ULID_A}",
                    tenant_id=tenant.tenant_id,
                    aggregate_id=f"aud_{ULID_A}",
                    event_type="AUDIT_FINALIZED",
                    payload_reference="ev_ref_1",
                    payload_sha256=SHA256_A,
                    status=OutboxStatus.PENDING,
                    created_at_utc=T0,
                ),
            )
        assert await outbox.get_pending_count(tenant=tenant) == 1
        out_claim = await outbox.claim_batch(
            worker_id="w_out", limit=5, lease=timedelta(seconds=10)
        )
        assert len(out_claim.events) == 1
        await outbox.mark_dispatched(
            tenant_id=tenant.tenant_id, event_id=f"evt_{ULID_A}", provider_reference="wh_1"
        )
        assert await outbox.get_pending_count(tenant=tenant) == 0
    finally:
        store.close()


def test_ed25519_checkpoint_signer_and_tamper_rejection() -> None:
    priv = Ed25519PrivateKey.generate()
    wrong_priv = Ed25519PrivateKey.generate()

    signer = CryptoCheckpointSigner(
        ed25519_private_keys={"ed_key_1": priv},
        hmac_secrets={"hmac_key_1": os.urandom(32)},
    )
    wrong_verifier = CryptoCheckpointSigner(
        ed25519_public_keys={"ed_key_1": wrong_priv.public_key()}
    )

    payload = json.dumps({"merkle_root": SHA256_A, "seq": 1}, sort_keys=True).encode("utf-8")
    algo, sig = signer.sign_checkpoint(canonical_payload=payload, key_id="ed_key_1")
    assert algo == "EdDSA"
    assert signer.verify_checkpoint(
        canonical_payload=payload, algorithm=algo, key_id="ed_key_1", signature=sig
    )

    tampered = json.dumps({"merkle_root": SHA256_B, "seq": 1}, sort_keys=True).encode("utf-8")
    assert not signer.verify_checkpoint(
        canonical_payload=tampered, algorithm=algo, key_id="ed_key_1", signature=sig
    )
    assert not wrong_verifier.verify_checkpoint(
        canonical_payload=payload, algorithm=algo, key_id="ed_key_1", signature=sig
    )


@pytest.mark.asyncio
async def test_hmac_evidence_vault_tokenization_encryption_and_tamper_detection(
    tmp_path: Path,
) -> None:
    vault = LocalEvidenceVault(
        vault_dir=tmp_path / "vault",
        kek_bytes=os.urandom(32),
        pii_pepper=os.urandom(32),
        key_id="vault_key_1",
    )
    tenant_a = _tenant(ULID_A)
    tenant_b = _tenant(ULID_B)

    tok_a1 = vault.tokenize_identifier(
        tenant=tenant_a, namespace="PAN", normalized_identifier="ABCDE1234F"
    )
    tok_a2 = vault.tokenize_identifier(
        tenant=tenant_a, namespace="PAN", normalized_identifier="ABCDE1234F"
    )
    tok_b = vault.tokenize_identifier(
        tenant=tenant_b, namespace="PAN", normalized_identifier="ABCDE1234F"
    )
    assert tok_a1.token == tok_a2.token
    assert tok_a1.token != tok_b.token
    assert "ABCDE1234F" not in tok_a1.token

    raw_secret = b"Sensitive customer transcript with PAN ABCDE1234F"
    obj = await vault.store(
        tenant=tenant_a,
        payload=raw_secret,
        media_type="application/json",
        retention_class="L4_CALL_EVIDENCE",
        purpose="audit_evaluation",
    )
    stored_file = tmp_path / "vault" / f"{obj.evidence_reference}.json"
    assert b"ABCDE1234F" not in stored_file.read_bytes()

    retrieved = await vault.retrieve(
        tenant=tenant_a, evidence_reference=obj.evidence_reference, purpose="audit_evaluation"
    )
    assert retrieved == raw_secret

    # Tamper stored hash -> LedgerIntegrityError on read
    data = json.loads(stored_file.read_text(encoding="utf-8"))
    data["payload_sha256"] = SHA256_B
    stored_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        await vault.retrieve(
            tenant=tenant_a, evidence_reference=obj.evidence_reference, purpose="audit_evaluation"
        )

    # Crypto-shredding delete
    await vault.delete(
        tenant=tenant_a, evidence_reference=obj.evidence_reference, reason="DPDP erasure"
    )
    with pytest.raises(EvidenceNotFoundError):
        await vault.retrieve(
            tenant=tenant_a, evidence_reference=obj.evidence_reference, purpose="audit_evaluation"
        )
