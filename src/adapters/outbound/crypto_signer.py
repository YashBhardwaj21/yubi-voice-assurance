"""Cryptographic CheckpointSigner (Ed25519 + HMAC-SHA256) and encrypted EvidenceVault."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from src.domain.entities import (
    EvidenceAccessDeniedError,
    EvidenceNotFoundError,
    EvidenceObject,
    LedgerIntegrityError,
    TenantContext,
    TokenizedIdentifier,
)


class CryptoCheckpointSigner:
    """Implements CheckpointSigner with Ed25519 (EdDSA) and HMAC-SHA256 (HS256)."""

    def __init__(
        self,
        *,
        ed25519_private_keys: dict[str, Ed25519PrivateKey] | None = None,
        ed25519_public_keys: dict[str, Ed25519PublicKey] | None = None,
        hmac_secrets: dict[str, bytes] | None = None,
    ) -> None:
        self._ed_priv = dict(ed25519_private_keys or {})
        self._ed_pub = dict(ed25519_public_keys or {})
        for key_id, priv in self._ed_priv.items():
            self._ed_pub.setdefault(key_id, priv.public_key())
        self._hmac_secrets = dict(hmac_secrets or {})

    def sign_checkpoint(self, *, canonical_payload: bytes, key_id: str) -> tuple[str, str]:
        if key_id in self._ed_priv:
            sig = self._ed_priv[key_id].sign(canonical_payload)
            return ("EdDSA", base64.b64encode(sig).decode("ascii"))
        if key_id in self._hmac_secrets:
            digest = hmac.new(
                self._hmac_secrets[key_id], canonical_payload, hashlib.sha256
            ).hexdigest()
            return ("HS256", digest)
        raise KeyError(f"Unknown signing key_id: {key_id}")

    def verify_checkpoint(
        self, *, canonical_payload: bytes, algorithm: str, key_id: str, signature: str
    ) -> bool:
        if algorithm == "EdDSA":
            pub = self._ed_pub.get(key_id)
            if pub is None:
                return False
            try:
                sig_bytes = base64.b64decode(signature.encode("ascii"), validate=True)
                pub.verify(sig_bytes, canonical_payload)
                return True
            except (InvalidSignature, ValueError):
                return False
        if algorithm == "HS256":
            secret = self._hmac_secrets.get(key_id)
            if secret is None:
                return False
            expected = hmac.new(secret, canonical_payload, hashlib.sha256).hexdigest()
            return hmac.compare_digest(expected, signature)
        return False

    def sign_guard_decision(self, *, canonical_payload: bytes, key_id: str) -> tuple[str, str]:
        if key_id in self._hmac_secrets:
            digest = hmac.new(
                self._hmac_secrets[key_id], canonical_payload, hashlib.sha256
            ).hexdigest()
            return ("HS256", digest)
        return self.sign_checkpoint(canonical_payload=canonical_payload, key_id=key_id)

    def verify_guard_decision(
        self, *, canonical_payload: bytes, algorithm: str, key_id: str, signature: str
    ) -> bool:
        return self.verify_checkpoint(
            canonical_payload=canonical_payload,
            algorithm=algorithm,
            key_id=key_id,
            signature=signature,
        )


class LocalEvidenceVault:
    """Implements EvidenceVault with AES-256-GCM envelope encryption and HMAC tokenization."""

    def __init__(
        self,
        *,
        vault_dir: Path,
        kek_bytes: bytes,
        pii_pepper: bytes,
        key_id: str,
    ) -> None:
        if len(kek_bytes) != 32:
            raise ValueError("kek_bytes must be exactly 32 bytes for AES-256-GCM")
        if len(pii_pepper) < 16:
            raise ValueError("pii_pepper must be at least 16 bytes")
        self._vault_dir = vault_dir
        self._vault_dir.mkdir(parents=True, exist_ok=True)
        self._kek = AESGCM(kek_bytes)
        self._pepper = pii_pepper
        self._key_id = key_id

    def tokenize_identifier(
        self,
        *,
        tenant: TenantContext,
        namespace: str,
        normalized_identifier: str,
    ) -> TokenizedIdentifier:
        tenant_key = hmac.new(
            self._pepper, tenant.tenant_id.encode("utf-8"), hashlib.sha256
        ).digest()
        msg = f"{namespace.lower()}:{normalized_identifier}".encode()
        digest = hmac.new(tenant_key, msg, hashlib.sha256).hexdigest()[:16]
        return TokenizedIdentifier(
            token=f"tok_{namespace.lower()}_{digest}",
            namespace=namespace,
            key_id=self._key_id,
            algorithm="HMAC-SHA256",
        )

    def _obj_path(self, evidence_reference: str) -> Path:
        safe_ref = evidence_reference.replace("/", "_")
        return self._vault_dir / f"{safe_ref}.json"

    async def store(
        self,
        *,
        tenant: TenantContext,
        payload: bytes,
        media_type: str,
        retention_class: str,
        purpose: str,
    ) -> EvidenceObject:
        ref = f"ev_{uuid.uuid4().hex}"
        payload_sha256 = hashlib.sha256(payload).hexdigest()

        dek = os.urandom(32)
        dek_nonce = os.urandom(12)
        data_nonce = os.urandom(12)
        aad = f"{tenant.tenant_id}|{ref}|{purpose}".encode()

        ciphertext = AESGCM(dek).encrypt(data_nonce, payload, aad)
        wrapped_dek = self._kek.encrypt(dek_nonce, dek, aad)

        record = {
            "evidence_reference": ref,
            "tenant_id": tenant.tenant_id,
            "media_type": media_type,
            "retention_class": retention_class,
            "purpose": purpose,
            "payload_sha256": payload_sha256,
            "size_bytes": len(payload),
            "dek_nonce": base64.b64encode(dek_nonce).decode("ascii"),
            "wrapped_dek": base64.b64encode(wrapped_dek).decode("ascii"),
            "data_nonce": base64.b64encode(data_nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
            "created_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        }
        self._obj_path(ref).write_text(json.dumps(record), encoding="utf-8")
        return EvidenceObject(
            evidence_reference=ref,
            tenant_id=tenant.tenant_id,
            media_type=media_type,
            payload_sha256=payload_sha256,
            size_bytes=len(payload),
            retention_class=retention_class,
            created_at_utc=datetime.now(UTC),
        )

    async def retrieve(
        self,
        *,
        tenant: TenantContext,
        evidence_reference: str,
        purpose: str,
    ) -> bytes:
        path = self._obj_path(evidence_reference)
        if not path.is_file():
            raise EvidenceNotFoundError(f"Evidence not found: {evidence_reference}")

        record = json.loads(path.read_text(encoding="utf-8"))
        if record["tenant_id"] != tenant.tenant_id:
            raise EvidenceAccessDeniedError("Cross-tenant evidence access denied")
        if record["purpose"] != purpose:
            raise EvidenceAccessDeniedError("Purpose mismatch for evidence retrieval")

        aad = f"{tenant.tenant_id}|{evidence_reference}|{purpose}".encode()
        try:
            dek = self._kek.decrypt(
                base64.b64decode(record["dek_nonce"]),
                base64.b64decode(record["wrapped_dek"]),
                aad,
            )
            plaintext = AESGCM(dek).decrypt(
                base64.b64decode(record["data_nonce"]),
                base64.b64decode(record["ciphertext"]),
                aad,
            )
        except InvalidTag as exc:
            raise LedgerIntegrityError("Evidence ciphertext or DEK integrity failed") from exc

        if hashlib.sha256(plaintext).hexdigest() != record["payload_sha256"]:
            raise LedgerIntegrityError("Evidence payload SHA-256 mismatch")
        return plaintext

    async def delete(
        self,
        *,
        tenant: TenantContext,
        evidence_reference: str,
        reason: str,
    ) -> None:
        path = self._obj_path(evidence_reference)
        if not path.is_file():
            raise EvidenceNotFoundError(f"Evidence not found: {evidence_reference}")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["tenant_id"] != tenant.tenant_id:
            raise EvidenceAccessDeniedError("Cross-tenant evidence deletion denied")
        path.unlink()
