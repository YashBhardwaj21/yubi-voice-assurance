"""Module 40: Sole composition root & dependency injection container."""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from src.adapters.outbound.crypto_signer import CryptoCheckpointSigner, LocalEvidenceVault
from src.adapters.outbound.local_bus import LocalEventBus
from src.adapters.outbound.mock_sor import MockSoRConnector
from src.adapters.outbound.observability import LocalTelemetrySink
from src.adapters.outbound.onnx_semantic_scorer import OnnxSemanticScorer
from src.adapters.outbound.semantic_scorer import ModelIntegrityError, OfflineSemanticScorer
from src.adapters.outbound.sqlite_ledger import SqliteLedgerStore, SqliteOutboxAdapter
from src.adapters.outbound.yaml_policy_repo import YamlPolicyRepository
from src.application.audit_service import AuditService
from src.application.evaluation_service import EvaluationService
from src.application.guard_service import GuardService
from src.application.ingestion_service import IngestionService
from src.application.outbox_relay import OutboxRelayService
from src.application.policy_service import PolicyService
from src.application.reconciliation_service import ReconciliationService
from src.application.replay_gate_service import ReplayGateService
from src.application.review_service import ReviewService
from src.domain.ports import SemanticScorer


@dataclass(frozen=True)
class AppSettings:
    """Runtime configuration for the YVAP composition root."""

    policies_dir: Path = Path("policies")
    sqlite_path: Path = Path(".yvap_data/ledger.db")
    vault_dir: Path = Path(".yvap_data/vault")
    model_manifest_path: Path | None = None
    semantic_backend: str = "tfidf"
    onnx_bundle_dir: Path | None = None
    vault_kek_bytes: bytes | None = None
    pii_pepper_bytes: bytes | None = None
    ed25519_private_key_pem: bytes | None = None
    hmac_secret_bytes: bytes | None = None
    guard_signing_key_id: str = "yvap-guard-key-v1"
    checkpoint_signing_key_id: str = "yvap-checkpoint-ed25519-v1"
    vault_key_id: str = "yvap-vault-kek-v1"
    max_payload_bytes: int = 1_048_576
    ui_dir: Path = Path("src/ui")
    require_auth_token: bool = False
    api_keys: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> AppSettings:
        """Load AppSettings from YVAP_* environment variables."""
        manifest_raw = os.environ.get("YVAP_MODEL_MANIFEST_PATH")
        semantic_backend = os.environ.get("YVAP_SEMANTIC_BACKEND", "tfidf").strip().lower()
        onnx_bundle_raw = os.environ.get("YVAP_ONNX_BUNDLE_DIR")
        kek_b64 = os.environ.get("YVAP_VAULT_KEK_B64")
        pepper_b64 = os.environ.get("YVAP_PII_PEPPER_B64")
        ed_pem = os.environ.get("YVAP_ED25519_PRIVATE_KEY_PEM")
        hmac_b64 = os.environ.get("YVAP_HMAC_SECRET_B64")
        require_token = os.environ.get("YVAP_REQUIRE_AUTH_TOKEN", "false").lower() == "true"

        return cls(
            policies_dir=Path(os.environ.get("YVAP_POLICIES_DIR", "policies")),
            sqlite_path=Path(os.environ.get("YVAP_SQLITE_PATH", ".yvap_data/ledger.db")),
            vault_dir=Path(os.environ.get("YVAP_VAULT_DIR", ".yvap_data/vault")),
            model_manifest_path=Path(manifest_raw) if manifest_raw else None,
            semantic_backend=semantic_backend,
            onnx_bundle_dir=Path(onnx_bundle_raw) if onnx_bundle_raw else None,
            vault_kek_bytes=base64.b64decode(kek_b64) if kek_b64 else None,
            pii_pepper_bytes=base64.b64decode(pepper_b64) if pepper_b64 else None,
            ed25519_private_key_pem=ed_pem.encode("utf-8") if ed_pem else None,
            hmac_secret_bytes=base64.b64decode(hmac_b64) if hmac_b64 else None,
            max_payload_bytes=int(os.environ.get("YVAP_MAX_PAYLOAD_BYTES", "1048576")),
            ui_dir=Path(os.environ.get("YVAP_UI_DIR", "src/ui")),
            require_auth_token=require_token,
        )


@dataclass
class AppContainer:
    """DI container owning all wired adapters and application services."""

    settings: AppSettings
    policy_repository: YamlPolicyRepository
    ledger: SqliteLedgerStore
    outbox: SqliteOutboxAdapter
    vault: LocalEvidenceVault
    signer: CryptoCheckpointSigner
    event_bus: LocalEventBus
    telemetry: LocalTelemetrySink
    sor_connector: MockSoRConnector
    semantic_scorer: SemanticScorer | None
    policy_service: PolicyService
    guard_service: GuardService
    ingestion_service: IngestionService
    audit_service: AuditService
    reconciliation_service: ReconciliationService
    review_service: ReviewService
    replay_gate_service: ReplayGateService
    outbox_relay_service: OutboxRelayService
    evaluation_service: EvaluationService

    def close(self) -> None:
        """Close underlying database connections cleanly."""
        self.ledger._conn.close()


def _resolve_ed25519_key(pem_bytes: bytes | None) -> Ed25519PrivateKey:
    if pem_bytes is None:
        return Ed25519PrivateKey.generate()
    loaded = load_pem_private_key(pem_bytes, password=None)
    if not isinstance(loaded, Ed25519PrivateKey):
        raise ValueError("YVAP_ED25519_PRIVATE_KEY_PEM must contain an Ed25519 private key")
    return loaded


def build_container(settings: AppSettings | None = None) -> AppContainer:
    """Construct and validate the full YVAP dependency graph (fail-closed on integrity errors)."""
    cfg = settings or AppSettings.from_env()

    # 1. Policy repository (fail-closed if YAML invalid or directory missing)
    policy_repo = YamlPolicyRepository(cfg.policies_dir)

    # 2. Optional offline semantic scorer (fail-closed if manifest/bundle tampered)
    if cfg.semantic_backend not in {"tfidf", "onnx"}:
        raise ModelIntegrityError(f"Unsupported semantic backend: {cfg.semantic_backend!r}")

    scorer: SemanticScorer | None = None
    if cfg.semantic_backend == "onnx":
        if cfg.onnx_bundle_dir is None:
            raise ModelIntegrityError(
                "YVAP_ONNX_BUNDLE_DIR must be set when YVAP_SEMANTIC_BACKEND=onnx"
            )
        scorer = OnnxSemanticScorer.load_from_bundle(cfg.onnx_bundle_dir)
    elif cfg.model_manifest_path is not None:
        scorer = OfflineSemanticScorer.load_from_manifest(cfg.model_manifest_path)

    # 3. Persistent SQLite WAL ledger & outbox
    if str(cfg.sqlite_path) != ":memory:":
        cfg.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = SqliteLedgerStore(cfg.sqlite_path)
    outbox = SqliteOutboxAdapter(ledger)

    # 4. Vault, Signer, EventBus, Telemetry, MockSoR
    kek = cfg.vault_kek_bytes if cfg.vault_kek_bytes is not None else os.urandom(32)
    pepper = cfg.pii_pepper_bytes if cfg.pii_pepper_bytes is not None else os.urandom(32)
    vault = LocalEvidenceVault(
        vault_dir=cfg.vault_dir,
        kek_bytes=kek,
        pii_pepper=pepper,
        key_id=cfg.vault_key_id,
    )

    ed_key = _resolve_ed25519_key(cfg.ed25519_private_key_pem)
    hmac_secret = cfg.hmac_secret_bytes if cfg.hmac_secret_bytes is not None else os.urandom(32)
    signer = CryptoCheckpointSigner(
        ed25519_private_keys={cfg.checkpoint_signing_key_id: ed_key},
        hmac_secrets={cfg.guard_signing_key_id: hmac_secret},
    )

    event_bus = LocalEventBus()
    telemetry = LocalTelemetrySink()
    sor_connector = MockSoRConnector()

    # 5. Application services (Ring 2)
    policy_service = PolicyService(policy_repo)
    guard_service = GuardService(
        policy_service=policy_service,
        signer=signer,
        ledger=ledger,
        telemetry=telemetry,
        signing_key_id=cfg.guard_signing_key_id,
    )
    ingestion_service = IngestionService(
        inbox=ledger,
        vault=vault,
        event_bus=event_bus,
        telemetry=telemetry,
    )
    audit_service = AuditService(
        policy_service=policy_service,
        ledger=ledger,
        vault=vault,
        telemetry=telemetry,
        semantic_scorer=scorer,
        outbox=outbox,
    )
    reconciliation_service = ReconciliationService(
        ledger=ledger,
        sor_connector=sor_connector,
        telemetry=telemetry,
    )
    review_service = ReviewService(
        ledger=ledger,
        telemetry=telemetry,
    )
    replay_gate_service = ReplayGateService(
        ledger=ledger,
        signer=signer,
        vault=vault,
        telemetry=telemetry,
        signing_key_id=cfg.checkpoint_signing_key_id,
    )
    outbox_relay_service = OutboxRelayService(
        outbox=outbox,
        sor_connector=sor_connector,
        telemetry=telemetry,
    )
    evaluation_service = EvaluationService(telemetry=telemetry)

    return AppContainer(
        settings=cfg,
        policy_repository=policy_repo,
        ledger=ledger,
        outbox=outbox,
        vault=vault,
        signer=signer,
        event_bus=event_bus,
        telemetry=telemetry,
        sor_connector=sor_connector,
        semantic_scorer=scorer,
        policy_service=policy_service,
        guard_service=guard_service,
        ingestion_service=ingestion_service,
        audit_service=audit_service,
        reconciliation_service=reconciliation_service,
        review_service=review_service,
        replay_gate_service=replay_gate_service,
        outbox_relay_service=outbox_relay_service,
        evaluation_service=evaluation_service,
    )
