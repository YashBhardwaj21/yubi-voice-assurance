"""Hexagonal infrastructure Port Protocols for the Yubi Voice Assurance Platform."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from datetime import timedelta
from typing import Protocol

from src.domain.entities import (
    AuditID,
    AuditQuery,
    CallAuditRecord,
    DeadLetterEvent,
    EventAccountingSnapshot,
    EventID,
    EvidenceObject,
    GuardEvaluationResponse,
    InboxAcceptance,
    InboxClaim,
    InboxMessage,
    OutboxClaim,
    OutboxEvent,
    PolicyBundle,
    PolicySummary,
    ReconciliationAlert,
    ReconciliationTask,
    ReviewDecision,
    SecurityIncidentPacket,
    SemanticScoreRequest,
    SemanticScoreResult,
    SoREventPayload,
    SoROutcomeQuery,
    TelemetryRecord,
    TenantContext,
    TokenizedIdentifier,
    TransactionHandle,
    UtcDatetime,
    WebhookDispatchResult,
)


class PolicyRepository(Protocol):
    async def get_bundle(
        self,
        *,
        tenant: TenantContext,
        pack_id: str,
        version: str | None = None,
    ) -> PolicyBundle:
        """Return an immutable policy bundle; raise KeyError if not found."""
        ...

    async def list_bundles(
        self,
        *,
        tenant: TenantContext,
        vertical: str | None = None,
        include_historical: bool = True,
    ) -> Sequence[PolicySummary]:
        ...


class LedgerStore(Protocol):
    def transaction(self) -> AbstractAsyncContextManager[TransactionHandle]:
        """Open a transaction used by LedgerStore and OutboxStore on the same database."""
        ...

    async def append_guard_decision(
        self, decision: GuardEvaluationResponse, *, tenant: TenantContext
    ) -> None:
        ...

    async def append_audit(self, tx: TransactionHandle, record: CallAuditRecord) -> None:
        """Append immutable audit record and partition-chain entry inside tx."""
        ...

    async def append_reconciliation_task(
        self, tx: TransactionHandle, task: ReconciliationTask
    ) -> None:
        ...

    async def append_reconciliation_transition(
        self,
        tx: TransactionHandle,
        task: ReconciliationTask,
        alert: ReconciliationAlert | None = None,
    ) -> None:
        ...

    async def get_audit(
        self, *, tenant: TenantContext, audit_id: AuditID
    ) -> CallAuditRecord | None:
        ...

    async def query_audits(
        self,
        *,
        tenant: TenantContext,
        query: AuditQuery,
    ) -> tuple[Sequence[CallAuditRecord], int]:
        ...

    async def append_review_decision(self, decision: ReviewDecision) -> None:
        ...

    async def query_review_decisions(
        self,
        *,
        tenant: TenantContext,
        audit_id: AuditID | None = None,
    ) -> Sequence[ReviewDecision]:
        ...

    async def get_partition_head(self, *, tenant_id: str, partition_key: str) -> str | None:
        ...

    async def verify_partition(self, *, tenant: TenantContext, partition_key: str) -> bool:
        ...

    async def export_jsonl(self, *, tenant: TenantContext) -> bytes:
        """Return a deterministic derived JSONL export; the database remains authoritative."""
        ...


class InboxStore(Protocol):
    async def accept_event(self, message: InboxMessage) -> InboxAcceptance:
        """Durably persist before acknowledging; deduplicate by tenant/idempotency/event IDs."""
        ...

    async def claim_batch(self, *, worker_id: str, limit: int, lease: timedelta) -> InboxClaim:
        ...

    async def mark_processed(
        self, *, tenant_id: str, event_id: EventID, result_reference: str
    ) -> None:
        ...

    async def schedule_retry(
        self,
        *,
        tenant_id: str,
        event_id: EventID,
        available_at_utc: UtcDatetime,
        error_code: str,
        redacted_error_detail: str,
    ) -> None:
        ...

    async def move_to_dlq(self, event: DeadLetterEvent) -> None:
        ...

    async def get_accounting_snapshot(self, *, tenant: TenantContext) -> EventAccountingSnapshot:
        ...

    async def get_dlq_event(
        self, *, tenant: TenantContext, dlq_id: str
    ) -> DeadLetterEvent | None:
        ...

    async def replay_dlq(
        self,
        *,
        tenant: TenantContext,
        dlq_id: str,
        replay_attempt_id: str,
    ) -> InboxAcceptance:
        ...

    async def mark_dlq_replayed(
        self, *, tenant: TenantContext, dlq_id: str, replay_event_id: EventID
    ) -> None:
        ...


class OutboxStore(Protocol):
    async def enqueue(self, tx: TransactionHandle, event: OutboxEvent) -> None:
        """Insert in the same transaction as the corresponding audit/reconciliation record."""
        ...

    async def claim_batch(self, *, worker_id: str, limit: int, lease: timedelta) -> OutboxClaim:
        ...

    async def mark_dispatched(
        self, *, tenant_id: str, event_id: EventID, provider_reference: str | None = None
    ) -> None:
        ...

    async def schedule_retry(
        self,
        *,
        tenant_id: str,
        event_id: EventID,
        next_attempt_at_utc: UtcDatetime,
        error_code: str,
    ) -> None:
        ...

    async def move_to_dlq(self, event: DeadLetterEvent) -> None:
        ...

    async def get_pending_count(self, *, tenant: TenantContext) -> int:
        ...


class EventBus(Protocol):
    async def publish_wakeup(self, *, topic: str, event_id: EventID) -> None:
        """Best-effort worker notification; durable state remains in Inbox/Outbox stores."""
        ...

    async def wait_for_wakeup(self, *, topic: str, timeout_seconds: float) -> bool:
        """Wait for a local notification; workers still poll durable stores."""
        ...

    async def schedule_deadline(self, *, task_id: str, due_at_utc: UtcDatetime) -> None:
        ...

    async def cancel_deadline(self, *, task_id: str) -> None:
        ...


class CheckpointSigner(Protocol):
    def sign_checkpoint(self, *, canonical_payload: bytes, key_id: str) -> tuple[str, str]:
        """Return (algorithm, signature). Local profile uses HMAC-SHA256."""
        ...

    def verify_checkpoint(
        self, *, canonical_payload: bytes, algorithm: str, key_id: str, signature: str
    ) -> bool:
        ...

    def sign_guard_decision(self, *, canonical_payload: bytes, key_id: str) -> tuple[str, str]:
        ...

    def verify_guard_decision(
        self, *, canonical_payload: bytes, algorithm: str, key_id: str, signature: str
    ) -> bool:
        ...


class SemanticScorer(Protocol):
    async def score(
        self,
        request: SemanticScoreRequest,
        *,
        timeout_ms: int,
    ) -> SemanticScoreResult:
        """Must enforce timeout and return explicit abstention metadata."""
        ...

    async def get_model_version(self) -> tuple[str, str]:
        """Return (model_version, model_artifact_sha256)."""
        ...


class EvidenceVault(Protocol):
    async def store(
        self,
        *,
        tenant: TenantContext,
        payload: bytes,
        media_type: str,
        retention_class: str,
        purpose: str,
    ) -> EvidenceObject:
        ...

    async def retrieve(
        self,
        *,
        tenant: TenantContext,
        evidence_reference: str,
        purpose: str,
    ) -> bytes:
        ...

    async def delete(
        self,
        *,
        tenant: TenantContext,
        evidence_reference: str,
        reason: str,
    ) -> None:
        ...

    def tokenize_identifier(
        self,
        *,
        tenant: TenantContext,
        namespace: str,
        normalized_identifier: str,
    ) -> TokenizedIdentifier:
        """Return tenant-scoped HMAC pseudonym; this is pseudonymisation, not anonymisation."""
        ...


class SoRConnector(Protocol):
    async def query_outcomes(self, query: SoROutcomeQuery) -> Sequence[SoREventPayload]:
        ...

    async def get_outcome_by_correlation(
        self,
        *,
        tenant: TenantContext,
        correlation_id: str,
        system_of_record: str,
    ) -> Sequence[SoREventPayload]:
        ...

    async def dispatch_webhook(
        self,
        *,
        tenant: TenantContext,
        event: OutboxEvent,
    ) -> WebhookDispatchResult:
        ...


class TelemetrySink(Protocol):
    async def write_log(self, record: TelemetryRecord) -> None:
        ...

    async def increment_counter(
        self,
        *,
        name: str,
        value: int = 1,
        labels: dict[str, str] | None = None,
    ) -> None:
        ...

    async def observe_histogram(
        self,
        *,
        name: str,
        value: float,
        labels: dict[str, str] | None = None,
    ) -> None:
        ...

    async def emit_span(self, record: TelemetryRecord) -> None:
        ...

    async def write_incident_packet(self, packet: SecurityIncidentPacket) -> str:
        """Write a reviewable packet; this method does not file a regulatory notification."""
        ...
