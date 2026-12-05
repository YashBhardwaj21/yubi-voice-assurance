"""Module 19: Idempotent call/event ingestion, PII tokenization, and inbox accounting."""

from __future__ import annotations

import hashlib
import secrets
import time
from datetime import UTC, datetime

from src.domain.entities import (
    CallSessionIngress,
    DeadLetterEvent,
    EventAccountingSnapshot,
    EventID,
    EvidenceObject,
    IdempotencyKey,
    InboxAcceptance,
    InboxMessage,
    StreamEventIngress,
    TelemetryRecord,
    TenantContext,
)
from src.domain.enums import InboxStatus
from src.domain.pii import detect_pii_in_text, redact_text
from src.domain.ports import EventBus, EvidenceVault, InboxStore, TelemetrySink

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _make_ulid(prefix: str) -> str:
    ts_ms = time.time_ns() // 1_000_000
    chars: list[str] = []
    for shift in range(9, -1, -1):
        chars.append(_CROCKFORD[(ts_ms >> (shift * 5)) & 31])
    for _ in range(16):
        chars.append(_CROCKFORD[secrets.randbelow(32)])
    return f"{prefix}_{''.join(chars)}"


class IngestionService:
    """Validates ingress payloads, stores encrypted evidence, and persists inbox rows."""

    def __init__(
        self,
        *,
        inbox: InboxStore,
        vault: EvidenceVault,
        event_bus: EventBus,
        telemetry: TelemetrySink,
    ) -> None:
        self._inbox = inbox
        self._vault = vault
        self._event_bus = event_bus
        self._telemetry = telemetry

    async def ingest_call_session(
        self,
        session: CallSessionIngress,
        *,
        tenant: TenantContext,
        idempotency_key: IdempotencyKey,
        endpoint: str = "POST /v1/calls/audit",
        now_utc: datetime | None = None,
    ) -> tuple[InboxAcceptance, EvidenceObject]:
        """Durably accept a CallSessionIngress via EvidenceVault + InboxStore."""
        ts = now_utc or datetime.now(UTC)
        payload_bytes = session.model_dump_json().encode("utf-8")
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()

        customer_token = None
        if session.customer_reference is not None:
            customer_token = self._vault.tokenize_identifier(
                tenant=tenant,
                namespace="customer_reference",
                normalized_identifier=session.customer_reference,
            ).token

        evidence = await self._vault.store(
            tenant=tenant,
            payload=payload_bytes,
            media_type="application/json",
            retention_class="audit_ingress",
            purpose="call_audit_ingestion",
        )
        event_id = _make_ulid("evt")
        message = InboxMessage(
            event_id=event_id,
            tenant_id=tenant.tenant_id,
            idempotency_key=idempotency_key,
            endpoint=endpoint,
            payload_reference=evidence.evidence_reference,
            payload_sha256=payload_sha,
            status=InboxStatus.RECEIVED,
            received_at_utc=ts,
            attempt_count=0,
            available_at_utc=ts,
        )
        acceptance = await self._inbox.accept_event(message)
        if acceptance.accepted and not acceptance.duplicate:
            await self._event_bus.publish_wakeup(topic="calls.audit", event_id=acceptance.event_id)

        await self._telemetry.increment_counter(
            name="yvap.ingestion.accepted_total",
            labels={
                "endpoint": endpoint,
                "duplicate": str(acceptance.duplicate).lower(),
            },
        )
        await self._telemetry.write_log(
            TelemetryRecord(
                event_name="ingestion.call_session.accepted",
                tenant_id=tenant.tenant_id,
                correlation_id=session.call_id,
                attributes={
                    "call_id": session.call_id,
                    "event_id": acceptance.event_id,
                    "duplicate": acceptance.duplicate,
                    "customer_token": customer_token,
                },
                occurred_at_utc=ts,
            )
        )
        return acceptance, evidence

    async def ingest_stream_event(
        self,
        event: StreamEventIngress,
        *,
        tenant: TenantContext,
        idempotency_key: IdempotencyKey,
        endpoint: str = "POST /v1/calls/events",
        now_utc: datetime | None = None,
    ) -> tuple[InboxAcceptance, EvidenceObject]:
        """Durably accept a StreamEventIngress via EvidenceVault + InboxStore."""
        ts = now_utc or datetime.now(UTC)
        payload_bytes = event.model_dump_json().encode("utf-8")
        payload_sha = hashlib.sha256(payload_bytes).hexdigest()

        evidence = await self._vault.store(
            tenant=tenant,
            payload=payload_bytes,
            media_type="application/json",
            retention_class="stream_event_ingress",
            purpose="stream_event_ingestion",
        )
        message = InboxMessage(
            event_id=event.event_id,
            tenant_id=tenant.tenant_id,
            idempotency_key=idempotency_key,
            endpoint=endpoint,
            payload_reference=evidence.evidence_reference,
            payload_sha256=payload_sha,
            status=InboxStatus.RECEIVED,
            received_at_utc=ts,
            attempt_count=0,
            available_at_utc=ts,
        )
        acceptance = await self._inbox.accept_event(message)
        if acceptance.accepted and not acceptance.duplicate:
            await self._event_bus.publish_wakeup(topic="calls.events", event_id=acceptance.event_id)
        return acceptance, evidence

    async def mark_processed(
        self,
        *,
        tenant: TenantContext,
        event_id: EventID,
        result_reference: str,
    ) -> None:
        await self._inbox.mark_processed(
            tenant_id=tenant.tenant_id,
            event_id=event_id,
            result_reference=result_reference,
        )

    async def route_to_dlq(
        self,
        *,
        tenant: TenantContext,
        event_id: EventID,
        source_queue: str,
        error_code: str,
        raw_error_detail: str,
        attempt_count: int,
        payload_bytes: bytes,
        first_failed_at_utc: datetime | None = None,
        now_utc: datetime | None = None,
    ) -> DeadLetterEvent:
        """Redact PII from error metadata and move unrecoverable event to DLQ."""
        ts = now_utc or datetime.now(UTC)
        findings = detect_pii_in_text(raw_error_detail)
        redacted_detail = (
            redact_text(raw_error_detail, findings, lambda _cls, _val: "redacted")
            if findings
            else raw_error_detail
        )[:2000]
        dlq_event = DeadLetterEvent(
            dlq_id=_make_ulid("dlq"),
            tenant_id=tenant.tenant_id,
            event_id=event_id,
            source_queue=source_queue,
            error_code=error_code,
            redacted_error_detail=redacted_detail,
            attempt_count=attempt_count,
            first_failed_at_utc=first_failed_at_utc or ts,
            last_failed_at_utc=ts,
            payload_sha256=hashlib.sha256(payload_bytes).hexdigest(),
            replay_status="NOT_REPLAYED",
        )
        await self._inbox.move_to_dlq(dlq_event)
        await self._telemetry.increment_counter(
            name="yvap.ingestion.dlq_total",
            labels={"source_queue": source_queue, "error_code": error_code},
        )
        return dlq_event

    async def get_accounting_snapshot(self, *, tenant: TenantContext) -> EventAccountingSnapshot:
        """Return tenant-scoped event accounting conservation snapshot."""
        return await self._inbox.get_accounting_snapshot(tenant=tenant)
