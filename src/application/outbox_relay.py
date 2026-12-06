"""Module 24: Transactional outbox relay worker with retry and DLQ routing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from src.application.policy_service import make_ulid
from src.domain.entities import DeadLetterEvent, TelemetryRecord, TenantContext
from src.domain.ports import OutboxStore, SoRConnector, TelemetrySink


class OutboxRelayService:
    """Claims outbox events, dispatches via SoRConnector, and routes poison pills to DLQ."""

    def __init__(
        self,
        *,
        outbox: OutboxStore,
        sor_connector: SoRConnector,
        telemetry: TelemetrySink | None = None,
        max_attempts: int = 3,
        retry_backoff_seconds: int = 30,
    ) -> None:
        self._outbox = outbox
        self._sor = sor_connector
        self._telemetry = telemetry
        self._max_attempts = max_attempts
        self._backoff = timedelta(seconds=retry_backoff_seconds)

    async def relay_once(
        self,
        *,
        tenant: TenantContext,
        worker_id: str = "outbox-worker-1",
        limit: int = 20,
        lease: timedelta = timedelta(seconds=30),
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Claim and process one batch of pending outbox events."""
        ts = now_utc or datetime.now(UTC)
        claim = await self._outbox.claim_batch(worker_id=worker_id, limit=limit, lease=lease)
        dispatched = 0
        retried = 0
        dead_lettered = 0

        for event in claim.events:
            if event.tenant_id != tenant.tenant_id:
                await self._outbox.schedule_retry(
                    tenant_id=event.tenant_id,
                    event_id=event.event_id,
                    next_attempt_at_utc=ts,
                    error_code="TENANT_SCOPE_DEFERRED",
                )
                continue

            result = await self._sor.dispatch_webhook(tenant=tenant, event=event)
            if result.delivered:
                await self._outbox.mark_dispatched(
                    tenant_id=tenant.tenant_id,
                    event_id=event.event_id,
                    provider_reference=result.provider_reference,
                )
                dispatched += 1
                continue

            if not result.retryable or event.attempt_count >= self._max_attempts:
                dlq_event = DeadLetterEvent(
                    dlq_id=make_ulid("dlq"),
                    tenant_id=tenant.tenant_id,
                    event_id=event.event_id,
                    source_queue="outbox_events",
                    error_code=result.error_code or "OUTBOX_DISPATCH_FAILED",
                    redacted_error_detail=(
                        f"Outbox delivery failed after {event.attempt_count} attempts."
                    ),
                    attempt_count=event.attempt_count,
                    first_failed_at_utc=event.created_at_utc,
                    last_failed_at_utc=ts,
                    payload_sha256=event.payload_sha256,
                    replay_status="NOT_REPLAYED",
                )
                await self._outbox.move_to_dlq(dlq_event)
                dead_lettered += 1
            else:
                await self._outbox.schedule_retry(
                    tenant_id=tenant.tenant_id,
                    event_id=event.event_id,
                    next_attempt_at_utc=ts + self._backoff,
                    error_code=result.error_code or "OUTBOX_RETRYABLE_ERROR",
                )
                retried += 1

        if self._telemetry is not None:
            await self._telemetry.emit_span(
                TelemetryRecord(
                    event_name="outbox.relay.batch_completed",
                    tenant_id=tenant.tenant_id,
                    attributes={
                        "dispatched": dispatched,
                        "retried": retried,
                        "dead_lettered": dead_lettered,
                    },
                    occurred_at_utc=ts,
                )
            )
        return {
            "dispatched": dispatched,
            "retried": retried,
            "dead_lettered": dead_lettered,
        }
