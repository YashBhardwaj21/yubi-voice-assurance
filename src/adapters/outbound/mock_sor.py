"""Deterministic Mock System-of-Record connector for CBS_LMS, OMS_RTA, and CRM_CKYC."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from src.domain.entities import (
    OutboxEvent,
    SoREventPayload,
    SoROutcomeQuery,
    TenantContext,
    WebhookDispatchResult,
)


class MockSoRConnector:
    """Mock SoRConnector simulating CBS_LMS, OMS_RTA, and CRM_CKYC with strict tenant isolation."""

    source_kind: str = "MOCK_SOR"

    def __init__(self) -> None:
        self._outcomes: dict[str, list[SoREventPayload]] = defaultdict(list)
        self._dispatched_webhooks: list[tuple[str, str]] = []
        self._failing_webhooks: set[str] = set()

    def register_outcome(self, *, tenant_id: str, payload: SoREventPayload) -> None:
        self._outcomes[tenant_id].append(payload)

    def set_webhook_failure(self, event_id: str, *, fail: bool = True) -> None:
        if fail:
            self._failing_webhooks.add(event_id)
        else:
            self._failing_webhooks.discard(event_id)

    async def query_outcomes(self, query: SoROutcomeQuery) -> Sequence[SoREventPayload]:
        tenant_events = self._outcomes.get(query.tenant_id, [])
        matches = [
            ev
            for ev in tenant_events
            if ev.system_of_record == query.system_of_record
            and (query.correlation_id is None or ev.correlation_id == query.correlation_id)
            and (query.call_id is None or ev.call_id == query.call_id)
            and (
                query.source_record_reference is None
                or ev.source_record_reference == query.source_record_reference
            )
        ]
        matches.sort(key=lambda ev: (ev.effective_at_utc, ev.received_at_utc, ev.event_id))
        return tuple(matches)

    async def get_outcome_by_correlation(
        self,
        *,
        tenant: TenantContext,
        correlation_id: str,
        system_of_record: str,
    ) -> Sequence[SoREventPayload]:
        tenant_events = self._outcomes.get(tenant.tenant_id, [])
        matches = [
            ev
            for ev in tenant_events
            if ev.system_of_record == system_of_record and ev.correlation_id == correlation_id
        ]
        matches.sort(key=lambda ev: (ev.effective_at_utc, ev.received_at_utc, ev.event_id))
        return tuple(matches)

    async def dispatch_webhook(
        self,
        *,
        tenant: TenantContext,
        event: OutboxEvent,
    ) -> WebhookDispatchResult:
        if event.event_id in self._failing_webhooks:
            return WebhookDispatchResult(
                event_id=event.event_id,
                delivered=False,
                http_status=503,
                retryable=True,
                error_code="MOCK_SOR_TEMPORARY_UNAVAILABLE",
            )
        self._dispatched_webhooks.append((tenant.tenant_id, event.event_id))
        return WebhookDispatchResult(
            event_id=event.event_id,
            delivered=True,
            http_status=202,
            retryable=False,
            provider_reference=f"mock_wh_{event.event_id}",
        )
