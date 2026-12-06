"""Module 30: OTLP JSON trace adapter mapping spans to canonical YVAP stream events."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from src.application.ingestion_service import IngestionService
from src.domain.entities import (
    CorrelationID,
    OTelAcceptedResponse,
    StreamEventIngress,
    TenantContext,
    TurnEvent,
)
from src.domain.enums import Speaker

_CALL_ID_RE = re.compile(r"^call_[0-9A-HJKMNP-TV-Z]{26}$")
_EVENT_ID_RE = re.compile(r"^evt_[0-9A-HJKMNP-TV-Z]{26}$")


def _attrs_to_dict(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return raw_attrs
    if not isinstance(raw_attrs, list):
        return {}
    out: dict[str, Any] = {}
    for entry in raw_attrs:
        if not isinstance(entry, dict):
            continue
        key = entry.get("key")
        val_obj = entry.get("value")
        if not isinstance(key, str) or not isinstance(val_obj, dict):
            continue
        if "stringValue" in val_obj:
            out[key] = val_obj["stringValue"]
        elif "intValue" in val_obj:
            out[key] = int(val_obj["intValue"])
        elif "doubleValue" in val_obj:
            out[key] = float(val_obj["doubleValue"])
        elif "boolValue" in val_obj:
            out[key] = bool(val_obj["boolValue"])
    return out


def _ns_to_utc(ns_raw: Any) -> datetime | None:
    if ns_raw is None:
        return None
    try:
        ns_int = int(ns_raw)
    except (TypeError, ValueError):
        return None
    if ns_int <= 0:
        return None
    return datetime.fromtimestamp(ns_int / 1_000_000_000, tz=UTC)


async def ingest_otlp_traces(
    *,
    payload: dict[str, Any],
    tenant: TenantContext,
    correlation_id: CorrelationID,
    ingestion_service: IngestionService,
) -> OTelAcceptedResponse:
    """Parse OTLP JSON resourceSpans and ingest valid spans without fabricating attributes."""
    accepted = 0
    deduplicated = 0
    rejected = 0
    dead_lettered = 0

    resource_spans = payload.get("resourceSpans")
    if not isinstance(resource_spans, list):
        return OTelAcceptedResponse(
            accepted_spans=0,
            deduplicated_spans=0,
            rejected_spans=1,
            dead_lettered_spans=0,
            correlation_id=correlation_id,
            accepted_at_utc=datetime.now(UTC),
        )

    for res_block in resource_spans:
        if not isinstance(res_block, dict):
            rejected += 1
            continue
        scope_spans = res_block.get("scopeSpans") or []
        if not isinstance(scope_spans, list):
            rejected += 1
            continue
        for scope_block in scope_spans:
            if not isinstance(scope_block, dict):
                rejected += 1
                continue
            spans = scope_block.get("spans") or []
            if not isinstance(spans, list):
                rejected += 1
                continue
            for span in spans:
                if not isinstance(span, dict):
                    rejected += 1
                    continue
                attrs = _attrs_to_dict(span.get("attributes"))
                call_id = attrs.get("yvap.call_id")
                event_id = attrs.get("yvap.event_id")
                occurred_at = _ns_to_utc(span.get("startTimeUnixNano"))
                if (
                    not isinstance(call_id, str)
                    or not _CALL_ID_RE.match(call_id)
                    or not isinstance(event_id, str)
                    or not _EVENT_ID_RE.match(event_id)
                    or occurred_at is None
                ):
                    rejected += 1
                    continue

                speaker_raw = str(attrs.get("yvap.speaker", "system")).lower()
                try:
                    speaker = Speaker(speaker_raw)
                except ValueError:
                    speaker = Speaker.SYSTEM

                seq_no = int(attrs.get("yvap.sequence_no", 0))
                text_val = attrs.get("yvap.turn_text")
                turn = TurnEvent(
                    event_id=event_id,
                    call_id=call_id,
                    sequence_no=max(0, seq_no),
                    speaker=speaker,
                    occurred_at_utc=occurred_at,
                    text=str(text_val) if text_val is not None else None,
                    language=str(attrs.get("yvap.language", "en")),
                )
                stream_event = StreamEventIngress(
                    event_id=event_id,
                    call_id=call_id,
                    correlation_id=str(attrs.get("yvap.correlation_id", correlation_id)),
                    event_type="TURN",
                    occurred_at_utc=occurred_at,
                    turn=turn,
                )
                try:
                    resp, _ev = await ingestion_service.ingest_stream_event(
                        stream_event,
                        tenant=tenant,
                        idempotency_key=f"otel_{event_id}",
                    )
                    if resp.duplicate:
                        deduplicated += 1
                    else:
                        accepted += 1
                except Exception:
                    dead_lettered += 1

    return OTelAcceptedResponse(
        accepted_spans=accepted,
        deduplicated_spans=deduplicated,
        rejected_spans=rejected,
        dead_lettered_spans=dead_lettered,
        correlation_id=correlation_id,
        accepted_at_utc=datetime.now(UTC),
    )
