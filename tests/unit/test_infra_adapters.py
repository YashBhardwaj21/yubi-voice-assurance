from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from src.adapters.outbound.local_bus import LocalEventBus
from src.adapters.outbound.mock_sor import MockSoRConnector
from src.adapters.outbound.observability import LocalTelemetrySink
from src.domain.entities import (
    OutboxEvent,
    QueueBackpressureError,
    SecurityIncidentPacket,
    SoREventPayload,
    SoROutcomeQuery,
    TelemetryRecord,
    TenantContext,
)
from src.domain.enums import OutboxStatus
from src.domain.pii import _VERHOEFF_D, _VERHOEFF_P

ULID_A = "01JGF2Q8S7V4K9M3N6P1R5T2WX"
ULID_B = "01JGF2Q8S7V4K9M3N6P1R5T2WY"
SHA256_A = "a" * 64
T0 = datetime(2026, 12, 4, 10, 0, tzinfo=UTC)


def _make_verhoeff_12(prefix11: str) -> str:
    inv = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return prefix11 + str(inv[c])


def _tenant(ulid: str = ULID_A) -> TenantContext:
    return TenantContext(
        tenant_id=f"ten_{ulid}",
        principal_id="svc_01",
        authenticated_at_utc=T0,
        credential_id="cred_01",
    )


@pytest.mark.asyncio
async def test_local_event_bus_fifo_fanout_backpressure_and_error_isolation() -> None:
    bus = LocalEventBus(max_queue_size=3)
    seen_a: list[int] = []
    seen_b: list[int] = []

    async def handler_a(msg: dict[str, Any]) -> None:
        seen_a.append(int(msg["seq"]))

    async def handler_failing(msg: dict[str, Any]) -> None:
        if msg["seq"] == 2:
            raise RuntimeError("transient error")

    async def handler_b(msg: dict[str, Any]) -> None:
        seen_b.append(int(msg["seq"]))

    bus.subscribe("calls", handler_a)
    bus.subscribe("calls", handler_failing)
    bus.subscribe("calls", handler_b)

    part = f"ten_{ULID_A}:call_{ULID_A}"
    bus.enqueue_message(topic="calls", partition_key=part, payload={"seq": 1})
    bus.enqueue_message(topic="calls", partition_key=part, payload={"seq": 2})
    bus.enqueue_message(topic="calls", partition_key=part, payload={"seq": 3})

    with pytest.raises(QueueBackpressureError):
        bus.enqueue_message(topic="calls", partition_key=part, payload={"seq": 4})

    reports = await bus.drain_topic("calls")
    assert seen_a == [1, 2, 3]
    assert seen_b == [1, 2, 3]
    assert reports[1].failed_handlers == ("handler_1:RuntimeError",)
    assert reports[1].delivered_count == 2

    await bus.publish_wakeup(topic="warm", event_id=f"evt_{ULID_A}")
    assert await bus.wait_for_wakeup(topic="warm", timeout_seconds=0.1) is True
    assert await bus.wait_for_wakeup(topic="warm", timeout_seconds=0.01) is False

    await bus.schedule_deadline(task_id="t1", due_at_utc=T0 + timedelta(minutes=5))
    assert bus.due_deadlines(T0 + timedelta(minutes=1)) == ()
    assert bus.due_deadlines(T0 + timedelta(minutes=6)) == ("t1",)
    await bus.cancel_deadline(task_id="t1")
    assert bus.due_deadlines(T0 + timedelta(minutes=6)) == ()


@pytest.mark.asyncio
async def test_mock_sor_connector_decimal_out_of_order_and_tenant_isolation() -> None:
    sor = MockSoRConnector()
    tenant_a = _tenant(ULID_A)
    tenant_b = _tenant(ULID_B)

    ev_late = SoREventPayload(
        event_id=f"evt_{ULID_B}",
        correlation_id="corr_01JGF2Q8S7V4",
        call_id=f"call_{ULID_A}",
        system_of_record="CBS_LMS",
        outcome_type="PTP_CREATED",
        status="CONFIRMED",
        amount=Decimal("5000.00"),
        currency="INR",
        effective_at_utc=T0 + timedelta(minutes=5),
        received_at_utc=T0 + timedelta(minutes=6),
        source_record_reference="cbs_2",
        payload_sha256=SHA256_A,
    )
    ev_early = ev_late.model_copy(
        update={
            "event_id": f"evt_{ULID_A}",
            "effective_at_utc": T0 + timedelta(minutes=1),
            "source_record_reference": "cbs_1",
        }
    )
    # Register out of order
    sor.register_outcome(tenant_id=tenant_a.tenant_id, payload=ev_late)
    sor.register_outcome(tenant_id=tenant_a.tenant_id, payload=ev_early)

    res_a = await sor.query_outcomes(
        SoROutcomeQuery(
            tenant_id=tenant_a.tenant_id,
            correlation_id="corr_01JGF2Q8S7V4",
            system_of_record="CBS_LMS",
        )
    )
    assert [r.event_id for r in res_a] == [f"evt_{ULID_A}", f"evt_{ULID_B}"]
    assert res_a[1].amount == Decimal("5000.00")

    # Tenant B cannot see Tenant A's SoR outcomes
    res_b = await sor.get_outcome_by_correlation(
        tenant=tenant_b, correlation_id="corr_01JGF2Q8S7V4", system_of_record="CBS_LMS"
    )
    assert len(res_b) == 0

    out_ev = OutboxEvent(
        event_id=f"evt_{ULID_A}",
        tenant_id=tenant_a.tenant_id,
        aggregate_id=f"aud_{ULID_A}",
        event_type="AUDIT_ALERT",
        payload_reference="ref_1",
        payload_sha256=SHA256_A,
        status=OutboxStatus.PENDING,
        created_at_utc=T0,
    )
    wh_ok = await sor.dispatch_webhook(tenant=tenant_a, event=out_ev)
    assert wh_ok.delivered is True

    sor.set_webhook_failure(f"evt_{ULID_A}", fail=True)
    wh_fail = await sor.dispatch_webhook(tenant=tenant_a, event=out_ev)
    assert wh_fail.delivered is False and wh_fail.retryable is True


@pytest.mark.asyncio
async def test_telemetry_sink_metrics_latency_and_zero_pii_scrubbing(tmp_path: Path) -> None:
    log_file = tmp_path / "access.log"
    sink = LocalTelemetrySink(log_file=log_file, incident_dir=tmp_path / "incidents")
    synthetic_nid = _make_verhoeff_12("23456789012")

    await sink.increment_counter(
        name="yvap_requests_total",
        labels={"route": "/v1/calls/audit", "call_id": "call_secret_123", "pan": "ABCDE1234F"},
    )
    assert sink.get_counter("yvap_requests_total", {"route": "/v1/calls/audit"}) == 1

    for lat in [2.0, 4.0, 6.0, 8.0, 10.0, 20.0, 50.0, 100.0]:
        await sink.observe_histogram(
            name="guard_latency_ms", value=lat, labels={"route": "/v1/guard"}
        )
    summary = sink.get_latency_summary("guard_latency_ms", {"route": "/v1/guard"})
    assert summary["count"] == 8.0
    assert summary["p50"] == 8.0
    assert summary["p99"] == 100.0

    leaky_attrs = {
        "raw_text": "Should be dropped entirely",
        "gen_ai.input.messages": "Should be dropped entirely",
        "note": f"PAN ABCDE1234F phone 9876543210 OTP 482910 Aadhaar {synthetic_nid}",
    }
    rec = TelemetryRecord(
        event_name="audit.evaluated",
        tenant_id=f"ten_{ULID_A}",
        correlation_id="corr_01JGF2Q8S7V4",
        attributes=leaky_attrs,
        occurred_at_utc=T0,
    )
    await sink.write_log(rec)
    await sink.emit_span(rec)

    exported = json.dumps({"logs": sink.logs, "spans": sink.spans}) + log_file.read_text(
        encoding="utf-8"
    )
    for forbidden in ("ABCDE1234F", "9876543210", "482910", synthetic_nid, "Should be dropped"):
        assert forbidden not in exported

    pkt_path = await sink.write_incident_packet(
        SecurityIncidentPacket(
            packet_id="pkt_01",
            tenant_id=f"ten_{ULID_A}",
            incident_reference="inc_01",
            incident_classification="HIDDEN_CONTEXT_LEAK",
            detected_at_utc=T0,
            evidence_references=("ev_ref_1",),
            payload_sha256=SHA256_A,
            retention_class="CERT_IN_180D",
        )
    )
    assert Path(pkt_path).is_file()
