"""PII-safe local TelemetrySink with structured logs, offline spans, and Prometheus metrics."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.domain.entities import SecurityIncidentPacket, TelemetryRecord
from src.domain.pii import detect_pii_in_text, redact_text

_FORBIDDEN_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.client.inference.operation.details",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "raw_text",
        "transcript",
        "text",
        "customer_name",
        "phone",
        "pan",
        "otp",
        "bank_account",
        "account_number",
        "aadhaar",
        "secret",
        "password",
    }
)

_ALLOWED_LABEL_KEYS: frozenset[str] = frozenset(
    {"route", "vertical", "outcome", "severity", "status_class", "error_code", "component"}
)


def _scrub_value(val: Any) -> Any:
    if isinstance(val, str):
        findings = detect_pii_in_text(val)
        if not findings:
            return val
        return redact_text(val, findings, lambda cls, _: "redacted")
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, list):
        return [_scrub_value(v) for v in val]
    if isinstance(val, dict):
        return _scrub_attributes(val)
    return "[DROPPED_UNCLASSIFIED]"


def _scrub_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in attrs.items():
        if k.lower() in _FORBIDDEN_ATTR_KEYS:
            continue
        clean[k] = _scrub_value(v)
    return clean


def _sanitize_labels(labels: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
    if not labels:
        return ()
    return tuple(
        sorted((k, str(v)[:64]) for k, v in labels.items() if k in _ALLOWED_LABEL_KEYS)
    )


class LocalTelemetrySink:
    """Offline TelemetrySink enforcing zero-PII scrubbing and bounded-cardinality metrics."""

    def __init__(
        self,
        *,
        log_file: Path | None = None,
        incident_dir: Path | None = None,
    ) -> None:
        self._log_file = log_file
        self._incident_dir = incident_dir
        self._logs: list[dict[str, Any]] = []
        self._spans: list[dict[str, Any]] = []
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = defaultdict(int)
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = defaultdict(
            list
        )

    @property
    def logs(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._logs)

    @property
    def spans(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._spans)

    async def write_log(self, record: TelemetryRecord) -> None:
        entry = {
            "event_name": record.event_name,
            "tenant_id": record.tenant_id,
            "correlation_id": record.correlation_id,
            "attributes": _scrub_attributes(record.attributes),
            "occurred_at_utc": record.occurred_at_utc.isoformat(),
        }
        self._logs.append(entry)
        if self._log_file is not None:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            with self._log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")

    async def increment_counter(
        self,
        *,
        name: str,
        value: int = 1,
        labels: dict[str, str] | None = None,
    ) -> None:
        key = (name, _sanitize_labels(labels))
        self._counters[key] += value

    async def observe_histogram(
        self,
        *,
        name: str,
        value: float,
        labels: dict[str, str] | None = None,
    ) -> None:
        key = (name, _sanitize_labels(labels))
        self._histograms[key].append(float(value))

    async def emit_span(self, record: TelemetryRecord) -> None:
        span = {
            "span_name": record.event_name,
            "tenant_id": record.tenant_id,
            "correlation_id": record.correlation_id,
            "attributes": _scrub_attributes(record.attributes),
            "occurred_at_utc": record.occurred_at_utc.isoformat(),
        }
        self._spans.append(span)

    async def write_incident_packet(self, packet: SecurityIncidentPacket) -> str:
        payload = packet.model_dump_json(indent=2)
        if self._incident_dir is not None:
            self._incident_dir.mkdir(parents=True, exist_ok=True)
            out_path = self._incident_dir / f"{packet.packet_id}.json"
            out_path.write_text(payload, encoding="utf-8")
            return str(out_path)
        return f"memory://incident/{packet.packet_id}"

    def get_counter(self, name: str, labels: dict[str, str] | None = None) -> int:
        return self._counters.get((name, _sanitize_labels(labels)), 0)

    def get_latency_summary(
        self, name: str, labels: dict[str, str] | None = None
    ) -> dict[str, float]:
        vals = sorted(self._histograms.get((name, _sanitize_labels(labels)), ()))
        if not vals:
            return {"count": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}

        def _pct(p: float) -> float:
            idx = max(0, min(len(vals) - 1, math.ceil(p * len(vals)) - 1))
            return vals[idx]

        return {
            "count": float(len(vals)),
            "p50": _pct(0.50),
            "p95": _pct(0.95),
            "p99": _pct(0.99),
        }
