"""SQLite WAL authoritative store for LedgerStore, InboxStore, and OutboxStore."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.domain.entities import (
    AuditID,
    AuditQuery,
    CallAuditRecord,
    DeadLetterEvent,
    EventAccountingSnapshot,
    EventID,
    GuardEvaluationResponse,
    IdempotencyConflictError,
    InboxAcceptance,
    InboxClaim,
    InboxMessage,
    OutboxClaim,
    OutboxEvent,
    ReconciliationAlert,
    ReconciliationTask,
    ReviewDecision,
    TenantContext,
    TransactionHandle,
    UtcDatetime,
)
from src.domain.enums import InboxStatus, OutboxStatus


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def compute_audit_record_hash(record: CallAuditRecord) -> str:
    """Compute canonical SHA-256 hash over immutable CallAuditRecord fields + prev_hash."""
    payload = record.model_dump(mode="json")
    payload.pop("record_hash", None)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    prefix = record.prev_hash or ("0" * 64)
    return hashlib.sha256(f"{prefix}|{canonical}".encode()).hexdigest()


class _SqliteTx:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn


class SqliteLedgerStore:
    """SQLite WAL implementation of LedgerStore, InboxStore, and OutboxStore."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = str(db_path)
        self._write_lock = asyncio.Lock()
        self._conn = self._open_connection(self._db_path)
        self._init_schema()

    @staticmethod
    def _open_connection(db_path: str) -> sqlite3.Connection:
        conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS guard_decisions (
                decision_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                directive TEXT NOT NULL,
                policy_bundle_sha256 TEXT NOT NULL,
                request_sha256 TEXT NOT NULL,
                evaluated_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_ledger (
                audit_id TEXT NOT NULL,
                record_version INTEGER NOT NULL,
                tenant_id TEXT NOT NULL,
                call_id TEXT NOT NULL,
                vertical TEXT NOT NULL,
                workflow_id TEXT NOT NULL,
                lifecycle_status TEXT NOT NULL,
                aggregate_outcome TEXT NOT NULL,
                partition_key TEXT NOT NULL,
                sequence_in_partition INTEGER NOT NULL,
                prev_hash TEXT,
                record_hash TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (tenant_id, audit_id, record_version),
                UNIQUE (tenant_id, partition_key, sequence_in_partition)
            );

            CREATE TABLE IF NOT EXISTS review_decisions (
                review_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                audit_id TEXT NOT NULL,
                disposition TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reconciliation_tasks (
                task_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                audit_id TEXT NOT NULL,
                call_id TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (tenant_id, task_id)
            );

            CREATE TABLE IF NOT EXISTS reconciliation_alerts (
                alert_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                status TEXT NOT NULL,
                opened_at_utc TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inbox_events (
                tenant_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                payload_reference TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                received_at_utc TEXT NOT NULL,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                available_at_utc TEXT NOT NULL,
                claimed_by TEXT,
                lease_expires_at_utc TEXT,
                result_reference TEXT,
                last_error_code TEXT,
                last_error_detail TEXT,
                PRIMARY KEY (tenant_id, event_id),
                UNIQUE (tenant_id, idempotency_key)
            );

            CREATE TABLE IF NOT EXISTS outbox_events (
                tenant_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                aggregate_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_reference TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                next_attempt_at_utc TEXT,
                claimed_by TEXT,
                lease_expires_at_utc TEXT,
                provider_reference TEXT,
                last_error_code TEXT,
                PRIMARY KEY (tenant_id, event_id)
            );

            CREATE TABLE IF NOT EXISTS dlq_events (
                dlq_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                source_queue TEXT NOT NULL,
                error_code TEXT NOT NULL,
                redacted_error_detail TEXT NOT NULL,
                attempt_count INTEGER NOT NULL,
                first_failed_at_utc TEXT NOT NULL,
                last_failed_at_utc TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                replay_status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS accounting_counters (
                tenant_id TEXT PRIMARY KEY,
                deduplicated_count INTEGER NOT NULL DEFAULT 0
            );
            """
        )

    def close(self) -> None:
        self._conn.close()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[TransactionHandle]:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield TransactionHandle(_SqliteTx(self._conn))
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    # ---------- LedgerStore ----------

    async def append_guard_decision(
        self, decision: GuardEvaluationResponse, *, tenant: TenantContext
    ) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO guard_decisions (
                        decision_id, tenant_id, directive, policy_bundle_sha256,
                        request_sha256, evaluated_at_utc, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.decision_id,
                        tenant.tenant_id,
                        decision.directive.value,
                        decision.policy_bundle_sha256,
                        decision.request_sha256,
                        _iso_utc(decision.evaluated_at_utc),
                        decision.model_dump_json(),
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def append_audit(self, tx: TransactionHandle, record: CallAuditRecord) -> None:
        if not isinstance(tx, _SqliteTx):
            raise TypeError("Invalid SQLite transaction handle")
        tx.conn.execute(
            """
            INSERT INTO audit_ledger (
                audit_id, record_version, tenant_id, call_id, vertical, workflow_id,
                lifecycle_status, aggregate_outcome, partition_key, sequence_in_partition,
                prev_hash, record_hash, created_at_utc, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.audit_id,
                record.record_version,
                record.tenant_id,
                record.call_id,
                record.vertical.value,
                record.workflow_id,
                record.lifecycle_status.value,
                record.aggregate_outcome.value,
                record.partition_key,
                record.sequence_in_partition,
                record.prev_hash,
                record.record_hash,
                _iso_utc(record.created_at_utc),
                record.model_dump_json(),
            ),
        )

    async def append_reconciliation_task(
        self, tx: TransactionHandle, task: ReconciliationTask
    ) -> None:
        if not isinstance(tx, _SqliteTx):
            raise TypeError("Invalid SQLite transaction handle")
        tx.conn.execute(
            """
            INSERT OR REPLACE INTO reconciliation_tasks (
                task_id, tenant_id, audit_id, call_id, status, updated_at_utc, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task.task_id,
                task.tenant_id,
                task.audit_id,
                task.call_id,
                task.status.value,
                _iso_utc(task.last_checked_at_utc or task.opened_at_utc),
                task.model_dump_json(),
            ),
        )

    async def append_reconciliation_transition(
        self,
        tx: TransactionHandle,
        task: ReconciliationTask,
        alert: ReconciliationAlert | None = None,
    ) -> None:
        if not isinstance(tx, _SqliteTx):
            raise TypeError("Invalid SQLite transaction handle")
        await self.append_reconciliation_task(tx, task)
        if alert is not None:
            tx.conn.execute(
                """
                INSERT INTO reconciliation_alerts (
                    alert_id, tenant_id, task_id, status, opened_at_utc, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.tenant_id,
                    alert.task_id,
                    alert.status.value,
                    _iso_utc(alert.opened_at_utc),
                    alert.model_dump_json(),
                ),
            )

    async def get_audit(
        self, *, tenant: TenantContext, audit_id: AuditID
    ) -> CallAuditRecord | None:
        row = self._conn.execute(
            """
            SELECT payload_json FROM audit_ledger
            WHERE tenant_id = ? AND audit_id = ?
            ORDER BY record_version DESC
            LIMIT 1
            """,
            (tenant.tenant_id, audit_id),
        ).fetchone()
        if row is None:
            return None
        return CallAuditRecord.model_validate_json(row["payload_json"])

    async def query_audits(
        self, *, tenant: TenantContext, query: AuditQuery
    ) -> tuple[Sequence[CallAuditRecord], int]:
        clauses = ["tenant_id = ?"]
        params: list[Any] = [tenant.tenant_id]
        if query.vertical is not None:
            clauses.append("vertical = ?")
            params.append(query.vertical.value)
        if query.outcome is not None:
            clauses.append("aggregate_outcome = ?")
            params.append(query.outcome.value)
        if query.lifecycle_status is not None:
            clauses.append("lifecycle_status = ?")
            params.append(query.lifecycle_status.value)
        if query.workflow_id is not None:
            clauses.append("workflow_id = ?")
            params.append(query.workflow_id)
        where_sql = " AND ".join(clauses)

        total_row = self._conn.execute(
            f"SELECT COUNT(*) AS cnt FROM audit_ledger WHERE {where_sql}",  # noqa: S608
            params,
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = self._conn.execute(
            f"""
            SELECT payload_json FROM audit_ledger
            WHERE {where_sql}
            ORDER BY created_at_utc DESC, audit_id ASC
            LIMIT ? OFFSET ?
            """,  # noqa: S608
            [*params, query.limit, query.offset],
        ).fetchall()
        records = tuple(CallAuditRecord.model_validate_json(r["payload_json"]) for r in rows)
        return records, total

    async def append_review_decision(self, decision: ReviewDecision) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO review_decisions (
                        review_id, tenant_id, audit_id, disposition, created_at_utc, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.review_id,
                        decision.tenant_id,
                        decision.audit_id,
                        decision.disposition.value,
                        _iso_utc(decision.created_at_utc),
                        decision.model_dump_json(),
                    ),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def query_review_decisions(
        self, *, tenant: TenantContext, audit_id: AuditID | None = None
    ) -> Sequence[ReviewDecision]:
        if audit_id is not None:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM review_decisions
                WHERE tenant_id = ? AND audit_id = ?
                ORDER BY created_at_utc ASC, review_id ASC
                """,
                (tenant.tenant_id, audit_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM review_decisions
                WHERE tenant_id = ?
                ORDER BY created_at_utc ASC, review_id ASC
                """,
                (tenant.tenant_id,),
            ).fetchall()
        return tuple(ReviewDecision.model_validate_json(r["payload_json"]) for r in rows)

    async def get_partition_head(self, *, tenant_id: str, partition_key: str) -> str | None:
        row = self._conn.execute(
            """
            SELECT record_hash FROM audit_ledger
            WHERE tenant_id = ? AND partition_key = ?
            ORDER BY sequence_in_partition DESC
            LIMIT 1
            """,
            (tenant_id, partition_key),
        ).fetchone()
        return str(row["record_hash"]) if row else None

    async def verify_partition(self, *, tenant: TenantContext, partition_key: str) -> bool:
        rows = self._conn.execute(
            """
            SELECT sequence_in_partition, prev_hash, record_hash, payload_json
            FROM audit_ledger
            WHERE tenant_id = ? AND partition_key = ?
            ORDER BY sequence_in_partition ASC
            """,
            (tenant.tenant_id, partition_key),
        ).fetchall()
        expected_prev: str | None = None
        expected_seq = 1
        for row in rows:
            if int(row["sequence_in_partition"]) != expected_seq:
                return False
            if row["prev_hash"] != expected_prev:
                return False
            rec = CallAuditRecord.model_validate_json(row["payload_json"])
            if rec.record_hash != row["record_hash"] or rec.prev_hash != expected_prev:
                return False
            if compute_audit_record_hash(rec) != row["record_hash"]:
                return False
            expected_prev = str(row["record_hash"])
            expected_seq += 1
        return True

    async def export_jsonl(self, *, tenant: TenantContext) -> bytes:
        rows = self._conn.execute(
            """
            SELECT payload_json FROM audit_ledger
            WHERE tenant_id = ?
            ORDER BY partition_key ASC, sequence_in_partition ASC
            """,
            (tenant.tenant_id,),
        ).fetchall()
        lines = [str(r["payload_json"]) for r in rows]
        return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

    # ---------- InboxStore ----------

    async def accept_event(self, message: InboxMessage) -> InboxAcceptance:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute(
                    """
                    SELECT event_id, payload_sha256, status, result_reference
                    FROM inbox_events
                    WHERE tenant_id = ? AND (idempotency_key = ? OR event_id = ?)
                    LIMIT 1
                    """,
                    (message.tenant_id, message.idempotency_key, message.event_id),
                ).fetchone()
                if existing is not None:
                    if existing["payload_sha256"] != message.payload_sha256:
                        raise IdempotencyConflictError(
                            "Idempotency key reused with different payload hash"
                        )
                    self._conn.execute(
                        """
                        INSERT INTO accounting_counters (tenant_id, deduplicated_count)
                        VALUES (?, 1)
                        ON CONFLICT(tenant_id) DO UPDATE SET
                        deduplicated_count = deduplicated_count + 1
                        """,
                        (message.tenant_id,),
                    )
                    self._conn.execute("COMMIT;")
                    return InboxAcceptance(
                        event_id=existing["event_id"],
                        accepted=True,
                        duplicate=True,
                        status=InboxStatus.DEDUPLICATED,
                        existing_reference=existing["result_reference"],
                    )

                self._conn.execute(
                    """
                    INSERT INTO inbox_events (
                        tenant_id, event_id, idempotency_key, endpoint, payload_reference,
                        payload_sha256, status, received_at_utc, attempt_count, available_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        message.tenant_id,
                        message.event_id,
                        message.idempotency_key,
                        message.endpoint,
                        message.payload_reference,
                        message.payload_sha256,
                        InboxStatus.QUEUED.value,
                        _iso_utc(message.received_at_utc),
                        message.attempt_count,
                        _iso_utc(message.available_at_utc),
                    ),
                )
                self._conn.execute("COMMIT;")
                return InboxAcceptance(
                    event_id=message.event_id,
                    accepted=True,
                    duplicate=False,
                    status=InboxStatus.QUEUED,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def claim_batch(self, *, worker_id: str, limit: int, lease: timedelta) -> InboxClaim:
        now = datetime.now(UTC)
        lease_exp = now + lease
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = self._conn.execute(
                    """
                    SELECT * FROM inbox_events
                    WHERE status IN ('QUEUED', 'RETRY_SCHEDULED')
                      AND available_at_utc <= ?
                    ORDER BY received_at_utc ASC
                    LIMIT ?
                    """,
                    (_iso_utc(now), limit),
                ).fetchall()
                claimed: list[InboxMessage] = []
                for r in rows:
                    self._conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = ?, claimed_by = ?, lease_expires_at_utc = ?,
                            attempt_count = attempt_count + 1
                        WHERE tenant_id = ? AND event_id = ?
                        """,
                        (
                            InboxStatus.PROCESSING.value,
                            worker_id,
                            _iso_utc(lease_exp),
                            r["tenant_id"],
                            r["event_id"],
                        ),
                    )
                    claimed.append(
                        InboxMessage(
                            event_id=r["event_id"],
                            tenant_id=r["tenant_id"],
                            idempotency_key=r["idempotency_key"],
                            endpoint=r["endpoint"],
                            payload_reference=r["payload_reference"],
                            payload_sha256=r["payload_sha256"],
                            status=InboxStatus.PROCESSING,
                            received_at_utc=r["received_at_utc"],
                            attempt_count=int(r["attempt_count"]) + 1,
                            available_at_utc=r["available_at_utc"],
                            claimed_by=worker_id,
                            lease_expires_at_utc=lease_exp,
                        )
                    )
                self._conn.execute("COMMIT;")
                return InboxClaim(
                    messages=tuple(claimed),
                    worker_id=worker_id,
                    lease_expires_at_utc=lease_exp,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def mark_processed(
        self, *, tenant_id: str, event_id: EventID, result_reference: str
    ) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    UPDATE inbox_events
                    SET status = ?, result_reference = ?, claimed_by = NULL,
                        lease_expires_at_utc = NULL
                    WHERE tenant_id = ? AND event_id = ?
                    """,
                    (InboxStatus.PROCESSED.value, result_reference, tenant_id, event_id),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def schedule_retry(
        self,
        *,
        tenant_id: str,
        event_id: EventID,
        available_at_utc: UtcDatetime | None = None,
        next_attempt_at_utc: UtcDatetime | None = None,
        error_code: str,
        redacted_error_detail: str = "",
    ) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                if available_at_utc is not None:
                    self._conn.execute(
                        """
                        UPDATE inbox_events
                        SET status = ?, available_at_utc = ?, last_error_code = ?,
                            last_error_detail = ?, claimed_by = NULL, lease_expires_at_utc = NULL
                        WHERE tenant_id = ? AND event_id = ?
                        """,
                        (
                            InboxStatus.RETRY_SCHEDULED.value,
                            _iso_utc(available_at_utc),
                            error_code,
                            redacted_error_detail,
                            tenant_id,
                            event_id,
                        ),
                    )
                elif next_attempt_at_utc is not None:
                    self._conn.execute(
                        """
                        UPDATE outbox_events
                        SET status = ?, next_attempt_at_utc = ?, last_error_code = ?,
                            claimed_by = NULL, lease_expires_at_utc = NULL
                        WHERE tenant_id = ? AND event_id = ?
                        """,
                        (
                            OutboxStatus.RETRY_SCHEDULED.value,
                            _iso_utc(next_attempt_at_utc),
                            error_code,
                            tenant_id,
                            event_id,
                        ),
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def move_to_dlq(self, event: DeadLetterEvent) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    INSERT INTO dlq_events (
                        dlq_id, tenant_id, event_id, source_queue, error_code,
                        redacted_error_detail, attempt_count, first_failed_at_utc,
                        last_failed_at_utc, payload_sha256, replay_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.dlq_id,
                        event.tenant_id,
                        event.event_id,
                        event.source_queue,
                        event.error_code,
                        event.redacted_error_detail,
                        event.attempt_count,
                        _iso_utc(event.first_failed_at_utc),
                        _iso_utc(event.last_failed_at_utc),
                        event.payload_sha256,
                        event.replay_status,
                    ),
                )
                if event.source_queue == "outbox":
                    self._conn.execute(
                        "UPDATE outbox_events SET status = ? WHERE tenant_id = ? AND event_id = ?",
                        (OutboxStatus.DLQ.value, event.tenant_id, event.event_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE inbox_events SET status = ? WHERE tenant_id = ? AND event_id = ?",
                        (InboxStatus.DLQ.value, event.tenant_id, event.event_id),
                    )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def get_accounting_snapshot(self, *, tenant: TenantContext) -> EventAccountingSnapshot:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM inbox_events WHERE tenant_id = ? GROUP BY status",
            (tenant.tenant_id,),
        ).fetchall()
        counts = {str(r["status"]): int(r["cnt"]) for r in rows}
        dedup_row = self._conn.execute(
            "SELECT deduplicated_count FROM accounting_counters WHERE tenant_id = ?",
            (tenant.tenant_id,),
        ).fetchone()
        dedup = int(dedup_row["deduplicated_count"]) if dedup_row else 0

        processed = counts.get(InboxStatus.PROCESSED.value, 0)
        rejected = counts.get(InboxStatus.REJECTED.value, 0)
        dlq = counts.get(InboxStatus.DLQ.value, 0)
        in_flight = (
            counts.get(InboxStatus.RECEIVED.value, 0)
            + counts.get(InboxStatus.QUEUED.value, 0)
            + counts.get(InboxStatus.PROCESSING.value, 0)
            + counts.get(InboxStatus.RETRY_SCHEDULED.value, 0)
        )
        received = processed + dedup + rejected + dlq + in_flight
        return EventAccountingSnapshot(
            received=received,
            processed=processed,
            deduplicated=dedup,
            rejected_invalid=rejected,
            dead_lettered=dlq,
            in_flight=in_flight,
            captured_at_utc=datetime.now(UTC),
        )

    async def get_dlq_event(
        self, *, tenant: TenantContext, dlq_id: str
    ) -> DeadLetterEvent | None:
        row = self._conn.execute(
            "SELECT * FROM dlq_events WHERE tenant_id = ? AND dlq_id = ?",
            (tenant.tenant_id, dlq_id),
        ).fetchone()
        if row is None:
            return None
        return DeadLetterEvent(
            dlq_id=row["dlq_id"],
            tenant_id=row["tenant_id"],
            event_id=row["event_id"],
            source_queue=row["source_queue"],
            error_code=row["error_code"],
            redacted_error_detail=row["redacted_error_detail"],
            attempt_count=int(row["attempt_count"]),
            first_failed_at_utc=row["first_failed_at_utc"],
            last_failed_at_utc=row["last_failed_at_utc"],
            payload_sha256=row["payload_sha256"],
            replay_status=row["replay_status"],
        )

    async def replay_dlq(
        self, *, tenant: TenantContext, dlq_id: str, replay_attempt_id: str
    ) -> InboxAcceptance:
        dlq = await self.get_dlq_event(tenant=tenant, dlq_id=dlq_id)
        if dlq is None:
            raise KeyError(f"DLQ event not found: {dlq_id}")
        now = datetime.now(UTC)
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    UPDATE inbox_events
                    SET status = ?, available_at_utc = ?, claimed_by = NULL,
                        lease_expires_at_utc = NULL
                    WHERE tenant_id = ? AND event_id = ?
                    """,
                    (InboxStatus.QUEUED.value, _iso_utc(now), tenant.tenant_id, dlq.event_id),
                )
                self._conn.execute(
                    "UPDATE dlq_events SET replay_status = 'REPLAY_REQUESTED' "
                    "WHERE tenant_id = ? AND dlq_id = ?",
                    (tenant.tenant_id, dlq_id),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
        return InboxAcceptance(
            event_id=dlq.event_id,
            accepted=True,
            duplicate=False,
            status=InboxStatus.QUEUED,
            existing_reference=replay_attempt_id,
        )

    async def mark_dlq_replayed(
        self, *, tenant: TenantContext, dlq_id: str, replay_event_id: EventID
    ) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    "UPDATE dlq_events SET replay_status = 'REPLAYED' "
                    "WHERE tenant_id = ? AND dlq_id = ?",
                    (tenant.tenant_id, dlq_id),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    # ---------- OutboxStore ----------

    async def enqueue(self, tx: TransactionHandle, event: OutboxEvent) -> None:
        if not isinstance(tx, _SqliteTx):
            raise TypeError("Invalid SQLite transaction handle")
        tx.conn.execute(
            """
            INSERT INTO outbox_events (
                tenant_id, event_id, aggregate_id, event_type, payload_reference,
                payload_sha256, status, created_at_utc, attempt_count, next_attempt_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.tenant_id,
                event.event_id,
                event.aggregate_id,
                event.event_type,
                event.payload_reference,
                event.payload_sha256,
                event.status.value,
                _iso_utc(event.created_at_utc),
                event.attempt_count,
                _iso_utc(event.next_attempt_at_utc) if event.next_attempt_at_utc else None,
            ),
        )

    async def claim_outbox_batch(
        self, *, worker_id: str, limit: int, lease: timedelta
    ) -> OutboxClaim:
        now = datetime.now(UTC)
        lease_exp = now + lease
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = self._conn.execute(
                    """
                    SELECT * FROM outbox_events
                    WHERE status IN ('PENDING', 'RETRY_SCHEDULED')
                      AND (next_attempt_at_utc IS NULL OR next_attempt_at_utc <= ?)
                    ORDER BY created_at_utc ASC
                    LIMIT ?
                    """,
                    (_iso_utc(now), limit),
                ).fetchall()
                claimed: list[OutboxEvent] = []
                for r in rows:
                    self._conn.execute(
                        """
                        UPDATE outbox_events
                        SET status = ?, claimed_by = ?, lease_expires_at_utc = ?,
                            attempt_count = attempt_count + 1
                        WHERE tenant_id = ? AND event_id = ?
                        """,
                        (
                            OutboxStatus.CLAIMED.value,
                            worker_id,
                            _iso_utc(lease_exp),
                            r["tenant_id"],
                            r["event_id"],
                        ),
                    )
                    claimed.append(
                        OutboxEvent(
                            event_id=r["event_id"],
                            tenant_id=r["tenant_id"],
                            aggregate_id=r["aggregate_id"],
                            event_type=r["event_type"],
                            payload_reference=r["payload_reference"],
                            payload_sha256=r["payload_sha256"],
                            status=OutboxStatus.CLAIMED,
                            created_at_utc=r["created_at_utc"],
                            attempt_count=int(r["attempt_count"]) + 1,
                            next_attempt_at_utc=r["next_attempt_at_utc"],
                            claimed_by=worker_id,
                            lease_expires_at_utc=lease_exp,
                        )
                    )
                self._conn.execute("COMMIT;")
                return OutboxClaim(
                    events=tuple(claimed),
                    worker_id=worker_id,
                    lease_expires_at_utc=lease_exp,
                )
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def mark_dispatched(
        self, *, tenant_id: str, event_id: EventID, provider_reference: str | None = None
    ) -> None:
        async with self._write_lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                self._conn.execute(
                    """
                    UPDATE outbox_events
                    SET status = ?, provider_reference = ?, claimed_by = NULL,
                        lease_expires_at_utc = NULL
                    WHERE tenant_id = ? AND event_id = ?
                    """,
                    (OutboxStatus.DISPATCHED.value, provider_reference, tenant_id, event_id),
                )
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    async def get_pending_count(self, *, tenant: TenantContext) -> int:
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM outbox_events
            WHERE tenant_id = ? AND status IN ('PENDING', 'CLAIMED', 'RETRY_SCHEDULED')
            """,
            (tenant.tenant_id,),
        ).fetchone()
        return int(row["cnt"]) if row else 0


class SqliteOutboxAdapter:
    """OutboxStore view backed by SqliteLedgerStore for exact Port signature parity."""

    def __init__(self, store: SqliteLedgerStore) -> None:
        self._store = store

    async def enqueue(self, tx: TransactionHandle, event: OutboxEvent) -> None:
        await self._store.enqueue(tx, event)

    async def claim_batch(self, *, worker_id: str, limit: int, lease: timedelta) -> OutboxClaim:
        return await self._store.claim_outbox_batch(worker_id=worker_id, limit=limit, lease=lease)

    async def mark_dispatched(
        self, *, tenant_id: str, event_id: EventID, provider_reference: str | None = None
    ) -> None:
        await self._store.mark_dispatched(
            tenant_id=tenant_id, event_id=event_id, provider_reference=provider_reference
        )

    async def schedule_retry(
        self,
        *,
        tenant_id: str,
        event_id: EventID,
        next_attempt_at_utc: UtcDatetime,
        error_code: str,
    ) -> None:
        await self._store.schedule_retry(
            tenant_id=tenant_id,
            event_id=event_id,
            next_attempt_at_utc=next_attempt_at_utc,
            error_code=error_code,
        )

    async def move_to_dlq(self, event: DeadLetterEvent) -> None:
        await self._store.move_to_dlq(event)

    async def get_pending_count(self, *, tenant: TenantContext) -> int:
        return await self._store.get_pending_count(tenant=tenant)
