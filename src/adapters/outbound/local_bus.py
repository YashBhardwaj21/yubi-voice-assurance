"""Local bounded asyncio EventBus with partition FIFO ordering and deadline scheduling."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from src.domain.entities import DomainModel, EventID, QueueBackpressureError, UtcDatetime

MessageHandler = Callable[[dict[str, Any]], Awaitable[None]]


class DeliveryReport(DomainModel):
    topic: str
    partition_key: str
    delivered_count: int
    failed_handlers: tuple[str, ...]


class LocalEventBus:
    """In-process bounded EventBus implementing the EventBus Port."""

    def __init__(self, *, max_queue_size: int = 10_000) -> None:
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be positive")
        self._max_queue_size = max_queue_size
        self._wakeups: dict[str, asyncio.Queue[EventID]] = {}
        self._deadlines: dict[str, datetime] = {}
        self._subscribers: dict[str, list[MessageHandler]] = defaultdict(list)
        self._partition_queues: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
        self._total_queued = 0

    def _get_wakeup_queue(self, topic: str) -> asyncio.Queue[EventID]:
        if topic not in self._wakeups:
            self._wakeups[topic] = asyncio.Queue(maxsize=self._max_queue_size)
        return self._wakeups[topic]

    async def publish_wakeup(self, *, topic: str, event_id: EventID) -> None:
        q = self._get_wakeup_queue(topic)
        try:
            q.put_nowait(event_id)
        except asyncio.QueueFull as exc:
            raise QueueBackpressureError(f"EventBus wake-up queue full for topic {topic}") from exc

    async def wait_for_wakeup(self, *, topic: str, timeout_seconds: float) -> bool:
        q = self._get_wakeup_queue(topic)
        try:
            await asyncio.wait_for(q.get(), timeout=timeout_seconds)
            q.task_done()
            return True
        except TimeoutError:
            return False

    async def schedule_deadline(self, *, task_id: str, due_at_utc: UtcDatetime) -> None:
        self._deadlines[task_id] = due_at_utc

    async def cancel_deadline(self, *, task_id: str) -> None:
        self._deadlines.pop(task_id, None)

    def due_deadlines(self, now_utc: datetime) -> tuple[str, ...]:
        return tuple(
            sorted(tid for tid, due in self._deadlines.items() if due <= now_utc)
        )

    def subscribe(self, topic: str, handler: MessageHandler) -> None:
        self._subscribers[topic].append(handler)

    def enqueue_message(
        self, *, topic: str, partition_key: str, payload: dict[str, Any]
    ) -> None:
        if self._total_queued >= self._max_queue_size:
            raise QueueBackpressureError(
                f"LocalEventBus capacity {self._max_queue_size} exhausted"
            )
        self._partition_queues[(topic, partition_key)].append(dict(payload))
        self._total_queued += 1

    async def drain_topic(self, topic: str) -> list[DeliveryReport]:
        """Deliver queued messages in per-partition FIFO order with isolated handler errors."""
        reports: list[DeliveryReport] = []
        matching_keys = sorted(k for k in self._partition_queues if k[0] == topic)
        handlers = list(self._subscribers.get(topic, ()))

        for key in matching_keys:
            queue = self._partition_queues[key]
            while queue:
                msg = queue.popleft()
                self._total_queued = max(0, self._total_queued - 1)
                delivered = 0
                failed: list[str] = []
                for idx, handler in enumerate(handlers):
                    try:
                        await handler(msg)
                        delivered += 1
                    except Exception as exc:  # noqa: BLE001
                        failed.append(f"handler_{idx}:{type(exc).__name__}")
                reports.append(
                    DeliveryReport(
                        topic=topic,
                        partition_key=key[1],
                        delivered_count=delivered,
                        failed_handlers=tuple(failed),
                    )
                )
        return reports
