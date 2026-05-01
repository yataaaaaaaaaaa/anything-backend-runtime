from __future__ import annotations

from dataclasses import dataclass, field
from queue import Empty, Queue
from threading import Event
from typing import Any, Iterator
from uuid import uuid4

from .events import BackendEvent
from .errors import BackendClosed
from .schemas import JobStatus, RuntimeKind


@dataclass(slots=True)
class BackendJob:
    kind: RuntimeKind
    request: Any
    event_queue_maxsize: int = 0
    id: str = field(default_factory=lambda: uuid4().hex)
    status: JobStatus = JobStatus.QUEUED
    abort_event: Event = field(default_factory=Event)
    events: Queue[BackendEvent] = field(init=False)

    def __post_init__(self) -> None:
        self.events = Queue(maxsize=self.event_queue_maxsize)

    def emit(self, event: BackendEvent) -> None:
        self.events.put(event)


class JobHandle:
    """User-facing handle returned by submit_* methods."""

    def __init__(self, job: BackendJob):
        self._job = job

    @property
    def id(self) -> str:
        return self._job.id

    @property
    def kind(self) -> RuntimeKind:
        return self._job.kind

    @property
    def status(self) -> JobStatus:
        return self._job.status

    def abort(self) -> None:
        """Mark this job as aborted. Pending jobs are skipped by the worker."""

        self._job.abort_event.set()

    def stream(self, timeout: float | None = None) -> Iterator[BackendEvent]:
        """Yield events until a terminal event is observed.

        For REST later, this iterator maps directly to SSE or websocket messages.
        """

        while True:
            try:
                event = self._job.events.get(timeout=timeout)
            except Empty as exc:
                raise TimeoutError(f"Timed out waiting for event from job {self.id}") from exc
            yield event
            if event.is_terminal:
                return


class JobQueue:
    """Small condition-based queue so pending jobs can be aborted/removed."""

    def __init__(self) -> None:
        from collections import deque
        from threading import Condition

        self._pending: deque[BackendJob] = deque()
        self._condition = Condition()
        self._closed = False

    def put(self, job: BackendJob) -> int:
        with self._condition:
            if self._closed:
                raise BackendClosed("Backend queue is closed")
            self._pending.append(job)
            position = len(self._pending)
            self._condition.notify()
            return position

    def get(self) -> BackendJob | None:
        with self._condition:
            while not self._pending and not self._closed:
                self._condition.wait()
            if self._closed:
                return None
            return self._pending.popleft()

    def clear(self) -> list[BackendJob]:
        with self._condition:
            jobs = list(self._pending)
            self._pending.clear()
            for job in jobs:
                job.abort_event.set()
            return jobs

    def close(self) -> list[BackendJob]:
        with self._condition:
            self._closed = True
            jobs = list(self._pending)
            self._pending.clear()
            for job in jobs:
                job.abort_event.set()
            self._condition.notify_all()
            return jobs

    def __len__(self) -> int:
        with self._condition:
            return len(self._pending)
