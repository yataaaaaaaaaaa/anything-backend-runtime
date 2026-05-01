from __future__ import annotations

from threading import Lock, Thread
from typing import Any

from .errors import BackendAbort, BackendClosed
from .events import AbortedEvent, DoneEvent, FailedEvent, QueuedEvent, StartedEvent
from .job import BackendJob, JobHandle, JobQueue
from .manager import RuntimeManager
from .schemas import (
    AbortResult,
    BackendConfig,
    DanbotNLRequest,
    DiffusionRequest,
    JobStatus,
    LlamaRequest,
    RuntimeKind,
)


class AnythingBackend:
    """Queue-based Python API intended to be wrapped by REST later."""

    def __init__(self, config: BackendConfig | None = None, *, manager: RuntimeManager | None = None) -> None:
        self.config = config or BackendConfig()
        self._queue = JobQueue()
        self._manager = manager or RuntimeManager(self.config)
        self._current_lock = Lock()
        self._current: BackendJob | None = None
        self._closed = False
        self._worker = Thread(target=self._run_worker, name="anything-backend-worker", daemon=self.config.daemon_worker)
        self._worker.start()

    @property
    def current_job_id(self) -> str | None:
        with self._current_lock:
            return self._current.id if self._current is not None else None

    @property
    def current_kind(self) -> RuntimeKind | None:
        with self._current_lock:
            return self._current.kind if self._current is not None else None

    def submit_llama(self, request: LlamaRequest) -> JobHandle:
        return self._submit(RuntimeKind.LLAMA, request)

    def submit_llm(self, request: LlamaRequest) -> JobHandle:
        """Alias for submit_llama()."""

        return self.submit_llama(request)

    def submit_danbotnl(self, request: DanbotNLRequest) -> JobHandle:
        return self._submit(RuntimeKind.DANBOTNL, request)

    def submit_diffusion(self, request: DiffusionRequest) -> JobHandle:
        return self._submit(RuntimeKind.DIFFUSION, request)

    def abort_current(self) -> bool:
        """Abort the running job. Pending jobs remain queued."""

        with self._current_lock:
            job = self._current
            if job is None:
                return False
            job.abort_event.set()
        self._manager.request_abort_active()
        return True

    def abort_queue(self, reason: str = "queue_aborted") -> int:
        """Abort all pending jobs without interrupting the current job."""

        jobs = self._queue.clear()
        for job in jobs:
            job.status = JobStatus.ABORTED
            job.emit(AbortedEvent(job.id, reason=reason))
        return len(jobs)

    def abort_all(self) -> AbortResult:
        """Abort the current job and clear every pending job."""

        current = self.abort_current()
        queued = self.abort_queue(reason="abort_all")
        return AbortResult(current_aborted=current, queued_aborted=queued)

    def unload(self) -> None:
        """Unload the active runtime when idle.

        If a job is running, this marks it aborted; the worker unloads the runtime when the job observes cancellation.
        """

        if self.abort_current():
            return
        self._manager.unload_active()

    def close(self, *, wait: bool = True) -> None:
        """Abort all work, stop the worker, and release runtimes."""

        if self._closed:
            return
        self._closed = True
        self.abort_current()
        queued = self._queue.close()
        for job in queued:
            job.status = JobStatus.ABORTED
            job.emit(AbortedEvent(job.id, reason="backend_closed"))
        if wait:
            self._worker.join()
        self._manager.close()

    def _submit(self, kind: RuntimeKind, request: Any) -> JobHandle:
        if self._closed:
            raise BackendClosed("Backend is closed")
        job = BackendJob(kind=kind, request=request, event_queue_maxsize=self.config.event_queue_maxsize)
        position = self._queue.put(job)
        job.emit(QueuedEvent(job.id, position=position))
        return JobHandle(job)

    def _run_worker(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            if job.abort_event.is_set():
                job.status = JobStatus.ABORTED
                job.emit(AbortedEvent(job.id, reason="job_aborted_before_start"))
                continue

            with self._current_lock:
                self._current = job
            job.status = JobStatus.RUNNING
            job.emit(StartedEvent(job.id, kind=str(job.kind)))

            try:
                self._manager.run(
                    job.kind,
                    job.request,
                    job_id=job.id,
                    emit=job.emit,
                    abort_event=job.abort_event,
                )
                if job.abort_event.is_set():
                    raise BackendAbort("job aborted")
                job.status = JobStatus.DONE
                job.emit(DoneEvent(job.id))
            except BackendAbort:
                job.status = JobStatus.ABORTED
                self._manager.unload_active()
                job.emit(AbortedEvent(job.id, reason="user_aborted"))
            except Exception as exc:  # noqa: BLE001 - every error should reach the job stream.
                job.status = JobStatus.FAILED
                self._manager.unload_active()
                job.emit(FailedEvent(job.id, error=str(exc), error_type=type(exc).__name__))
            finally:
                with self._current_lock:
                    if self._current is job:
                        self._current = None

    def __enter__(self) -> AnythingBackend:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
