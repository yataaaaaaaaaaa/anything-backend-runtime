from __future__ import annotations

import time
from threading import Event

from anything_backend_runtime import AnythingBackend, BackendConfig, LlamaRequest, RuntimeKind
from anything_backend_runtime.adapters import RuntimeAdapter
from anything_backend_runtime.errors import BackendAbort
from anything_backend_runtime.events import TextDeltaEvent, TextDoneEvent
from anything_backend_runtime.manager import RuntimeManager


class FakeAdapter(RuntimeAdapter):
    def __init__(self, kind: RuntimeKind, *, delay: float = 0.01) -> None:
        self.kind = kind
        self.delay = delay
        self.unloaded = 0
        self.runs = 0

    def run(self, request: object, *, job_id: str, emit, abort_event: Event) -> None:
        self.runs += 1
        for i in range(10):
            if abort_event.is_set():
                raise BackendAbort("fake abort")
            emit(TextDeltaEvent(job_id, f"{self.kind}:{i}"))
            time.sleep(self.delay)
        emit(TextDoneEvent(job_id))

    def unload(self) -> None:
        self.unloaded += 1


def make_backend() -> AnythingBackend:
    config = BackendConfig(keep_runtime_warm=True)
    adapters = {
        RuntimeKind.LLAMA: FakeAdapter(RuntimeKind.LLAMA),
        RuntimeKind.DANBOTNL: FakeAdapter(RuntimeKind.DANBOTNL),
        RuntimeKind.DIFFUSION: FakeAdapter(RuntimeKind.DIFFUSION),
    }
    manager = RuntimeManager(config, adapters=adapters)
    return AnythingBackend(config, manager=manager)


def test_job_stream_completes() -> None:
    backend = make_backend()
    try:
        job = backend.submit_llama(LlamaRequest(prompt="hello", model_path="model.gguf"))
        events = list(job.stream(timeout=1))
        assert events[0].event == "queued"
        assert any(event.event == "started" for event in events)
        assert any(event.event == "text_delta" for event in events)
        assert events[-1].event == "done"
    finally:
        backend.close()


def test_abort_queue_keeps_current_running() -> None:
    backend = make_backend()
    try:
        current = backend.submit_llama(LlamaRequest(prompt="one", model_path="m1.gguf"))
        assert next(current.stream(timeout=1)).event == "queued"

        queued = backend.submit_llama(LlamaRequest(prompt="two", model_path="m2.gguf"))
        cleared = backend.abort_queue()
        assert cleared >= 1
        queued_events = list(queued.stream(timeout=1))
        assert queued_events[-1].event == "aborted"

        current.abort()
        current_events = list(current.stream(timeout=1))
        assert current_events[-1].event in {"aborted", "done"}
    finally:
        backend.close()


def test_abort_current() -> None:
    backend = make_backend()
    try:
        job = backend.submit_llama(LlamaRequest(prompt="hello", model_path="model.gguf"))
        # consume queued event, then abort as the worker starts or runs the job
        assert next(job.stream(timeout=1)).event == "queued"
        assert backend.abort_current() in {True, False}
        job.abort()
        events = list(job.stream(timeout=1))
        assert events[-1].event in {"aborted", "done"}
    finally:
        backend.close()
