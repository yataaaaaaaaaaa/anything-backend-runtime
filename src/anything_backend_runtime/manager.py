from __future__ import annotations

from threading import Lock, Event
from typing import Callable

from .adapters import DanbotNLAdapter, DiffusionAdapter, LlamaAdapter, RuntimeAdapter
from .schemas import BackendConfig, RuntimeKind


class RuntimeManager:
    """Owns adapters and enforces that only one runtime kind is active."""

    def __init__(self, config: BackendConfig, adapters: dict[RuntimeKind, RuntimeAdapter] | None = None) -> None:
        self._config = config
        self._adapters = adapters or {
            RuntimeKind.LLAMA: LlamaAdapter(config),
            RuntimeKind.DANBOTNL: DanbotNLAdapter(),
            RuntimeKind.DIFFUSION: DiffusionAdapter(config),
        }
        self._active_kind: RuntimeKind | None = None
        self._lock = Lock()

    @property
    def active_kind(self) -> RuntimeKind | None:
        with self._lock:
            return self._active_kind

    def run(
        self,
        kind: RuntimeKind,
        request: object,
        *,
        job_id: str,
        emit: Callable[[object], None],
        abort_event: Event,
    ) -> None:
        adapter = self._activate(kind)
        adapter.run(request, job_id=job_id, emit=emit, abort_event=abort_event)
        if not self._config.keep_runtime_warm:
            self.unload_active()

    def _activate(self, kind: RuntimeKind) -> RuntimeAdapter:
        with self._lock:
            if self._active_kind is not None and self._active_kind != kind:
                self._adapters[self._active_kind].unload()
                self._active_kind = None
            self._active_kind = kind
            return self._adapters[kind]

    def request_abort_active(self) -> None:
        with self._lock:
            if self._active_kind is None:
                return
            self._adapters[self._active_kind].request_abort()

    def unload_active(self) -> None:
        with self._lock:
            if self._active_kind is None:
                return
            self._adapters[self._active_kind].unload()
            self._active_kind = None

    def close(self) -> None:
        with self._lock:
            for adapter in self._adapters.values():
                adapter.close()
            self._active_kind = None
