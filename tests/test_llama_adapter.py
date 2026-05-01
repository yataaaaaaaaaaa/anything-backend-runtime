from __future__ import annotations

from threading import Event
from types import ModuleType

import pytest

from anything_backend_runtime import BackendConfig, LlamaRequest
from anything_backend_runtime.adapters import LlamaAdapter
from anything_backend_runtime.errors import BackendAbort


class FakeLlamaConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeLlamaServerRuntime:
    instances: list[FakeLlamaServerRuntime] = []

    def __init__(self, config, **options):
        self.config = config
        self.options = options
        self.generate_calls = []
        self.closed = False
        FakeLlamaServerRuntime.instances.append(self)

    def generate(self, prompt: str, *, config=None):
        self.generate_calls.append((prompt, config))
        yield "hel"
        yield "lo"

    def close(self) -> None:
        self.closed = True


def _install_fake_llama_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("llama_server_runtime")
    module.LlamaConfig = FakeLlamaConfig
    module.LlamaServerRuntime = FakeLlamaServerRuntime
    FakeLlamaServerRuntime.instances.clear()
    monkeypatch.setitem(__import__("sys").modules, "llama_server_runtime", module)


def test_llama_adapter_uses_owning_llama_server_runtime_api(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _install_fake_llama_runtime(monkeypatch)
    log_path = tmp_path / "llama.log"
    adapter = LlamaAdapter(
        BackendConfig(
            llama_server_path="custom-llama-server",
            llama_host="0.0.0.0",
            llama_port=8123,
            llama_timeout=12.5,
            llama_startup_timeout=34.0,
            llama_shutdown_timeout=5.0,
            llama_server_args=("--ctx-size", "4096"),
            llama_log_path=log_path,
        )
    )
    emitted = []

    adapter.run(
        LlamaRequest(
            prompt="hello",
            model_path="model.gguf",
            max_tokens=17,
            temperature=0.2,
            extra={"seed": 42},
        ),
        job_id="job-1",
        emit=emitted.append,
        abort_event=Event(),
    )

    assert len(FakeLlamaServerRuntime.instances) == 1
    runtime = FakeLlamaServerRuntime.instances[0]
    assert runtime.config.kwargs == {
        "path": "model.gguf",
        "max_tokens": 17,
        "temperature": 0.2,
        "extra": {"seed": 42},
    }
    assert runtime.options == {
        "llama_server_path": "custom-llama-server",
        "host": "0.0.0.0",
        "timeout": 12.5,
        "startup_timeout": 34.0,
        "shutdown_timeout": 5.0,
        "server_args": ("--ctx-size", "4096"),
        "port": 8123,
        "log_path": str(log_path),
    }
    assert runtime.generate_calls == [("hello", runtime.config)]
    assert [event.event for event in emitted] == ["text_delta", "text_delta", "text_done"]
    assert "".join(event.text for event in emitted if event.event == "text_delta") == "hello"

    adapter.close()
    assert runtime.closed


def test_llama_adapter_abort_closes_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_llama_runtime(monkeypatch)
    adapter = LlamaAdapter(BackendConfig())
    emitted = []
    abort_event = Event()

    class AbortingRuntime(FakeLlamaServerRuntime):
        def generate(self, prompt: str, *, config=None):
            yield "first"
            abort_event.set()
            raise RuntimeError("stream interrupted by closed server")

    module = __import__("sys").modules["llama_server_runtime"]
    module.LlamaServerRuntime = AbortingRuntime

    with pytest.raises(BackendAbort):
        adapter.run(
            LlamaRequest(prompt="hello", model_path="model.gguf"),
            job_id="job-1",
            emit=emitted.append,
            abort_event=abort_event,
        )

    runtime = AbortingRuntime.instances[0]
    adapter.request_abort()
    assert runtime.closed
