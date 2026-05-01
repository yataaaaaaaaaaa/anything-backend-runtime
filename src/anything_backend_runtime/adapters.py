from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from threading import Event, RLock
from typing import Callable

from .errors import BackendAbort
from .events import ImageDoneEvent, KSampleStepEvent, TextDeltaEvent, TextDoneEvent
from .schemas import BackendConfig, DanbotNLRequest, DiffusionRequest, LlamaRequest, RuntimeKind

Emit = Callable[[object], None]


class RuntimeAdapter(ABC):
    kind: RuntimeKind

    @abstractmethod
    def run(self, request: object, *, job_id: str, emit: Emit, abort_event: Event) -> None:
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.unload()

    def request_abort(self) -> None:
        """Optional hook called from the API thread when abort_current() is requested."""


class LlamaAdapter(RuntimeAdapter):
    kind = RuntimeKind.LLAMA

    def __init__(self, config: BackendConfig) -> None:
        self._config = config
        self._runtime = None
        self._runtime_lock = RLock()

    def _build_llama_config(self, request: LlamaRequest):
        from llama_server_runtime import LlamaConfig

        kwargs = {"path": request.model_path}
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.extra:
            kwargs["extra"] = request.extra
        return LlamaConfig(**kwargs)

    def _runtime_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "llama_server_path": self._config.llama_server_path,
            "host": self._config.llama_host,
            "timeout": self._config.llama_timeout,
            "startup_timeout": self._config.llama_startup_timeout,
            "shutdown_timeout": self._config.llama_shutdown_timeout,
            "server_args": self._config.llama_server_args,
        }
        if self._config.llama_port is not None:
            options["port"] = self._config.llama_port
        if self._config.llama_log_path is not None:
            options["log_path"] = str(Path(self._config.llama_log_path))
        return options

    def _ensure_runtime(self, config):
        with self._runtime_lock:
            if self._runtime is None:
                from llama_server_runtime import LlamaServerRuntime

                self._runtime = LlamaServerRuntime(config, **self._runtime_options())
            return self._runtime

    def _close_runtime(self) -> None:
        with self._runtime_lock:
            runtime = self._runtime
            self._runtime = None
        if runtime is not None:
            runtime.close()

    def run(self, request: object, *, job_id: str, emit: Emit, abort_event: Event) -> None:
        if not isinstance(request, LlamaRequest):
            raise TypeError(f"LlamaAdapter expected LlamaRequest, got {type(request).__name__}")

        config = self._build_llama_config(request)
        runtime = self._ensure_runtime(config)
        try:
            for chunk in runtime.generate(request.prompt, config=config):
                if abort_event.is_set():
                    raise BackendAbort("llama job aborted")
                if chunk:
                    emit(TextDeltaEvent(job_id, str(chunk)))
        except BackendAbort:
            raise
        except Exception as exc:
            if abort_event.is_set():
                raise BackendAbort("llama job aborted") from exc
            raise

        if abort_event.is_set():
            raise BackendAbort("llama job aborted")
        emit(TextDoneEvent(job_id))

    def request_abort(self) -> None:
        self._close_runtime()

    def unload(self) -> None:
        self._close_runtime()

    def close(self) -> None:
        self._close_runtime()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class DanbotNLAdapter(RuntimeAdapter):
    kind = RuntimeKind.DANBOTNL

    def run(self, request: object, *, job_id: str, emit: Emit, abort_event: Event) -> None:
        if not isinstance(request, DanbotNLRequest):
            raise TypeError(f"DanbotNLAdapter expected DanbotNLRequest, got {type(request).__name__}")

        from danbotnl_runtime import DanbotNLConfig, generate

        kwargs = {"path": request.path}
        optional_fields = (
            "revision",
            "trust_remote_code",
            "local_files_only",
            "device",
            "torch_dtype",
            "aspect_ratio",
            "rating",
            "length",
            "translate_mode",
            "copyright",
            "character",
            "translation",
            "max_new_tokens",
            "do_sample",
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "skip_special_tokens",
        )
        for field_name in optional_fields:
            value = getattr(request, field_name)
            if value is not None:
                kwargs[field_name] = value
        kwargs.update(request.extra)

        config = DanbotNLConfig(**kwargs)
        for token in generate(request.text, config=config):
            if abort_event.is_set():
                raise BackendAbort("danbotnl job aborted")
            if token:
                emit(TextDeltaEvent(job_id, str(token)))
        if abort_event.is_set():
            raise BackendAbort("danbotnl job aborted")
        emit(TextDoneEvent(job_id))

    def unload(self) -> None:
        from danbotnl_runtime import unload

        unload()


class DiffusionAdapter(RuntimeAdapter):
    kind = RuntimeKind.DIFFUSION

    def __init__(self, config: BackendConfig) -> None:
        self._config = config
        self._generator = None
        self._generator_signature: tuple[str | None, bool] | None = None

    def _ensure_generator(self, request: DiffusionRequest):
        from diffusion_lora_runtime import DiffusionGenerator

        device = request.device if request.device is not None else self._config.diffusion_device
        allow_cpu = request.allow_cpu if request.allow_cpu is not None else self._config.diffusion_allow_cpu
        signature = (device, bool(allow_cpu))
        if self._generator is None or self._generator_signature != signature:
            if self._generator is not None:
                self._generator.unload()
            kwargs = {"allow_cpu": bool(allow_cpu)}
            if device is not None:
                kwargs["device"] = device
            self._generator = DiffusionGenerator(**kwargs)
            self._generator_signature = signature
        return self._generator

    def _build_ksample(self, request: DiffusionRequest):
        if request.ksample is not None:
            return request.ksample
        from diffusion_lora_runtime import KSampleConfig

        kwargs = {}
        for src, dst in (
            ("width", "width"),
            ("height", "height"),
            ("steps", "steps"),
            ("cfg", "cfg"),
            ("seed", "seed"),
            ("sampler_name", "sampler_name"),
            ("scheduler", "scheduler"),
        ):
            value = getattr(request, src)
            if value is not None:
                kwargs[dst] = value
        return KSampleConfig(**kwargs)

    def run(self, request: object, *, job_id: str, emit: Emit, abort_event: Event) -> None:
        if not isinstance(request, DiffusionRequest):
            raise TypeError(f"DiffusionAdapter expected DiffusionRequest, got {type(request).__name__}")

        generator = self._ensure_generator(request)
        ksample = self._build_ksample(request)

        def step_callback(step_event) -> None:
            step = int(getattr(step_event, "step", 0))
            total_steps = int(getattr(step_event, "total_steps", 0))
            fraction = getattr(step_event, "fraction", None)
            timestep = getattr(step_event, "timestep", None)
            emit(
                KSampleStepEvent(
                    job_id,
                    step=step,
                    total_steps=total_steps,
                    fraction=fraction,
                    timestep=timestep,
                )
            )
            if abort_event.is_set():
                raise BackendAbort("diffusion job aborted")

        kwargs = {
            "model_path": request.model_path,
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "loras": request.loras,
            "ksample": ksample,
            "step_callback": step_callback,
        }
        if request.prompt_lora_dir is not None:
            kwargs["prompt_lora_dir"] = str(Path(request.prompt_lora_dir))
        if request.prompt_embedding_dir is not None:
            kwargs["prompt_embedding_dir"] = str(Path(request.prompt_embedding_dir))
        if request.output_path is not None:
            kwargs["output_path"] = str(Path(request.output_path))
        if request.torch_dtype is not None:
            kwargs["torch_dtype"] = request.torch_dtype

        # Keep native diffusion-lora-runtime shortcut overrides available.
        for field_name in ("width", "height", "steps", "cfg", "seed"):
            value = getattr(request, field_name)
            if value is not None:
                kwargs[field_name] = value
        kwargs.update(request.extra)

        try:
            result = generator.generate(**kwargs)
        except BackendAbort:
            # Ensure aborted image jobs release GPU memory and LoRA/textual inversion state.
            generator.unload()
            raise

        if abort_event.is_set():
            generator.unload()
            raise BackendAbort("diffusion job aborted")

        output_path = str(request.output_path) if request.output_path is not None else None
        seed = getattr(result, "seed", request.seed)
        model_path = getattr(result, "model_path", request.model_path)
        emit(ImageDoneEvent(job_id, output_path=output_path, seed=seed, model_path=model_path, result=result))

    def unload(self) -> None:
        if self._generator is not None:
            self._generator.unload()

    def close(self) -> None:
        self.unload()
        self._generator = None
        self._generator_signature = None
