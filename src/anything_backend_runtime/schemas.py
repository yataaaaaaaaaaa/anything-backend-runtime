from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class RuntimeKind(StrEnum):
    LLAMA = "llama"
    DANBOTNL = "danbotnl"
    DIFFUSION = "diffusion"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass(slots=True)
class BackendConfig:
    """Configuration for the queue worker and runtime adapters."""

    llama_server_path: str = "llama-server"
    llama_host: str = "127.0.0.1"
    llama_port: int | None = None
    llama_timeout: float | None = None
    llama_startup_timeout: float = 900.0
    llama_shutdown_timeout: float = 15.0
    llama_server_args: tuple[str, ...] = ()
    llama_log_path: str | Path | None = None

    diffusion_device: str | None = None
    diffusion_allow_cpu: bool = False

    keep_runtime_warm: bool = True
    daemon_worker: bool = True
    event_queue_maxsize: int = 0


@dataclass(slots=True)
class LlamaRequest:
    """Request for llama-server-runtime text generation."""

    prompt: str
    model_path: str
    max_tokens: int | None = None
    temperature: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DanbotNLRequest:
    """Request for danbotnl-runtime token streaming."""

    text: str
    path: str = "dartags/DanbotNL-2408-260M"

    revision: str | None = None
    trust_remote_code: bool | None = None
    local_files_only: bool | None = None
    device: str | None = None
    torch_dtype: str | None = None

    aspect_ratio: str | None = None
    rating: str | None = None
    length: str | None = None
    translate_mode: str | None = None
    copyright: str | None = None
    character: str | None = None
    translation: str | None = None

    max_new_tokens: int | None = None
    do_sample: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    skip_special_tokens: bool | None = None

    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DiffusionRequest:
    """Request for diffusion-lora-runtime image generation."""

    model_path: str
    prompt: str
    negative_prompt: str = ""

    loras: list[Any] = field(default_factory=list)
    prompt_lora_dir: str | Path | None = None
    prompt_embedding_dir: str | Path | None = None
    output_path: str | Path | None = None

    # Pass a native diffusion_lora_runtime.KSampleConfig here when desired.
    ksample: Any | None = None

    # Shortcut overrides. If ksample is omitted, these build a KSampleConfig.
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
    seed: int | None = None
    sampler_name: str | None = None
    scheduler: str | None = None

    # Runtime/generation options.
    device: str | None = None
    allow_cpu: bool | None = None
    torch_dtype: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AbortResult:
    current_aborted: bool
    queued_aborted: int
