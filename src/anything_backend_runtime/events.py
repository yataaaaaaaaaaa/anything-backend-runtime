from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import time
from typing import Any, ClassVar


TERMINAL_EVENTS = {"done", "aborted", "failed"}


@dataclass(slots=True)
class BackendEvent:
    """Base event yielded by every job stream."""

    job_id: str
    event: str
    created_at: float = field(default_factory=time)

    terminal_events: ClassVar[set[str]] = TERMINAL_EVENTS

    @property
    def is_terminal(self) -> bool:
        return self.event in self.terminal_events

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class QueuedEvent(BackendEvent):
    position: int | None = None

    def __init__(self, job_id: str, position: int | None = None):
        BackendEvent.__init__(self, job_id=job_id, event="queued")
        self.position = position


@dataclass(slots=True)
class StartedEvent(BackendEvent):
    kind: str = ""

    def __init__(self, job_id: str, kind: str):
        BackendEvent.__init__(self, job_id=job_id, event="started")
        self.kind = kind


@dataclass(slots=True)
class TextDeltaEvent(BackendEvent):
    text: str = ""

    def __init__(self, job_id: str, text: str):
        BackendEvent.__init__(self, job_id=job_id, event="text_delta")
        self.text = text


@dataclass(slots=True)
class TextDoneEvent(BackendEvent):
    def __init__(self, job_id: str):
        BackendEvent.__init__(self, job_id=job_id, event="text_done")


@dataclass(slots=True)
class KSampleStepEvent(BackendEvent):
    step: int = 0
    total_steps: int = 0
    fraction: float = 0.0
    timestep: float | int | None = None

    def __init__(
        self,
        job_id: str,
        *,
        step: int,
        total_steps: int,
        fraction: float | None = None,
        timestep: float | int | None = None,
    ):
        BackendEvent.__init__(self, job_id=job_id, event="ksample_step")
        self.step = int(step)
        self.total_steps = int(total_steps)
        if fraction is None:
            self.fraction = 0.0 if total_steps <= 0 else max(0.0, min(1.0, step / total_steps))
        else:
            self.fraction = float(fraction)
        self.timestep = timestep


@dataclass(slots=True)
class ImageDoneEvent(BackendEvent):
    output_path: str | None = None
    seed: int | None = None
    model_path: str | None = None
    result: Any = None

    def __init__(
        self,
        job_id: str,
        *,
        output_path: str | None = None,
        seed: int | None = None,
        model_path: str | None = None,
        result: Any = None,
    ):
        BackendEvent.__init__(self, job_id=job_id, event="image_done")
        self.output_path = output_path
        self.seed = seed
        self.model_path = model_path
        self.result = result


@dataclass(slots=True)
class DoneEvent(BackendEvent):
    def __init__(self, job_id: str):
        BackendEvent.__init__(self, job_id=job_id, event="done")


@dataclass(slots=True)
class AbortedEvent(BackendEvent):
    reason: str = "user_aborted"

    def __init__(self, job_id: str, reason: str = "user_aborted"):
        BackendEvent.__init__(self, job_id=job_id, event="aborted")
        self.reason = reason


@dataclass(slots=True)
class FailedEvent(BackendEvent):
    error: str = ""
    error_type: str = "Exception"

    def __init__(self, job_id: str, error: str, error_type: str = "Exception"):
        BackendEvent.__init__(self, job_id=job_id, event="failed")
        self.error = error
        self.error_type = error_type
