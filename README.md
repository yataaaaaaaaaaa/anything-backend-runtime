# anything-backend-runtime

Queue-based Python backend library over three local runtimes:

- `llama-server-runtime` for streaming LLM completion from a local `llama-server`.
- `danbotnl-runtime` for streaming DanbotNL token generation.
- `diffusion-lora-runtime` for SDXL / Diffusers generation with LoRA, textual inversion, and KSample-style step callbacks.

This package intentionally does **not** expose HTTP yet. It gives you a clean Python API that a REST, SSE, or websocket layer can wrap later with very little glue.

## Design goals

- Only one runtime family is active at a time: `llama`, `danbotnl`, or `diffusion`.
- Jobs are serialized through a single worker queue.
- Text generation streams token/text deltas.
- Diffusion generation streams `ksample_step` events and then an `image_done` event.
- The current job, the pending queue, or both can be aborted.
- Heavy runtime packages are imported lazily inside adapters.

## Install with uv

The project links to the three sibling libs under `D:/Anything/libs/` through `tool.uv.sources` in `pyproject.toml`:

```toml
[project]
dependencies = [
  "llama-server-runtime",
  "danbotnl-runtime",
  "diffusion-lora-runtime",
]

[tool.uv.sources]
llama-server-runtime = { path = "D:/Anything/libs/llama-server-runtime", editable = true }
danbotnl-runtime = { path = "D:/Anything/libs/danbotnl-runtime", editable = true }
diffusion-lora-runtime = { path = "D:/Anything/libs/diffusion-lora-runtime", editable = true  }
```

From this package folder:

```bash
uv sync --dev
```

If your local folders have different names, edit only the paths under `[tool.uv.sources]`.

## Basic queue API

```python
from anything_backend_runtime import AnythingBackend, BackendConfig

backend = AnythingBackend(
    BackendConfig(
        llama_server_path="llama-server",
        llama_host="127.0.0.1",
        diffusion_allow_cpu=False,
        keep_runtime_warm=True,
    )
)

# submit jobs with backend.submit_llm(...), submit_danbotnl(...), submit_diffusion(...)
# consume each job with job.stream()

backend.close()
```

`AnythingBackend` starts one worker thread. Every submitted job is queued and then run serially.

## LLM streaming through llama-server-runtime

```python
from anything_backend_runtime import AnythingBackend, LlamaRequest

backend = AnythingBackend()

job = backend.submit_llm(
    LlamaRequest(
        prompt="Write one haiku about local models.",
        model_path=r"D:\Anything\models\qwen2.5-7b-instruct-q4_k_m.gguf",
        max_tokens=128,
        temperature=0.7,
        extra={"stop": ["</s>"]},
    )
)

for event in job.stream():
    if event.event == "text_delta":
        print(event.text, end="", flush=True)
    elif event.event in {"failed", "aborted"}:
        print(event.to_dict())
```

The llama adapter uses the owning `llama-server-runtime` API internally: it builds a `LlamaConfig`, creates one `LlamaServerRuntime(config, **options)`, and lets that runtime start, switch, and stop its owned `llama-server` process. Configure process-level options on `BackendConfig` (`llama_server_path`, `llama_host`, `llama_port`, `llama_timeout`, `llama_startup_timeout`, `llama_shutdown_timeout`, `llama_server_args`, and `llama_log_path`). Use `backend.close()` or `with AnythingBackend(...) as backend:` so the worker and owned `llama-server` process are stopped deterministically.

## DanbotNL streaming

```python
from anything_backend_runtime import AnythingBackend, DanbotNLRequest

backend = AnythingBackend()

job = backend.submit_danbotnl(
    DanbotNLRequest(
        text="一人の猫耳の少女が座ってこっちを見ている。",
        path="dartags/DanbotNL-2408-260M",  # or a local model folder
        aspect_ratio="tall",
        rating="general",
        length="very_short",
        translate_mode="exact",
    )
)

for event in job.stream():
    if event.event == "text_delta":
        print(event.text, end="", flush=True)
```

The adapter calls `danbotnl_runtime.generate(...)` and checks for aborts between yielded tokens.

## Diffusion KSample step streaming

```python
from anything_backend_runtime import AnythingBackend, DiffusionRequest

backend = AnythingBackend()

job = backend.submit_diffusion(
    DiffusionRequest(
        model_path=r"D:\Anything\models\illustrious-vpred.safetensors",
        prompt="masterpiece, best quality, <lora:my_style:0.8>",
        negative_prompt="low quality, blurry",
        prompt_lora_dir=r"D:\Anything\ComfyUI\ComfyUI\models\loras",
        prompt_embedding_dir=r"D:\Anything\ComfyUI\ComfyUI\models\embeddings",
        output_path="output.png",
        width=1024,
        height=1024,
        steps=30,
        cfg=7.0,
        seed=123456,
        sampler_name="euler_ancestral",
        scheduler="simple",
    )
)

for event in job.stream():
    if event.event == "ksample_step":
        print(f"{event.step}/{event.total_steps} ({event.fraction:.0%})")
    elif event.event == "image_done":
        print("image:", event.output_path, "seed:", event.seed)
    elif event.event in {"failed", "aborted"}:
        print(event.to_dict())
```

You may also pass native `diffusion_lora_runtime.LoRASpec` objects in `DiffusionRequest.loras`, or a native `diffusion_lora_runtime.KSampleConfig` in `DiffusionRequest.ksample`.

## Event model

Every stream starts with `queued`, usually followed by `started`, then one or more work events, then a terminal event.

Common events:

| Event          | Meaning                                |
| -------------- | -------------------------------------- |
| `queued`       | Job was accepted into the queue.       |
| `started`      | Worker started the job.                |
| `text_delta`   | LLM / DanbotNL streamed text chunk.    |
| `text_done`    | Text generation completed.             |
| `ksample_step` | Diffusion scheduler advanced one step. |
| `image_done`   | Diffusion image generation completed.  |
| `done`         | Job completed successfully.            |
| `aborted`      | Job was cancelled. Terminal.           |
| `failed`       | Job raised an error. Terminal.         |

Events are dataclasses and can be serialized with:

```python
event.to_dict()
```

This maps directly to future SSE/websocket messages.

## Abort API

```python
# Abort the currently running job only. Pending jobs remain queued.
backend.abort_current()

# Abort every pending job. The current job continues.
cleared_count = backend.abort_queue()

# Abort current + clear all pending jobs.
result = backend.abort_all()
print(result.current_aborted, result.queued_aborted)

# Abort current if needed and release the active runtime when idle.
backend.unload()

# Stop worker and release all runtimes.
backend.close()
```

Per-job abort is also possible:

```python
job = backend.submit_llm(...)
job.abort()
```

If the job is still pending, the worker skips it. If it is running, the adapter observes cancellation at the next safe checkpoint. Diffusion cancellation is checked from the KSample step callback.

## Runtime ownership rule

Only the worker thread runs adapters. Before a job starts, the `RuntimeManager` activates the requested runtime kind:

```text
llama job      -> unload active danbotnl/diffusion runtime first
danbotnl job   -> unload active llama/diffusion runtime first
diffusion job  -> unload active llama/danbotnl runtime first
```

Within a runtime family, the underlying library may reuse or reload models based on its own model signature. For example, the diffusion runtime already reloads when model path, dtype, LoRA path, or LoRA weight changes.

## REST mapping later

The Python API is intentionally close to a future REST/SSE design:

| Python API                  | Future REST shape                         |
| --------------------------- | ----------------------------------------- |
| `submit_llm(request)`       | `POST /llm/jobs`                          |
| `submit_danbotnl(request)`  | `POST /danbotnl/jobs`                     |
| `submit_diffusion(request)` | `POST /diffusion/jobs`                    |
| `job.stream()`              | `GET /jobs/{id}/stream` via SSE/websocket |
| `abort_current()`           | `POST /jobs/current/abort`                |
| `abort_queue()`             | `POST /jobs/queue/abort`                  |
| `abort_all()`               | `POST /jobs/abort-all`                    |

## Development

```bash
uv sync --dev
uv run pytest
```
