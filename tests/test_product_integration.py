from __future__ import annotations

from pathlib import Path

import pytest

from anything_backend_runtime import AnythingBackend, BackendConfig, DanbotNLRequest, DiffusionRequest, LlamaRequest


DANBOTNL_MODEL_PATH = Path(r"D:\Anything\llm\DanbotNL-2408-260M.safetensors")
LLAMA_Q6_MODEL_PATH = Path(r"D:\Anything\llm\Forgotten-Safeword-12B-v4.0.Q6_K.gguf")
LLAMA_Q5_MODEL_PATH = Path(r"D:\Anything\llm\Forgotten-Safeword-12B-v4.0.Q5_K_M.gguf")
DIFFUSION_MODEL_PATH = Path(
    r"D:\Anything\ComfyUI\ComfyUI\models\checkpoints\JANKUV5NSFWTrainedNoobai_v50.safetensors"
)
DIFFUSION_LORA_PATH = Path(
    r"D:\Anything\ComfyUI\ComfyUI\models\loras\illustrous\Dramatic Lighting Slider.safetensors"
)
DIFFUSION_EMBEDDING_PATH = Path(r"D:\Anything\ComfyUI\ComfyUI\models\embeddings\il\lazyneg.safetensors")

LLAMA_MODEL_PATH = LLAMA_Q5_MODEL_PATH
PRODUCT_ASSET_PATHS = (
    DANBOTNL_MODEL_PATH,
    LLAMA_Q6_MODEL_PATH,
    LLAMA_Q5_MODEL_PATH,
    DIFFUSION_MODEL_PATH,
    DIFFUSION_LORA_PATH,
    DIFFUSION_EMBEDDING_PATH,
)


def _collect_successful_job_events(job, *, timeout: float = 1800.0) -> list[object]:
    events = list(job.stream(timeout=timeout))
    event_names = [event.event for event in events]
    assert event_names[-1] == "done", [event.to_dict() for event in events]
    assert "queued" in event_names
    assert "started" in event_names
    return events


def _assert_text_job_completed(job, *, timeout: float = 1800.0) -> None:
    events = _collect_successful_job_events(job, timeout=timeout)
    event_names = [event.event for event in events]
    assert "text_done" in event_names
    streamed_text = "".join(getattr(event, "text", "") for event in events if event.event == "text_delta")
    assert streamed_text.strip()


def _assert_diffusion_job_completed(job, *, steps: int, output_path: Path, timeout: float = 1800.0) -> None:
    events = _collect_successful_job_events(job, timeout=timeout)
    step_events = [event for event in events if event.event == "ksample_step"]
    image_events = [event for event in events if event.event == "image_done"]

    assert step_events
    assert all(event.total_steps == steps for event in step_events)
    assert max(event.step for event in step_events) >= steps
    assert image_events
    assert image_events[-1].output_path == str(output_path)
    assert output_path.is_file()


@pytest.mark.integration
def test_real_product_session_llama_danbotnl_diffusion_twice(tmp_path: Path) -> None:
    for path in PRODUCT_ASSET_PATHS:
        assert path.is_file(), f"expected local product test asset to exist: {path}"

    diffusion_steps = 2
    backend = AnythingBackend(
        BackendConfig(
            llama_timeout=1800.0,
            llama_startup_timeout=900.0,
            llama_shutdown_timeout=15.0,
            llama_log_path=tmp_path / "llama-server.log",
            diffusion_allow_cpu=False,
            keep_runtime_warm=True,
        )
    )
    try:
        for round_index in range(2):
            _assert_text_job_completed(
                backend.submit_llm(
                    LlamaRequest(
                        prompt="Write one short sentence about a lighthouse.",
                        model_path=str(LLAMA_MODEL_PATH),
                        max_tokens=32,
                        temperature=0.1,
                        extra={"seed": round_index + 1},
                    )
                )
            )

            _assert_text_job_completed(
                backend.submit_danbotnl(
                    DanbotNLRequest(
                        text="一人の少女が海辺の灯台の前に立っている。",
                        path=str(DANBOTNL_MODEL_PATH),
                        aspect_ratio="wide",
                        rating="general",
                        length="very_short",
                        translate_mode="exact",
                        max_new_tokens=64,
                        do_sample=False,
                        local_files_only=True,
                    )
                )
            )

            output_path = tmp_path / f"product-diffusion-{round_index}.png"
            _assert_diffusion_job_completed(
                backend.submit_diffusion(
                    DiffusionRequest(
                        model_path=str(DIFFUSION_MODEL_PATH),
                        prompt=(
                            "masterpiece, best quality, 1girl, standing near a lighthouse, ocean, "
                            "<lora:Dramatic Lighting Slider:0.35>"
                        ),
                        negative_prompt="low quality, blurry, embedding:lazyneg",
                        prompt_lora_dir=DIFFUSION_LORA_PATH.parents[1],
                        prompt_embedding_dir=DIFFUSION_EMBEDDING_PATH.parents[1],
                        output_path=output_path,
                        width=512,
                        height=512,
                        steps=diffusion_steps,
                        cfg=5.5,
                        seed=1000 + round_index,
                        sampler_name="euler_ancestral",
                        scheduler="simple",
                    )
                ),
                steps=diffusion_steps,
                output_path=output_path,
            )
    finally:
        backend.close()
