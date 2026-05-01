from __future__ import annotations

from anything_backend_runtime import AnythingBackend, BackendConfig, DiffusionRequest, LlamaRequest


def stream_llm() -> None:
    backend = AnythingBackend(BackendConfig(llama_server_path="llama-server"))
    try:
        job = backend.submit_llm(
            LlamaRequest(
                prompt="Write one haiku about local models.",
                model_path=r"D:\Anything\models\qwen2.5-7b-instruct-q4_k_m.gguf",
                max_tokens=128,
                temperature=0.7,
            )
        )
        for event in job.stream():
            if event.event == "text_delta":
                print(event.text, end="", flush=True)
            elif event.event in {"failed", "aborted"}:
                print(event.to_dict())
    finally:
        backend.close()


def stream_diffusion() -> None:
    backend = AnythingBackend()
    try:
        job = backend.submit_diffusion(
            DiffusionRequest(
                model_path=r"D:\Anything\models\illustrious-vpred.safetensors",
                prompt="masterpiece, best quality, cat",
                negative_prompt="low quality, blurry",
                output_path="output.png",
                width=1024,
                height=1024,
                steps=30,
                cfg=7.0,
                seed=123456,
            )
        )
        for event in job.stream():
            if event.event == "ksample_step":
                print(f"{event.step}/{event.total_steps} ({event.fraction:.0%})")
            elif event.event == "image_done":
                print("image:", event.output_path)
            elif event.event in {"failed", "aborted"}:
                print(event.to_dict())
    finally:
        backend.close()


if __name__ == "__main__":
    stream_llm()
