from __future__ import annotations

import importlib.metadata
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import torch

from .config import MAX_SEED, GenerationConfig, GenerationResult
from .io import (
    atomic_save_png,
    atomic_write_json,
    create_run_directory,
    normalize_text,
    sanitize_filename_component,
)
from .memory import (
    audit_pipeline,
    cuda_memory_metrics,
    reset_cuda_peaks,
    synchronize_cuda,
)
from .progress import DiffusersProgress

if TYPE_CHECKING:
    from .loader import ZImageEngine


_DEPENDENCIES = (
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "bitsandbytes",
    "huggingface-hub",
    "safetensors",
    "Pillow",
    "tqdm",
    "psutil",
)


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in _DEPENDENCIES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "missing"
    return versions


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _prepare_prompts(prompts: str | Path | Sequence[str | Path]) -> list[dict[str, str]]:
    values = [prompts] if isinstance(prompts, (str, Path)) else list(prompts)
    if not values:
        raise ValueError("at least one prompt is required")
    prepared: list[dict[str, str]] = []
    for value in values:
        if not isinstance(value, (str, Path)):
            raise TypeError("each prompt must be a str or pathlib.Path")
        original = str(value)
        effective = normalize_text(original)
        if not effective.strip():
            raise ValueError("prompts must not be empty")
        prepared.append({"original": original, "effective_nfc": effective})
    return prepared


def _seed(base_seed: int, prompt_index: int, image_index: int, image_count: int) -> int:
    offset = prompt_index * image_count + image_index
    return (base_seed + offset) % (MAX_SEED + 1)


def _generator(pipe: Any, seed: int) -> torch.Generator:
    device = torch.device(pipe._execution_device)
    if device.type != "cuda":
        raise RuntimeError(f"pipeline execution device must be CUDA, got {device}")
    return torch.Generator(device=device).manual_seed(seed)


def _memory_metrics(engine: "ZImageEngine") -> dict[str, Any]:
    return {
        "ram": engine.monitor.snapshot(),
        "cuda": cuda_memory_metrics(engine.used_device_indices),
    }


def _save_image_and_manifest(
    image: Any,
    image_path: Path,
    manifest: dict[str, Any],
    finalize_manifest: Callable[[], dict[str, Any]],
) -> Path:
    metadata_path = image_path.with_suffix(".json")
    atomic_save_png(image, image_path)
    try:
        manifest.update(finalize_manifest())
        atomic_write_json(manifest, metadata_path)
    except BaseException:
        image_path.unlink(missing_ok=True)
        raise
    return metadata_path


def generate(
    engine: "ZImageEngine",
    prompts: str | Path | Sequence[str | Path],
    config: GenerationConfig | None = None,
    *,
    filename_prefix: str | Path = "image",
) -> list[GenerationResult]:
    generation = config if config is not None else GenerationConfig()
    if not isinstance(generation, GenerationConfig):
        raise TypeError("config must be a GenerationConfig")
    prompt_values = _prepare_prompts(prompts)
    prefix = sanitize_filename_component(filename_prefix)
    engine.load()

    with engine._generation_lock:
        pipe = engine.t2i_pipe
        if pipe is None:
            raise RuntimeError("engine did not load the text-to-image pipeline")
        run_directory = create_run_directory(engine.config.output_dir, "text-to-image")
        results: list[GenerationResult] = []
        prompt_count = len(prompt_values)
        total_image_count = prompt_count * generation.num_images
        for prompt_zero, prompt in enumerate(prompt_values):
            for image_zero in range(generation.num_images):
                seed = _seed(
                    generation.seed,
                    prompt_zero,
                    image_zero,
                    generation.num_images,
                )
                ordinal = prompt_zero * generation.num_images + image_zero + 1
                engine.monitor.check(
                    "before-prompt-encoding", required_headroom_bytes=1_000_000_000
                )
                reset_cuda_peaks(engine.used_device_indices)
                started = time.perf_counter()
                with DiffusersProgress(
                    total=generation.steps,
                    prompt_index=prompt_zero + 1,
                    prompt_count=prompt_count,
                    image_index=image_zero + 1,
                    image_count=generation.num_images,
                    seed=seed,
                    monitor=engine.monitor,
                    device_indices=engine.used_device_indices,
                ) as progress:
                    with torch.inference_mode():
                        output = pipe(
                            prompt=prompt["effective_nfc"],
                            height=generation.height,
                            width=generation.width,
                            num_inference_steps=generation.steps,
                            guidance_scale=generation.guidance,
                            num_images_per_prompt=1,
                            max_sequence_length=generation.max_prompt_tokens,
                            generator=_generator(pipe, seed),
                            output_type="pil",
                            callback_on_step_end=progress.callback,
                            callback_on_step_end_tensor_inputs=["latents"],
                        )
                synchronize_cuda(engine.used_device_indices)
                elapsed = time.perf_counter() - started
                image = output.images[0]
                if image.size != (generation.width, generation.height) or image.mode != "RGB":
                    raise RuntimeError(
                        f"pipeline returned {image.mode} {image.size}, expected RGB "
                        f"{generation.width}x{generation.height}"
                    )
                engine.monitor.check("before-save")
                final_audit = audit_pipeline(
                    pipe, engine.used_device_indices, strict_quantization=True
                )
                engine.device_audit = final_audit
                image_name = (
                    f"{prefix}-p{prompt_zero + 1:03d}-i{image_zero + 1:03d}-"
                    f"s{seed}.png"
                )
                image_path = run_directory / image_name
                manifest = {
                    "operation": "text-to-image",
                    "prompt": prompt,
                    "config": _jsonable(asdict(generation)),
                    "runtime": _jsonable(asdict(engine.config)),
                    "model": {
                        "id": engine.config.model_id,
                        "revision": engine.config.revision,
                        "snapshot_path": str(engine.snapshot_path),
                        "weight_format": "NF4 4-bit packed uint8",
                        "compute_dtype": "bfloat16",
                    },
                    "seed": seed,
                    "duration_seconds": elapsed,
                    "dimensions": {
                        "width": image.width,
                        "height": image.height,
                        "mode": image.mode,
                    },
                    "source_image": None,
                    "prompt_index": prompt_zero + 1,
                    "prompt_count": prompt_count,
                    "image_index": image_zero + 1,
                    "image_count_for_prompt": generation.num_images,
                    "total_image_count": total_image_count,
                    "dependencies": _dependency_versions(),
                    "device_and_offload_audit": final_audit,
                    "load_metrics": engine.load_metrics,
                }
                metadata_path = _save_image_and_manifest(
                    image,
                    image_path,
                    manifest,
                    lambda: (
                        engine.monitor.check("after-image-save")
                        or {"memory": _memory_metrics(engine)}
                    ),
                )
                memory = manifest["memory"]
                results.append(
                    GenerationResult(
                        image=image,
                        output_path=image_path,
                        metadata_path=metadata_path,
                        seed=seed,
                        elapsed_seconds=elapsed,
                        memory_metrics=memory,
                    )
                )
        return results
