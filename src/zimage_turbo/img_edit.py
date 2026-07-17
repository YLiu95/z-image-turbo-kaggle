from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

from .config import EditConfig, GenerationResult
from .io import (
    create_run_directory,
    load_source_image,
    resize_image,
    sanitize_filename_component,
)
from .memory import audit_pipeline, reset_cuda_peaks, synchronize_cuda
from .progress import DiffusersProgress
from .t2i import (
    _dependency_versions,
    _generator,
    _jsonable,
    _memory_metrics,
    _prepare_prompts,
    _save_image_and_manifest,
    _seed,
)

if TYPE_CHECKING:
    from .loader import ZImageEngine


def edit(
    engine: "ZImageEngine",
    source_image: str | Path,
    prompts: str | Path | Sequence[str | Path],
    config: EditConfig | None = None,
    *,
    filename_prefix: str | Path = "edit",
) -> list[GenerationResult]:
    editing = config if config is not None else EditConfig()
    if not isinstance(editing, EditConfig):
        raise TypeError("config must be an EditConfig")
    prompt_values = _prepare_prompts(prompts)
    prefix = sanitize_filename_component(filename_prefix, fallback="edit")
    engine.load()

    with engine._generation_lock:
        pipe = engine.img2img_pipe
        if pipe is None:
            raise RuntimeError("engine did not load the img2img pipeline")
        engine.monitor.check("before-source-image-open")
        source, source_details = load_source_image(
            source_image,
            before_decode=lambda pixels: engine.monitor.check(
                "before-source-image-decode",
                required_headroom_bytes=pixels * 6,
            ),
        )
        engine.monitor.check(
            "before-source-image-resize",
            required_headroom_bytes=editing.width * editing.height * 6,
        )
        prepared = resize_image(source, editing.width, editing.height, editing.resize_mode)
        source.close()
        source_details.update(
            {
                "resized_size": [prepared.width, prepared.height],
                "resized_mode": prepared.mode,
                "resize_mode": editing.resize_mode,
            }
        )
        run_directory = create_run_directory(engine.config.output_dir, "img2img")
        results: list[GenerationResult] = []
        prompt_count = len(prompt_values)
        total_image_count = prompt_count * editing.num_images
        try:
            for prompt_zero, prompt in enumerate(prompt_values):
                for image_zero in range(editing.num_images):
                    seed = _seed(
                        editing.seed,
                        prompt_zero,
                        image_zero,
                        editing.num_images,
                    )
                    engine.monitor.check(
                        "before-prompt-and-image-encoding",
                        required_headroom_bytes=1_000_000_000,
                    )
                    reset_cuda_peaks(engine.used_device_indices)
                    started = time.perf_counter()
                    with DiffusersProgress(
                        total=editing.effective_steps,
                        prompt_index=prompt_zero + 1,
                        prompt_count=prompt_count,
                        image_index=image_zero + 1,
                        image_count=editing.num_images,
                        seed=seed,
                        monitor=engine.monitor,
                        device_indices=engine.used_device_indices,
                    ) as progress:
                        with torch.inference_mode():
                            output = pipe(
                                prompt=prompt["effective_nfc"],
                                image=prepared,
                                strength=editing.strength,
                                height=editing.height,
                                width=editing.width,
                                num_inference_steps=editing.steps,
                                guidance_scale=editing.guidance,
                                num_images_per_prompt=1,
                                max_sequence_length=editing.max_prompt_tokens,
                                generator=_generator(pipe, seed),
                                output_type="pil",
                                callback_on_step_end=progress.callback,
                                callback_on_step_end_tensor_inputs=["latents"],
                            )
                    synchronize_cuda(engine.used_device_indices)
                    elapsed = time.perf_counter() - started
                    image = output.images[0]
                    if image.size != (editing.width, editing.height) or image.mode != "RGB":
                        raise RuntimeError(
                            f"pipeline returned {image.mode} {image.size}, expected RGB "
                            f"{editing.width}x{editing.height}"
                        )
                    engine.monitor.check("before-save")
                    final_audit = audit_pipeline(
                        pipe,
                        engine.used_device_indices,
                        strict_quantization=True,
                    )
                    engine.device_audit = final_audit
                    image_name = (
                        f"{prefix}-p{prompt_zero + 1:03d}-i{image_zero + 1:03d}-"
                        f"s{seed}.png"
                    )
                    image_path = run_directory / image_name
                    manifest = {
                        "operation": "whole-image-img2img",
                        "editing_semantics": (
                            "strength-based whole-image img2img; not instruction or masked editing"
                        ),
                        "prompt": prompt,
                        "config": _jsonable(asdict(editing)),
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
                        "source_image": source_details,
                        "prompt_index": prompt_zero + 1,
                        "prompt_count": prompt_count,
                        "image_index": image_zero + 1,
                        "image_count_for_prompt": editing.num_images,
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
        finally:
            prepared.close()
