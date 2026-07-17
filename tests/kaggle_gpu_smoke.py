from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from zimage_turbo import EditConfig, GenerationConfig, RuntimeConfig, get_engine, unload_engine
from zimage_turbo.io import atomic_write_json, load_source_image, resize_image


ROOT = Path("/kaggle/z-image-turbo")


def _load_without_dequantize(engine):
    from diffusers import ModelMixin
    from transformers import PreTrainedModel

    def forbidden(*args, **kwargs):
        raise AssertionError("full-model dequantize() was called")

    with (
        patch.object(ModelMixin, "dequantize", forbidden),
        patch.object(PreTrainedModel, "dequantize", forbidden),
    ):
        return engine.load()


def _verify_result(result, expected_size: tuple[int, int]) -> dict:
    with Image.open(result.output_path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        assert image.size == expected_size
        assert image.mode == "RGB"
        assert float(pixels.var()) > 1.0
    manifest = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert manifest["memory"]["ram"]["peak_system_used_bytes"] < 27_000_000_000
    assert manifest["device_and_offload_audit"]["cpu_or_disk_offload"] is False
    assert manifest["device_and_offload_audit"]["quantization"]["text_encoder"][
        "linear4bit_layers"
    ] == 225
    assert manifest["device_and_offload_audit"]["quantization"]["transformer"][
        "linear4bit_layers"
    ] == 265
    return manifest


def main() -> None:
    started = time.perf_counter()
    fast_tests = subprocess.run(
        ["python", "-m", "pytest", "-q"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    runtime = RuntimeConfig(placement="auto")
    engine = get_engine(runtime)
    before_load = [torch.cuda.memory_allocated(index) for index in range(2)]
    load_started = time.perf_counter()
    _load_without_dequantize(engine)
    load_seconds = time.perf_counter() - load_started
    identities = {
        name: id(getattr(engine.t2i_pipe, name))
        for name in ("text_encoder", "tokenizer", "transformer", "vae", "scheduler")
    }
    allocated_after_first = [torch.cuda.memory_allocated(index) for index in range(2)]
    assert _load_without_dequantize(engine) is engine
    allocated_after_second = [torch.cuda.memory_allocated(index) for index in range(2)]
    assert allocated_after_first == allocated_after_second
    for name, identity in identities.items():
        assert id(getattr(engine.img2img_pipe, name)) == identity

    benchmark_512 = engine.generate(
        "A cinematic red panda reading in an old library, detailed natural light",
        GenerationConfig(width=512, height=512, seed=40),
        filename_prefix="benchmark-512",
    )[0]
    english = engine.generate(
        "A quiet alpine lake at sunrise, photorealistic reflections and fine detail",
        GenerationConfig(seed=41),
        filename_prefix="english-1024",
    )[0]
    chinese = engine.generate(
        "雨后的苏州园林，青石路面倒映灯笼；电影感构图☆细腻写实。",
        GenerationConfig(seed=42),
        filename_prefix="中文☆作品",
    )[0]
    edited = engine.edit(
        "/kaggle/test.jpeg",
        "Transform the whole scene into a warm cinematic sunset while preserving composition",
        EditConfig(seed=43, strength=0.6, resize_mode="cover"),
        filename_prefix="编辑☆结果",
    )[0]
    manifests = {
        "benchmark_512": _verify_result(benchmark_512, (512, 512)),
        "english_1024": _verify_result(english, (1024, 1024)),
        "chinese_1024": _verify_result(chinese, (1024, 1024)),
        "edit_1024": _verify_result(edited, (1024, 1024)),
    }
    assert "中文☆作品" in chinese.output_path.name

    source, _ = load_source_image("/kaggle/test.jpeg")
    resized_source = resize_image(source, 1024, 1024, "cover")
    source.close()
    with Image.open(edited.output_path) as edited_image:
        difference = np.mean(
            np.abs(
                np.asarray(edited_image, dtype=np.float32)
                - np.asarray(resized_source, dtype=np.float32)
            )
        )
    resized_source.close()
    assert float(difference) > 1.0

    first_load_metrics = engine.load_metrics
    first_post_unload = unload_engine()
    allocated_after_first_unload = [
        torch.cuda.memory_allocated(index) for index in range(2)
    ]
    for baseline, after in zip(before_load, allocated_after_first_unload, strict=True):
        assert after <= baseline + 64 * 1024 * 1024

    cached_engine = get_engine(runtime)
    cached_load_started = time.perf_counter()
    _load_without_dequantize(cached_engine)
    cached_load_seconds = time.perf_counter() - cached_load_started
    cache_reuse = cached_engine.generate(
        "A cinematic red panda reading in an old library, detailed natural light",
        GenerationConfig(width=512, height=512, seed=40),
        filename_prefix="benchmark-512",
    )[0]
    manifests["cache_reuse_512"] = _verify_result(cache_reuse, (512, 512))
    assert benchmark_512.output_path.parent != cache_reuse.output_path.parent
    cached_load_metrics = cached_engine.load_metrics

    final_post_unload = unload_engine()
    allocated_after_final_unload = [
        torch.cuda.memory_allocated(index) for index in range(2)
    ]
    for baseline, after in zip(before_load, allocated_after_final_unload, strict=True):
        assert after <= baseline + 64 * 1024 * 1024
    nvidia_smi = subprocess.run(
        ["nvidia-smi"], check=True, capture_output=True, text=True
    ).stdout
    summary = {
        "passed": True,
        "full_model_dequantize_calls": 0,
        "fast_tests": fast_tests,
        "total_seconds": time.perf_counter() - started,
        "first_download_verify_load_seconds": load_seconds,
        "cached_verify_load_seconds": cached_load_seconds,
        "initial_cuda_allocated_bytes": before_load,
        "post_load_cuda_allocated_bytes": allocated_after_first,
        "first_placement_and_load_metrics": first_load_metrics,
        "cached_placement_and_load_metrics": cached_load_metrics,
        "durations_seconds": {
            name: manifest["duration_seconds"] for name, manifest in manifests.items()
        },
        "peaks": {
            name: manifest["memory"] for name, manifest in manifests.items()
        },
        "outputs": {
            "benchmark_512": str(benchmark_512.output_path),
            "english_1024": str(english.output_path),
            "chinese_1024": str(chinese.output_path),
            "edit_1024": str(edited.output_path),
            "cache_reuse_512": str(cache_reuse.output_path),
        },
        "edit_mean_absolute_difference": float(difference),
        "first_post_unload_cuda": first_post_unload,
        "final_post_unload_cuda": final_post_unload,
        "allocated_after_first_unload_bytes": allocated_after_first_unload,
        "allocated_after_final_unload_bytes": allocated_after_final_unload,
        "nvidia_smi_after_unload": nvidia_smi,
    }
    atomic_write_json(summary, ROOT / "logs" / "gpu-smoke-summary.json")


if __name__ == "__main__":
    main()
