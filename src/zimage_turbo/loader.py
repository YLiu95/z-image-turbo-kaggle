from __future__ import annotations

import gc
import hashlib
import os
import threading
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .config import MODEL_ID, MODEL_REVISION, RuntimeConfig
from .memory import (
    RAMMonitor,
    SnapshotIncompleteError,
    audit_pipeline,
    cuda_memory_metrics,
)


_SNAPSHOT_MANIFEST: dict[str, tuple[int, str, str]] = {
    "model_index.json": (457, "git", "600316ba7594b1108b8da299b584deb8a890e435"),
    "scheduler/scheduler_config.json": (
        487,
        "git",
        "9c0dc36e054cf6fdaa4e5eb00e71b13cb918ca00",
    ),
    "text_encoder/config.json": (
        2_379,
        "git",
        "6263f9045a47d3adf475b6459e74ab4415341d07",
    ),
    "text_encoder/generation_config.json": (
        166,
        "git",
        "753bf1b48aa73565457037d476dea5440f36d0d5",
    ),
    "text_encoder/model.safetensors": (
        3_324_205_698,
        "sha256",
        "009b9b6cae0991b184986f646c26d11766b3548b1b98c49c7371d00072f89df9",
    ),
    "tokenizer/added_tokens.json": (
        707,
        "git",
        "b54f9135e44c1e81047e8d05cb027af8bc039eed",
    ),
    "tokenizer/chat_template.jinja": (
        4_168,
        "git",
        "01be9b307daa2d425f7c168c9fb145a286e0afb4",
    ),
    "tokenizer/merges.txt": (
        1_671_853,
        "git",
        "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
    ),
    "tokenizer/special_tokens_map.json": (
        613,
        "git",
        "ac23c0aaa2434523c494330aeb79c58395378103",
    ),
    "tokenizer/tokenizer_config.json": (
        5_404,
        "git",
        "ddaf69808214a44fdd26d3785b66c1367c78277a",
    ),
    "tokenizer/vocab.json": (
        3_383_407,
        "git",
        "6bce3a0a3866c4791a74d83d78f6824c3af64ec3",
    ),
    "transformer/config.json": (
        1_294,
        "git",
        "c53b610abf987e9464ea412d299174e37fe7545a",
    ),
    "transformer/diffusion_pytorch_model.safetensors": (
        3_288_151_472,
        "sha256",
        "95a994771b68d5880b156414a2577e05307f2080d7f42765d76f362ae60dd89a",
    ),
    "vae/config.json": (
        936,
        "git",
        "d6b37da766e58936d9371cd710d388cb2f0b8319",
    ),
    "vae/diffusion_pytorch_model.safetensors": (
        167_666_902,
        "sha256",
        "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
    ),
}


def _hash_file(path: Path, algorithm: str, size: int) -> str:
    digest = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1()
    if algorithm == "git":
        digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def validate_snapshot(snapshot_path: str | Path, monitor: RAMMonitor | None = None) -> Path:
    snapshot = Path(snapshot_path).resolve(strict=False)
    if snapshot.name != MODEL_REVISION:
        raise SnapshotIncompleteError(
            f"snapshot directory must be the pinned revision {MODEL_REVISION}"
        )
    for relative_path, (expected_size, algorithm, expected_digest) in _SNAPSHOT_MANIFEST.items():
        if monitor is not None:
            monitor.check(f"verify:{relative_path}")
        path = snapshot / relative_path
        if not path.is_file():
            raise SnapshotIncompleteError(f"snapshot file is missing: {relative_path}")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise SnapshotIncompleteError(
                f"snapshot file has wrong size: {relative_path} "
                f"({actual_size} != {expected_size})"
            )
        actual_digest = _hash_file(path, algorithm, expected_size)
        if actual_digest != expected_digest:
            raise SnapshotIncompleteError(
                f"snapshot checksum failed for {relative_path}"
            )

    from safetensors import safe_open

    for relative_path in (
        "text_encoder/model.safetensors",
        "transformer/diffusion_pytorch_model.safetensors",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        try:
            with safe_open(snapshot / relative_path, framework="pt", device="cpu") as handle:
                if not list(handle.keys()):
                    raise SnapshotIncompleteError(f"empty safetensors file: {relative_path}")
        except SnapshotIncompleteError:
            raise
        except Exception as error:
            raise SnapshotIncompleteError(
                f"invalid safetensors file: {relative_path}"
            ) from error
    return snapshot


def _cached_snapshot_path(cache_dir: Path) -> Path:
    repository = f"models--{MODEL_ID.replace('/', '--')}"
    return cache_dir / repository / "snapshots" / MODEL_REVISION


def _download_snapshot(config: RuntimeConfig, monitor: RAMMonitor) -> Path:
    from huggingface_hub import snapshot_download

    monitor.check("before-download")
    kwargs = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "cache_dir": str(config.cache_dir),
        "allow_patterns": list(_SNAPSHOT_MANIFEST),
        "force_download": False,
        "local_files_only": config.offline,
    }
    try:
        snapshot = Path(snapshot_download(**kwargs))
    except Exception as network_error:
        cached = _cached_snapshot_path(config.cache_dir)
        try:
            return validate_snapshot(cached, monitor)
        except Exception:
            raise network_error
    monitor.check("after-download")
    return validate_snapshot(snapshot, monitor)


def _is_cuda_oom(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, torch.cuda.OutOfMemoryError):
            return True
        message = str(current).lower()
        if "cuda" in message and "out of memory" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _clear_exception_tracebacks(error: BaseException) -> None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


def _clear_cuda() -> None:
    gc.collect()
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            torch.cuda.empty_cache()


@contextmanager
def _single_cuda_context(index: int):
    previous_local_rank = os.environ.get("LOCAL_RANK")
    os.environ["LOCAL_RANK"] = str(index)
    try:
        with torch.cuda.device(index):
            yield
    finally:
        if previous_local_rank is None:
            os.environ.pop("LOCAL_RANK", None)
        else:
            os.environ["LOCAL_RANK"] = previous_local_rank


def _bnb_cuda_probe(device_indices: list[int]) -> None:
    import bitsandbytes as bnb
    from bitsandbytes.cextension import BNB_BACKEND, lib

    if str(BNB_BACKEND).upper().split(".")[-1] != "CUDA":
        raise RuntimeError(f"bitsandbytes CUDA backend is required, got {BNB_BACKEND}")
    if not getattr(lib, "compiled_with_cuda", False):
        raise RuntimeError("bitsandbytes native library was not compiled with CUDA")
    for index in device_indices:
        device = torch.device("cuda", index)
        layer = bnb.nn.Linear4bit(
            64,
            64,
            bias=False,
            compute_dtype=torch.bfloat16,
            compress_statistics=True,
            quant_type="nf4",
            quant_storage=torch.uint8,
        ).to(device)
        source = torch.randn(1, 64, device=device, dtype=torch.bfloat16)
        with torch.inference_mode():
            output = layer(source)
        torch.cuda.synchronize(index)
        if output.device != device or output.dtype != torch.bfloat16:
            raise RuntimeError(f"bitsandbytes NF4 probe failed on CUDA device {index}")
        if not torch.isfinite(output).all():
            raise RuntimeError(f"bitsandbytes NF4 probe produced non-finite output on {index}")
        del output, source, layer
    _clear_cuda()


class ZImageEngine:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.t2i_pipe: Any | None = None
        self.img2img_pipe: Any | None = None
        self.snapshot_path: Path | None = None
        self.device_audit: dict[str, Any] | None = None
        self.load_metrics: dict[str, Any] | None = None
        self.used_device_indices: tuple[int, ...] = ()
        self._lifecycle_lock = threading.RLock()
        self._generation_lock = threading.Lock()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.monitor = RAMMonitor(
            config.ram_ceiling_bytes,
            config.ram_poll_interval,
            config.log_dir / f"memory-{timestamp}.jsonl",
        )

    @property
    def is_loaded(self) -> bool:
        return self.t2i_pipe is not None and self.img2img_pipe is not None

    def _balanced_devices(self) -> list[int]:
        if torch.cuda.device_count() < 2:
            raise RuntimeError("balanced placement requires both T4 GPUs")
        return [0, 1]

    def _balanced_max_memory(self, devices: list[int]) -> dict[int, int]:
        reserve = 1_500_000_000
        result: dict[int, int] = {}
        for index in devices:
            total = torch.cuda.get_device_properties(index).total_memory
            free, _ = torch.cuda.mem_get_info(index)
            budget = min(total - reserve, free - reserve)
            if budget <= 0:
                raise RuntimeError(f"CUDA device {index} has insufficient memory")
            result[index] = budget
        return result

    def _load_once(self, snapshot: Path, placement: str) -> None:
        from diffusers import ZImageImg2ImgPipeline, ZImagePipeline

        devices = (
            [self.config.primary_device]
            if placement == "single"
            else self._balanced_devices()
        )
        _bnb_cuda_probe(devices)
        device_map = "cuda" if placement == "single" else "balanced"
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.bfloat16,
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "use_safetensors": True,
            "local_files_only": True,
        }
        if placement == "balanced":
            load_kwargs["max_memory"] = self._balanced_max_memory(devices)

        base: Any | None = None
        image_view: Any | None = None
        try:
            self.monitor.check("before-model-load", required_headroom_bytes=9_000_000_000)
            if placement == "single":
                with _single_cuda_context(self.config.primary_device):
                    base = ZImagePipeline.from_pretrained(str(snapshot), **load_kwargs)
            else:
                with torch.cuda.device(self.config.primary_device):
                    base = ZImagePipeline.from_pretrained(str(snapshot), **load_kwargs)
            self.monitor.check("after-model-load", required_headroom_bytes=1_000_000_000)

            text_encoder = base.text_encoder
            if hasattr(text_encoder, "set_attn_implementation"):
                text_encoder.set_attn_implementation("sdpa")
            base.set_progress_bar_config(disable=True)
            image_view = ZImageImg2ImgPipeline.from_pipe(base, torch_dtype=None)
            image_view.set_progress_bar_config(disable=True)
            for component_name in (
                "text_encoder",
                "tokenizer",
                "transformer",
                "vae",
                "scheduler",
            ):
                if getattr(base, component_name) is not getattr(image_view, component_name):
                    raise RuntimeError(
                        f"from_pipe duplicated the shared {component_name} component"
                    )

            audit = audit_pipeline(base, devices, strict_quantization=True)
            self.t2i_pipe = base
            self.img2img_pipe = image_view
            self.device_audit = audit
            self.used_device_indices = tuple(devices)
            self.load_metrics = {
                "placement": placement,
                "cuda": cuda_memory_metrics(devices),
                "ram": self.monitor.snapshot(),
            }
        except BaseException:
            image_view = None
            base = None
            self.t2i_pipe = None
            self.img2img_pipe = None
            self.device_audit = None
            self.used_device_indices = ()
            _clear_cuda()
            raise

    def load(self) -> "ZImageEngine":
        with self._lifecycle_lock:
            if self.is_loaded:
                return self
            for directory in (
                self.config.cache_dir,
                self.config.output_dir,
                self.config.log_dir,
            ):
                directory.mkdir(parents=True, exist_ok=True)
            self.monitor.start()
            try:
                snapshot = _download_snapshot(self.config, self.monitor)
                self.snapshot_path = snapshot
                if self.config.placement == "balanced":
                    self._load_once(snapshot, "balanced")
                else:
                    retry_balanced = False
                    try:
                        self._load_once(snapshot, "single")
                    except BaseException as error:
                        if self.config.placement != "auto" or not _is_cuda_oom(error):
                            raise
                        _clear_exception_tracebacks(error)
                        retry_balanced = True
                    if retry_balanced:
                        _clear_cuda()
                        self.monitor.check("before-balanced-oom-retry")
                        self._load_once(snapshot, "balanced")
                return self
            except BaseException:
                self.t2i_pipe = None
                self.img2img_pipe = None
                self.device_audit = None
                self.used_device_indices = ()
                _clear_cuda()
                self.monitor.stop()
                raise

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        from .t2i import generate

        return generate(self, *args, **kwargs)

    def edit(self, *args: Any, **kwargs: Any) -> Any:
        from .img_edit import edit

        return edit(self, *args, **kwargs)

    def unload(self) -> dict[str, Any]:
        with self._generation_lock, self._lifecycle_lock:
            self.monitor.set_stage("unload")
            self.img2img_pipe = None
            self.t2i_pipe = None
            self.device_audit = None
            self.snapshot_path = None
            self.used_device_indices = ()
            gc.collect()
            _clear_cuda()
            metrics = cuda_memory_metrics()
            self.monitor.sample_once()
            self.monitor.stop()
            return metrics


_ENGINE_LOCK = threading.RLock()
_ENGINE: ZImageEngine | None = None


def get_engine(config: RuntimeConfig | None = None) -> ZImageEngine:
    global _ENGINE
    requested = config if config is not None else RuntimeConfig()
    with _ENGINE_LOCK:
        if _ENGINE is not None and _ENGINE.config == requested:
            return _ENGINE
        if _ENGINE is not None:
            _ENGINE.unload()
        _ENGINE = ZImageEngine(requested)
        return _ENGINE


def unload_engine() -> dict[str, Any]:
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            return cuda_memory_metrics() if torch.cuda.is_available() else {}
        engine = _ENGINE
        _ENGINE = None
        return engine.unload()
