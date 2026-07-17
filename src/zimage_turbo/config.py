from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


MODEL_ID = "unsloth/Z-Image-Turbo-unsloth-bnb-4bit"
MODEL_REVISION = "46c16987e6b5ede9c1108441f79c2823038b86a1"
ABSOLUTE_RAM_CEILING_BYTES = 27_000_000_000
MAX_PIXELS = 1024 * 1024
MIN_DIMENSION = 256
MAX_DIMENSION = 1536
MAX_SEED = 2**63 - 1


def _validated_kaggle_path(value: str | Path, field_name: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path under /kaggle")
    resolved = path.resolve(strict=False)
    kaggle_root = Path("/kaggle")
    working_root = Path("/kaggle/working")
    if not resolved.is_relative_to(kaggle_root):
        raise ValueError(f"{field_name} must be under /kaggle: {resolved}")
    if resolved == working_root or resolved.is_relative_to(working_root):
        raise ValueError(f"{field_name} must not be under /kaggle/working: {resolved}")
    return resolved


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    cache_dir: Path = Path("/kaggle/z-image-turbo/models/huggingface")
    output_dir: Path = Path("/kaggle/z-image-turbo/outputs")
    log_dir: Path = Path("/kaggle/z-image-turbo/logs")
    primary_device: int = 0
    placement: Literal["single", "balanced", "auto"] = "auto"
    ram_ceiling_bytes: int = ABSOLUTE_RAM_CEILING_BYTES
    ram_poll_interval: float = 0.25
    offline: bool = False

    def __post_init__(self) -> None:
        if self.model_id != MODEL_ID:
            raise ValueError(f"model_id is fixed to {MODEL_ID!r}")
        if self.revision != MODEL_REVISION:
            raise ValueError(f"revision is fixed to {MODEL_REVISION!r}")

        for name in ("cache_dir", "output_dir", "log_dir"):
            object.__setattr__(self, name, _validated_kaggle_path(getattr(self, name), name))

        if self.placement not in {"single", "balanced", "auto"}:
            raise ValueError("placement must be 'single', 'balanced', or 'auto'")
        if (
            isinstance(self.primary_device, bool)
            or not isinstance(self.primary_device, int)
            or self.primary_device < 0
        ):
            raise ValueError("primary_device must be a non-negative CUDA device index")
        if (
            isinstance(self.ram_ceiling_bytes, bool)
            or not isinstance(self.ram_ceiling_bytes, int)
            or not 0 < self.ram_ceiling_bytes <= ABSOLUTE_RAM_CEILING_BYTES
        ):
            raise ValueError(
                f"ram_ceiling_bytes must be in (0, {ABSOLUTE_RAM_CEILING_BYTES}]"
            )
        if (
            isinstance(self.ram_poll_interval, bool)
            or not isinstance(self.ram_poll_interval, (int, float))
            or not math.isfinite(self.ram_poll_interval)
            or not 0 < self.ram_poll_interval <= 0.25
        ):
            raise ValueError("ram_poll_interval must be in (0, 0.25] seconds")
        if not isinstance(self.offline, bool):
            raise TypeError("offline must be a bool")

        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is required; CPU placement and offload are unsupported")
        if self.primary_device >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device {self.primary_device} is unavailable; "
                f"found {torch.cuda.device_count()} device(s)"
            )
        if self.placement == "balanced" and torch.cuda.device_count() < 2:
            raise ValueError("balanced placement requires at least two CUDA devices")


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    width: int = 1024
    height: int = 1024
    steps: int = 9
    seed: int = 42
    num_images: int = 1
    guidance: float = 0.0
    max_prompt_tokens: int = 512

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if not MIN_DIMENSION <= value <= MAX_DIMENSION:
                raise ValueError(
                    f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION}"
                )
            if value % 16:
                raise ValueError(f"{name} must be a multiple of 16")
        if self.width * self.height > MAX_PIXELS:
            raise ValueError(f"total pixels must not exceed {MAX_PIXELS}")
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, int)
            or not 1 <= self.steps <= 50
        ):
            raise ValueError("steps must be an integer in [1, 50]; 8-9 is recommended")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= MAX_SEED
        ):
            raise ValueError(f"seed must be an integer in [0, {MAX_SEED}]")
        if (
            isinstance(self.num_images, bool)
            or not isinstance(self.num_images, int)
            or not 1 <= self.num_images <= 64
        ):
            raise ValueError("num_images must be an integer in [1, 64]")
        if (
            isinstance(self.guidance, bool)
            or not isinstance(self.guidance, (int, float))
            or not math.isfinite(self.guidance)
            or self.guidance != 0.0
        ):
            raise ValueError(
                "guidance must be exactly 0.0 for Z-Image-Turbo; CFG/negative prompting "
                "is intentionally unsupported"
            )
        if (
            isinstance(self.max_prompt_tokens, bool)
            or not isinstance(self.max_prompt_tokens, int)
            or not 1 <= self.max_prompt_tokens <= 512
        ):
            raise ValueError("max_prompt_tokens must be an integer in [1, 512]")


@dataclass(frozen=True, slots=True)
class EditConfig(GenerationConfig):
    strength: float = 0.6
    resize_mode: Literal["cover", "contain", "stretch"] = "cover"
    effective_steps: int = field(init=False)

    def __post_init__(self) -> None:
        super(EditConfig, self).__post_init__()
        if (
            isinstance(self.strength, bool)
            or not isinstance(self.strength, (int, float))
            or not math.isfinite(self.strength)
            or not 0 < self.strength <= 1
        ):
            raise ValueError("strength must be finite and in (0, 1]")
        if self.resize_mode not in {"cover", "contain", "stretch"}:
            raise ValueError("resize_mode must be 'cover', 'contain', or 'stretch'")

        # This mirrors ZImageImg2ImgPipeline.get_timesteps exactly.
        init_timestep = min(self.steps * self.strength, self.steps)
        start = int(max(self.steps - init_timestep, 0))
        effective = self.steps - start
        if effective < 1:
            raise ValueError("steps and strength produce zero effective denoising steps")
        object.__setattr__(self, "effective_steps", effective)


@dataclass(slots=True)
class GenerationResult:
    image: Any
    output_path: Path
    metadata_path: Path
    seed: int
    elapsed_seconds: float
    memory_metrics: dict[str, Any]
