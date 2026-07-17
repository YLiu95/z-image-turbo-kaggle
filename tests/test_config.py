from __future__ import annotations

from pathlib import Path

import pytest
import torch

from zimage_turbo import EditConfig, GenerationConfig, RuntimeConfig


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"width": 1000}, "multiple of 16"),
        ({"height": 128}, "between 256 and 1536"),
        ({"width": 1024, "height": 1024, "steps": 0}, "steps"),
        ({"seed": -1}, "seed"),
        ({"num_images": 0}, "num_images"),
        ({"guidance": 1.0}, "exactly 0.0"),
        ({"max_prompt_tokens": 513}, "max_prompt_tokens"),
    ],
)
def test_generation_config_rejects_unsafe_values(overrides, message) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        GenerationConfig(**overrides)


def test_generation_config_rejects_pixel_budget() -> None:
    with pytest.raises(ValueError, match="total pixels"):
        GenerationConfig(width=1024, height=1280)


@pytest.mark.parametrize(
    ("steps", "strength", "expected"),
    [(9, 0.6, 6), (9, 0.5, 5), (9, 1.0, 9), (9, 0.01, 1)],
)
def test_edit_effective_steps_match_diffusers(steps, strength, expected) -> None:
    assert EditConfig(steps=steps, strength=strength).effective_steps == expected


@pytest.mark.parametrize("strength", [0.0, -0.1, 1.1, float("nan")])
def test_edit_strength_is_bounded(strength) -> None:
    with pytest.raises(ValueError, match="strength"):
        EditConfig(strength=strength)


@pytest.mark.parametrize("mode", ["cover", "contain", "stretch"])
def test_edit_resize_modes(mode) -> None:
    assert EditConfig(resize_mode=mode).resize_mode == mode


def test_runtime_rejects_working_paths() -> None:
    with pytest.raises(ValueError, match="/kaggle/working"):
        RuntimeConfig(output_dir=Path("/kaggle/working/../working/results"))


def test_runtime_rejects_ram_ceiling_above_absolute_limit() -> None:
    with pytest.raises(ValueError, match="ram_ceiling_bytes"):
        RuntimeConfig(ram_ceiling_bytes=27_000_000_001)


def test_runtime_rejects_unavailable_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is required"):
        RuntimeConfig()


@pytest.mark.parametrize(
    ("factory", "overrides"),
    [
        (GenerationConfig, {"steps": 9.5}),
        (GenerationConfig, {"seed": 1.5}),
        (GenerationConfig, {"num_images": 1.5}),
        (GenerationConfig, {"max_prompt_tokens": 12.5}),
        (GenerationConfig, {"guidance": False}),
        (EditConfig, {"strength": True}),
        (RuntimeConfig, {"primary_device": 0.5}),
        (RuntimeConfig, {"offline": "False"}),
    ],
)
def test_config_rejects_incompatible_scalar_types(factory, overrides) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory(**overrides)
