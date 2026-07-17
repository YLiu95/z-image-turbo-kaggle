from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from zimage_turbo.io import (
    atomic_save_png,
    atomic_write_json,
    ensure_not_working_path,
    load_source_image,
    resize_image,
    sanitize_filename_component,
)


def test_unicode_filename_preserves_chinese_and_symbols() -> None:
    assert sanitize_filename_component("中文☆作品") == "中文☆作品"


def test_filename_strips_only_controls_and_separators() -> None:
    assert sanitize_filename_component("../中\x00文\\☆") == "..中文☆"
    assert sanitize_filename_component("..") == "image"


def test_working_traversal_is_rejected() -> None:
    with pytest.raises(ValueError, match="forbidden"):
        ensure_not_working_path("/kaggle/working/../working/result.png")


@pytest.mark.parametrize("mode", ["cover", "contain", "stretch"])
def test_resize_modes_have_exact_dimensions(mode) -> None:
    source = Image.new("RGB", (80, 40), "red")
    resized = resize_image(source, 64, 64, mode)
    assert resized.size == (64, 64)
    assert resized.mode == "RGB"
    if mode == "contain":
        pixels = np.asarray(resized)
        assert np.all(pixels[0] == 0)
        assert np.all(pixels[32, 32] == [255, 0, 0])


def test_atomic_png_and_utf8_metadata(tmp_path) -> None:
    image_path = tmp_path / "中文☆.png"
    metadata_path = tmp_path / "中文☆.json"
    atomic_save_png(Image.new("RGB", (16, 16), "blue"), image_path)
    atomic_write_json({"提示": "山水☆"}, metadata_path)
    with Image.open(image_path) as reopened:
        assert reopened.size == (16, 16)
    raw = metadata_path.read_text(encoding="utf-8")
    assert "山水☆" in raw
    assert json.loads(raw) == {"提示": "山水☆"}
    assert not list(tmp_path.glob("*.tmp"))


def test_source_pixel_limit_is_checked_before_decode(tmp_path) -> None:
    source = tmp_path / "large.png"
    Image.new("RGB", (20, 20), "white").save(source)
    with pytest.raises(ValueError, match="maximum"):
        load_source_image(source, max_source_pixels=100)
