from __future__ import annotations

import json
import os
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps


def normalize_text(value: str | Path) -> str:
    return unicodedata.normalize("NFC", str(value))


def ensure_not_working_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("paths must be absolute")
    resolved = path.resolve(strict=False)
    working = Path("/kaggle/working")
    if resolved == working or resolved.is_relative_to(working):
        raise ValueError(f"/kaggle/working is forbidden: {resolved}")
    return resolved


def sanitize_filename_component(value: str | Path, fallback: str = "image") -> str:
    normalized = normalize_text(value)
    cleaned = "".join(
        character
        for character in normalized
        if character not in {"/", "\\"} and unicodedata.category(character) != "Cc"
    )
    if cleaned in {"", ".", ".."}:
        cleaned = fallback
    if Path(cleaned).name != cleaned or cleaned in {".", ".."}:
        raise ValueError("filename component contains traversal")
    return cleaned


def create_run_directory(base_dir: str | Path, operation: str) -> Path:
    base = ensure_not_working_path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    stem = f"{sanitize_filename_component(operation, 'run')}-{timestamp}"
    for suffix in range(10_000):
        candidate = base / (stem if suffix == 0 else f"{stem}-{suffix:03d}")
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("unable to create a collision-free output directory")


def atomic_save_png(image: Image.Image, destination: str | Path) -> Path:
    path = ensure_not_working_path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(payload: dict[str, Any], destination: str | Path) -> Path:
    path = ensure_not_working_path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.close(descriptor)
        except OSError:
            pass
        temporary.unlink(missing_ok=True)
        raise
    return path


def load_source_image(
    source: str | Path,
    *,
    before_decode: Callable[[int], None] | None = None,
    max_source_pixels: int = 64 * 1024 * 1024,
) -> tuple[Image.Image, dict[str, Any]]:
    original_path = normalize_text(source)
    path = ensure_not_working_path(source)
    if not path.is_file():
        raise FileNotFoundError(f"source image does not exist: {path}")
    with Image.open(path) as opened:
        original_size = list(opened.size)
        original_mode = opened.mode
        source_pixels = opened.width * opened.height
        if source_pixels > max_source_pixels:
            raise ValueError(
                f"source image has {source_pixels:,} pixels; maximum is "
                f"{max_source_pixels:,}"
            )
        if before_decode is not None:
            before_decode(source_pixels)
        orientation = int(opened.getexif().get(274, 1))
        transposed = ImageOps.exif_transpose(opened)
        image = transposed.convert("RGB").copy()
    details = {
        "original_path": original_path,
        "resolved_path": str(path),
        "original_size": original_size,
        "original_mode": original_mode,
        "exif_orientation": orientation,
        "exif_transposed": orientation not in {0, 1},
    }
    return image, details


def resize_image(
    image: Image.Image, width: int, height: int, mode: str
) -> Image.Image:
    target = (width, height)
    source = image.convert("RGB")
    if mode == "stretch":
        return source.resize(target, Image.Resampling.LANCZOS)
    if mode == "cover":
        return ImageOps.fit(
            source,
            target,
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5),
        )
    if mode == "contain":
        contained = ImageOps.contain(source, target, method=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", target, color=(0, 0, 0))
        offset = ((width - contained.width) // 2, (height - contained.height) // 2)
        canvas.paste(contained, offset)
        return canvas
    raise ValueError("resize mode must be 'cover', 'contain', or 'stretch'")
