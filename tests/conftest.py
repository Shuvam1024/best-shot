from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg not installed",
)


def write_jpeg(
    path: Path,
    rgb: np.ndarray,
    when: datetime | None = None,
    subsec: str | None = None,
    model: str = "TestCam X1",
    orientation: int | None = None,
    quality: int = 92,
) -> Path:
    img = Image.fromarray(rgb.astype(np.uint8))
    exif = Image.Exif()
    exif[271] = "TestCam"
    exif[272] = model
    if orientation is not None:
        exif[274] = orientation
    sub = exif.get_ifd(0x8769)
    if when is not None:
        sub[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
        if subsec:
            sub[37521] = subsec
    sub[33434] = 1 / 500
    sub[33437] = 2.8
    sub[34855] = 400
    sub[37386] = 85.0
    sub[42036] = "TestLens 85mm F1.4"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=quality, exif=exif)
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture
def textured(rng: np.random.Generator) -> np.ndarray:
    base = rng.random((240, 320, 3))
    return (base * 255).astype(np.uint8)
