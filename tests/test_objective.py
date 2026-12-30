from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from best_shot import objective as O


def _horizon(tilt_deg: float, size: tuple[int, int] = (360, 540), seed: int = 0) -> np.ndarray:
    """Bright sky over darker sea; the boundary rises to the right by tilt_deg."""
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    line = h * 0.5 - (xx - w / 2) * np.tan(np.radians(tilt_deg))
    cover = np.clip(line - yy + 0.5, 0.0, 1.0)  # anti-aliased, as a lens renders it
    img = (0.35 + 0.45 * cover).astype(np.float32)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 0.02, size=img.shape).astype(np.float32), 0, 1)


@pytest.mark.parametrize("tilt", [-4.0, -1.5, 0.0, 2.0, 6.0])
def test_horizon_tilt_is_measured(tilt: float) -> None:
    got, strength = O.horizon_tilt(_horizon(tilt))
    assert got == pytest.approx(tilt, abs=0.35)
    assert strength > 0.3


def test_texture_has_no_horizon() -> None:
    noise = np.random.default_rng(1).random((360, 540)).astype(np.float32)
    _, strength = O.horizon_tilt(noise)
    assert strength < 0.2


def test_flat_and_tiny_frames() -> None:
    assert O.horizon_tilt(np.zeros((100, 100), np.float32)) == (0.0, 0.0)
    assert O.horizon_tilt(np.zeros((8, 8), np.float32)) == (0.0, 0.0)


def test_region_sharpness_reads_the_box() -> None:
    fm = np.zeros((4, 4), np.float32)
    fm[:2, :2] = 0.9
    assert O.region_sharpness(fm, (0.0, 0.0, 0.5, 0.5)) == pytest.approx(0.9)
    assert O.region_sharpness(fm, (0.5, 0.5, 0.5, 0.5)) == pytest.approx(0.0)
    assert O.region_sharpness(fm, None) == -1.0


@pytest.mark.parametrize(
    ("box", "cut"),
    [((0.3, 0.3, 0.3, 0.3), False), ((0.0, 0.3, 0.3, 0.3), True), ((0.75, 0.3, 0.25, 0.3), True),
     ((0.3, 0.0, 0.3, 0.3), True), ((0.3, 0.5, 0.3, 0.5), False), ((0.0, 0.0, 1.0, 1.0), False), (None, False)],
)  # fmt: skip
def test_edge_cut(box: O.Box | None, cut: bool) -> None:
    assert O.edge_cut(box) is cut


@pytest.mark.parametrize("quality", [10, 30, 60, 90])
def test_jpeg_quality_is_read_from_the_file(tmp_path: Path, quality: int) -> None:
    from PIL import Image

    p = tmp_path / f"q{quality}.jpg"
    Image.fromarray((np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)).save(
        p, quality=quality
    )
    assert O.jpeg_quality(p) == pytest.approx(quality, abs=4)


def test_jpeg_quality_of_other_files(tmp_path: Path) -> None:
    from PIL import Image

    p = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(p)
    assert O.jpeg_quality(p) == -1.0
    assert O.jpeg_quality(tmp_path / "missing.jpg") == -1.0
