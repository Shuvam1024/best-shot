from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from best_shot import ingest
from tests.conftest import write_jpeg


def test_scan_photos_filters_extensions_and_hidden(tmp_path: Path, textured: np.ndarray) -> None:
    write_jpeg(tmp_path / "a.JPG", textured)
    write_jpeg(tmp_path / "sub" / "b.jpeg", textured)
    Image.fromarray(textured).save(tmp_path / "c.png")
    (tmp_path / "notes.txt").write_text("x")
    write_jpeg(tmp_path / ".hidden" / "d.jpg", textured)
    names = [p.name for p in ingest.scan_photos(tmp_path)]
    assert names == ["a.JPG", "c.png", "b.jpeg"]
    assert len(ingest.scan_photos(tmp_path, recursive=False)) == 2


def test_scan_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(ingest.IngestError):
        ingest.scan_photos(tmp_path / "nope")


def test_exif_is_parsed_with_subseconds(tmp_path: Path, textured: np.ndarray) -> None:
    when = datetime(2026, 6, 1, 18, 30, 5)
    p = write_jpeg(tmp_path / "x.jpg", textured, when=when, subsec="25")
    info, w, h = ingest.read_exif(p)
    assert info.timestamp == pytest.approx(when.timestamp() + 0.25)
    assert info.camera == "TestCam X1"
    assert info.lens == "TestLens 85mm F1.4"
    assert info.aperture == pytest.approx(2.8)
    assert info.iso == 400
    assert info.focal_length == pytest.approx(85.0)
    assert info.shutter_label == "1/500s"
    assert (w, h) == (320, 240)


def test_orientation_swaps_size_and_load_rotates(tmp_path: Path, textured: np.ndarray) -> None:
    p = write_jpeg(tmp_path / "r.jpg", textured, orientation=6)
    _, w, h = ingest.read_exif(p)
    assert (w, h) == (240, 320)
    assert ingest.load_image(p, 1024).shape == (320, 240, 3)


def test_missing_exif_is_tolerated(tmp_path: Path, textured: np.ndarray) -> None:
    p = tmp_path / "plain.png"
    Image.fromarray(textured).save(p)
    info, _, _ = ingest.read_exif(p)
    assert info.timestamp is None and info.camera is None


def test_content_hash_modes(tmp_path: Path, rng: np.random.Generator) -> None:
    big = tmp_path / "big.bin"
    data = rng.integers(0, 255, 400_000, dtype=np.uint8).tobytes()
    big.write_bytes(data)
    fast = ingest.content_hash(big, "fast")
    full = ingest.content_hash(big, "full")
    assert fast != full and len(fast) == 64
    # A change in the middle is only visible to the full hash.
    mid = bytearray(data)
    mid[200_000] ^= 0xFF
    big.write_bytes(bytes(mid))
    assert ingest.content_hash(big, "fast") == fast
    assert ingest.content_hash(big, "full") != full


def test_load_image_downscales(tmp_path: Path, rng: np.random.Generator) -> None:
    arr = (rng.random((900, 1200, 3)) * 255).astype(np.uint8)
    p = write_jpeg(tmp_path / "big.jpg", arr)
    out = ingest.load_image(p, max_side=400)
    assert max(out.shape[:2]) == 400 and out.dtype == np.uint8


def test_corrupt_file_is_skipped(tmp_path: Path, textured: np.ndarray) -> None:
    write_jpeg(tmp_path / "ok.jpg", textured)
    (tmp_path / "bad.jpg").write_bytes(b"not a jpeg")
    records, skipped = ingest.ingest_photos(tmp_path)
    assert [r.id for r in records] == ["ok.jpg"]
    assert skipped and skipped[0][0].name == "bad.jpg"


def test_ingest_orders_by_capture_time(tmp_path: Path, textured: np.ndarray) -> None:
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    write_jpeg(tmp_path / "z_first.jpg", textured, when=t0)
    write_jpeg(tmp_path / "a_second.jpg", textured, when=t0 + timedelta(seconds=1))
    records, _ = ingest.ingest_photos(tmp_path)
    assert [r.id for r in records] == ["z_first.jpg", "a_second.jpg"]
    assert [r.order for r in records] == [0, 1]


def test_detect_shots_finds_cuts_and_ignores_noise(rng: np.random.Generator) -> None:
    d = list(rng.uniform(0.01, 0.05, 60))
    d[20] = 0.9
    d[45] = 0.7
    assert ingest.detect_shots(d, fps=4.0) == [0, 20, 45]


def test_detect_shots_respects_min_length() -> None:
    d = [0.0, 0.02, 0.9, 0.9, 0.02, 0.02]
    assert ingest.detect_shots(d, fps=4.0, min_shot_s=0.5) == [0, 2]


def test_adaptive_sample_is_denser_with_motion() -> None:
    times = [i / 4 for i in range(40)]
    static = ingest.adaptive_sample([0.001] * 40, times, [0])
    moving = ingest.adaptive_sample([0.05] * 40, times, [0])
    assert len(moving) > 2 * len(static)
    assert static[0] == 0 and ingest.adaptive_sample([0.0] * 40, times, [0, 20]).count(20) == 1


def test_parse_exif_datetime_rejects_garbage() -> None:
    assert ingest.parse_exif_datetime("garbage") is None
    assert ingest.parse_exif_datetime(None) is None
    assert ingest.parse_exif_datetime("2026:01:02 03:04:05") is not None


def test_heic_photos_are_found(tmp_path: Path) -> None:
    (tmp_path / "IMG_0001.HEIC").write_bytes(b"x")
    (tmp_path / "IMG_0002.heif").write_bytes(b"x")
    assert [p.name for p in ingest.scan_photos(tmp_path)] == ["IMG_0001.HEIC", "IMG_0002.heif"]


def test_heic_without_its_decoder_is_skipped_with_an_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "HEIF_AVAILABLE", False)
    (tmp_path / "IMG_0001.heic").write_bytes(b"not decodable here")
    records, skipped = ingest.ingest_photos(tmp_path)
    assert records == [] and len(skipped) == 1
    assert "best-shot[heic]" in skipped[0][1]


def test_heic_round_trip(tmp_path: Path, textured: np.ndarray) -> None:
    pytest.importorskip("pillow_heif")
    path = tmp_path / "phone.heic"
    Image.fromarray(textured).save(path, format="HEIF", quality=90)
    _, w, h = ingest.read_exif(path)
    assert (w, h) == (textured.shape[1], textured.shape[0])
    rgb = ingest.load_image(path, max_side=64)
    assert rgb.dtype == np.uint8 and max(rgb.shape[:2]) == 64
