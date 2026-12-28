from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from burstpick import ingest, synth
from tests.conftest import requires_ffmpeg

SMALL = synth.SceneSpec(seed=5, kind="portrait", width=384, height=256)


@pytest.mark.parametrize("variant", synth.VARIANTS)
def test_every_variant_renders(variant: str) -> None:
    img = synth.render(SMALL, variant, seed=1)
    assert img.shape == (256, 384, 3) and img.dtype == np.uint8


def test_render_is_deterministic() -> None:
    a = synth.render(SMALL, "hero", seed=3)
    b = synth.render(SMALL, "hero", seed=3)
    assert np.array_equal(a, b)


def test_unknown_variant_rejected() -> None:
    with pytest.raises(ValueError):
        synth.render(SMALL, "tilt-shift")


def test_exposure_variants_move_the_histogram() -> None:
    hero = synth.render(SMALL, "hero", seed=1).mean()
    assert synth.render(SMALL, "overexposed", seed=1).mean() > hero + 60
    assert synth.render(SMALL, "underexposed", seed=1).mean() < hero * 0.4


@pytest.mark.parametrize("kind", ["portrait", "flower", "landscape"])
def test_scene_kinds(kind: str) -> None:
    spec = synth.SceneSpec(seed=9, kind=kind, width=256, height=192)  # type: ignore[arg-type]
    layers = synth.build_layers(spec)
    assert layers.background.shape == (192, 256, 3)
    assert 0.0 < float(layers.alpha.mean()) <= 1.0


def test_make_shoot_writes_jpegs_labels_and_exif(tmp_path: Path) -> None:
    frames = synth.make_shoot(
        tmp_path, n_bursts=2, frames_per_burst=3, n_singles=1, size=(320, 224)
    )
    assert len(frames) == 2 * 3 + 1 + 1
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert len(labels) == len(frames)
    assert sum(f.is_best for f in frames if f.burst == 0) == 1
    info, w, h = ingest.read_exif(tmp_path / frames[0].file)
    assert (w, h) == (320, 224) and info.timestamp is not None and info.aperture is not None
    t0 = ingest.read_exif(tmp_path / frames[0].file)[0].timestamp
    t1 = ingest.read_exif(tmp_path / frames[1].file)[0].timestamp
    assert t0 is not None and t1 is not None and 0.05 < t1 - t0 < 0.2


@requires_ffmpeg
def test_make_video_writes_clip_and_truth(tmp_path: Path) -> None:
    out = tmp_path / "clip.mp4"
    truth = synth.make_video(out, size=(320, 180), fps=12, shots=2, seconds_per_shot=1.5)
    assert out.stat().st_size > 1000
    assert len(truth) == 2 * 18
    assert any(t["is_good"] for t in truth) and any(t["whip"] for t in truth)
    info = ingest.probe_video(out)
    assert (info.width, info.height) == (320, 180)
    assert info.duration == pytest.approx(3.0, abs=0.2)
