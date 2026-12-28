from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from framecull import ingest, synth
from tests.conftest import requires_ffmpeg

pytestmark = [requires_ffmpeg, pytest.mark.video]


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    synth.make_video(path, size=(384, 216), fps=24, shots=3, seconds_per_shot=2.0)
    return path


def test_probe_reads_geometry(clip: Path) -> None:
    info = ingest.probe_video(clip)
    assert (info.width, info.height) == (384, 216)
    assert info.fps == pytest.approx(24.0)
    assert info.codec in {"h264", "mpeg4"}


def test_ingest_detects_three_shots(clip: Path) -> None:
    v = ingest.ingest_video(clip, sample_fps=6.0, max_side=320)
    assert len(v.shots) == 3
    starts = [round(s, 1) for s, _ in v.shots]
    assert starts == pytest.approx([0.0, 2.0, 4.0], abs=0.35)
    assert {f.shot for f in v.frames} == {0, 1, 2}


def test_frames_are_scaled_and_time_ordered(clip: Path) -> None:
    v = ingest.ingest_video(clip, sample_fps=6.0, max_side=320)
    times = [f.video_time for f in v.frames]
    assert times == sorted(times)
    for f in v.frames:
        assert f.pixels is not None and f.pixels.shape == (180, 320, 3)
        assert f.kind == "video" and f.id.startswith("clip.mp4#t=")


def test_frame_hashes_are_stable_and_unique(clip: Path) -> None:
    a = ingest.ingest_video(clip, sample_fps=6.0, max_side=320)
    b = ingest.ingest_video(clip, sample_fps=6.0, max_side=320)
    assert [f.content_hash for f in a.frames] == [f.content_hash for f in b.frames]
    assert len({f.content_hash for f in a.frames}) == len(a.frames)


def test_sampling_is_adaptive(clip: Path) -> None:
    v = ingest.ingest_video(clip, sample_fps=6.0, max_side=320)
    assert len(v.frames) < v.decoded


def test_missing_and_non_video_inputs(tmp_path: Path) -> None:
    with pytest.raises(ingest.IngestError):
        ingest.ingest_video(tmp_path / "nope.mp4")
    bogus = tmp_path / "bogus.mp4"
    bogus.write_bytes(b"\x00" * 1000)
    with pytest.raises(ingest.IngestError):
        ingest.ingest_video(bogus)


def test_frame_signature_shapes() -> None:
    hist, mean, thumb = ingest.frame_signature(np.zeros((90, 160, 3), dtype=np.uint8))
    assert hist.shape == (48,) and mean == 0.0 and thumb.shape == (18, 32)
    assert hist.sum() == pytest.approx(3.0)
