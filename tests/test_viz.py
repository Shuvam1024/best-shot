from __future__ import annotations

from pathlib import Path

import pytest

from burstpick import synth, viz
from burstpick.pipeline import CullConfig, cull_photos

pytest.importorskip("matplotlib")


def test_focus_benchmark_shows_naive_failure() -> None:
    res = viz.focus_benchmark(n_scenes=2, size=(384, 256))
    assert res["top1_accuracy"]["burstpick"] == 1.0
    assert res["pairwise_accuracy"]["burstpick"]["misfocus"] == 1.0
    assert res["pairwise_accuracy"]["naive"]["misfocus"] < 1.0
    assert len(res["rows"]) == 2 * 5


def test_figures_render(tmp_path: Path) -> None:
    synth.make_shoot(
        tmp_path / "s", n_bursts=1, frames_per_burst=5, n_singles=0, size=(384, 256), seed=3
    )
    result = cull_photos(tmp_path / "s", CullConfig(use_cache=False, analysis_side=384))
    focus = viz.focus_benchmark(n_scenes=1, size=(256, 192))
    cull = {"workers": 2, "images": 5, "single_thread_images_per_s": 5.0, "cold_images_per_s": 20.0,
            "warm_images_per_s": 900.0}  # fmt: skip
    video = {"duration_s": 3.0, "resolution": "640x360", "shots": 2, "hero_stills": 2,
             "timings_s": {"decode": 0.1, "analyze": 0.2, "embed": 0.0, "cluster": 0.0, "select": 0.0}}  # fmt: skip
    for path in (
        viz.fig_contact_sheet(result, tmp_path / "a.png"),
        viz.fig_bokeh_vs_naive(focus, tmp_path / "b.png"),
        viz.fig_throughput(cull, video, tmp_path / "c.png"),
    ):
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_people_benchmark_and_figures(tmp_path: Path) -> None:
    stats, result = viz.people_benchmark(tmp_path, n_group=1, n_moving=1, frames_per_burst=8)
    assert stats["bursts"] == 2 and stats["images"] == 16
    assert stats["face_detection"]["recall"] > 0.8
    assert stats["hero_top1"]["burstpick"] >= stats["hero_top1"]["naive"]
    assert 0.0 <= stats["eye_state_accuracy"] <= 1.0
    for path in (
        viz.fig_group_burst(result, stats, tmp_path / "g.png"),
        viz.fig_detector_accuracy(stats, tmp_path / "d.png"),
    ):
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_iou_and_auc_helpers() -> None:
    assert viz._iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert viz._iou((0, 0, 1, 1), (2, 2, 1, 1)) == 0.0
    assert viz._auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert viz._f1(1, 0, 1)["recall"] == 0.5
