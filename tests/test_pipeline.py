from __future__ import annotations

import json
from pathlib import Path

import pytest

from best_shot import pipeline as PL
from best_shot import synth, xmp
from best_shot.preference import LabeledFrame, train
from tests.conftest import requires_ffmpeg


@pytest.fixture(scope="module")
def shoot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("shoot")
    synth.make_shoot(d, n_bursts=3, frames_per_burst=4, n_singles=1, size=(480, 320), seed=5)
    return d


@pytest.fixture
def cfg(tmp_path: Path) -> PL.CullConfig:
    return PL.CullConfig(cache_path=tmp_path / "cache.sqlite", analysis_side=480, workers=2)


def _truth(shoot: Path) -> dict[str, dict]:  # type: ignore[type-arg]
    return {f["file"]: f for f in json.loads((shoot / "labels.json").read_text())}


def test_cull_picks_the_hero_of_every_burst(shoot: Path, cfg: PL.CullConfig) -> None:
    result = PL.cull_photos(shoot, cfg)
    truth = _truth(shoot)
    bursts = [c for c in result.clusters if len(c) >= 4]
    assert len(bursts) == 3
    for c in bursts:
        picks = [
            result.frames[m] for m in c.members if result.frames[m].decision.decision == "pick"
        ]
        assert len(picks) == 1
        assert truth[picks[0].record.id]["variant"] == "hero"


def test_every_flawed_frame_is_rejected_with_a_reason(shoot: Path, cfg: PL.CullConfig) -> None:
    result = PL.cull_photos(shoot, cfg)
    truth = _truth(shoot)
    for f in result.frames:
        t = truth[f.record.id]
        if t["burst"] < 3 and t["variant"] != "hero":
            assert f.decision.decision != "pick"
            assert f.decision.reasons


def test_second_run_is_fully_cached_and_identical(shoot: Path, cfg: PL.CullConfig) -> None:
    cold = PL.cull_photos(shoot, cfg)
    warm = PL.cull_photos(shoot, cfg)
    assert warm.cache_stats is not None and warm.cache_stats["misses"] == 0
    assert all(f.analysis.cached for f in warm.frames)
    assert [f.decision.decision for f in cold.frames] == [f.decision.decision for f in warm.frames]
    assert [round(f.decision.score, 6) for f in cold.frames] == [
        round(f.decision.score, 6) for f in warm.frames
    ]


def test_no_cache_mode(shoot: Path) -> None:
    result = PL.cull_photos(shoot, PL.CullConfig(use_cache=False, analysis_side=320))
    assert result.cache_stats is None and not any(f.analysis.cached for f in result.frames)


def test_report_is_json_and_complete(shoot: Path, cfg: PL.CullConfig) -> None:
    report = PL.cull_photos(shoot, cfg).to_report()
    text = json.dumps(report)
    assert json.loads(text)["tool"] == "best-shot"
    frame = report["frames"][0]
    for key in (
        "id",
        "decision",
        "rating",
        "label",
        "scores",
        "reasons",
        "features",
        "exif",
        "cluster",
    ):
        assert key in frame
    assert report["counts"]["frames"] == len(report["frames"])
    assert set(report["portfolio"]) <= {f["id"] for f in report["frames"]}
    assert sum(report["reasons"].values()) == sum(len(f["reasons"]) for f in report["frames"])


def test_xmp_export_dry_run_then_write(shoot: Path, cfg: PL.CullConfig, tmp_path: Path) -> None:
    import shutil

    work = tmp_path / "copy"
    shutil.copytree(shoot, work)
    result = PL.cull_photos(work, cfg)
    planned = PL.write_xmp_sidecars(result, dry_run=True)
    assert all(p.action == "create" for p in planned) and not list(work.glob("*.xmp"))
    written = PL.write_xmp_sidecars(result, style="lightroom")
    assert len(written) == len(result.frames)
    pick = next(f for f in result.frames if f.decision.decision == "pick")
    data = xmp.read_xmp(xmp.sidecar_path(pick.record.source, "lightroom"))
    assert data.label == "Green" and data.rating in (4, 5) and "best-shot:hero" in data.subjects


def test_preference_model_reorders_maybes(shoot: Path, cfg: PL.CullConfig) -> None:
    base = PL.cull_photos(shoot, cfg)
    truth = _truth(shoot)
    labeled = [
        LabeledFrame(
            f.record.id, f.analysis.features, truth[f.record.id]["is_best"], str(f.decision.cluster)
        )
        for f in base.frames
    ]
    model = train(labeled)
    tuned = PL.cull_photos(shoot, cfg, preference=model)
    assert tuned.preference_notes
    assert all(f.decision.preference is not None for f in tuned.frames)


def test_empty_folder_raises(tmp_path: Path, cfg: PL.CullConfig) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(PL.IngestError):
        PL.cull_photos(tmp_path / "empty", cfg)


@requires_ffmpeg
def test_video_cull_storyboard_and_stills(tmp_path: Path, cfg: PL.CullConfig) -> None:
    clip = tmp_path / "clip.mp4"
    truth = synth.make_video(clip, size=(384, 216), fps=12, shots=2, seconds_per_shot=2.5)
    result = PL.cull_video(clip, cfg)
    assert result.kind == "video" and len(result.clusters) == 2
    picks = [f for f in result.frames if f.decision.decision == "pick"]
    assert len(picks) == 2
    by_time = {round(float(t["time"]), 2): t for t in truth}
    for p in picks:
        t = min(by_time, key=lambda x: abs(x - (p.record.video_time or 0)))
        good = float(by_time[t]["subject_blur"]) <= 1.2 and not by_time[t]["whip"]
        assert good, f"picked a soft or blurred frame at {t}s"
    stills = PL.export_stills(result, tmp_path / "stills")
    assert stills and all(s.stat().st_size > 1000 for s in stills)
    with pytest.raises(ValueError):
        PL.write_xmp_sidecars(result)
    assert json.dumps(result.to_report())


def test_every_set_and_frame_reports_its_category(shoot: Path, cfg: PL.CullConfig) -> None:
    report = PL.cull_photos(shoot, cfg).to_report()
    assert all(c["category"] in {"people", "animal", "scene"} for c in report["clusters"])
    frame = report["frames"][0]
    assert frame["category"] in {"people", "animal", "scene"}
    assert isinstance(frame["subjects"], list)


def test_subjects_from_the_detector_are_cached(
    shoot: Path, cfg: PL.CullConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from best_shot.objects import Subject

    calls = []

    class FakeDetector:
        name = "fake"
        version = "t1"

        def detect(self, rgb: object) -> list[Subject]:
            calls.append(1)
            return [Subject("dog", 0.9, (0.1, 0.1, 0.5, 0.5))]

    monkeypatch.setattr(PL, "resolve_subject_detector", lambda: (FakeDetector(), None))
    first = PL.cull_photos(shoot, cfg)
    n = len(calls)
    second = PL.cull_photos(shoot, cfg)
    assert n == len(first.frames) and len(calls) == n
    assert second.frames[0].analysis.subjects[0].label == "dog"


def test_new_detector_version_refreshes_cached_subjects(
    shoot: Path, cfg: PL.CullConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from best_shot.objects import Subject

    class FakeDetector:
        name = "fake"

        def __init__(self, version: str, label: str) -> None:
            self.version, self.label, self.calls = version, label, 0

        def detect(self, rgb: object) -> list[Subject]:
            self.calls += 1
            return [Subject(self.label, 0.9, (0.1, 0.1, 0.5, 0.5))]

    old, new = FakeDetector("v1", "dog"), FakeDetector("v2", "cat")
    monkeypatch.setattr(PL, "resolve_subject_detector", lambda: (old, None))
    PL.cull_photos(shoot, cfg)
    monkeypatch.setattr(PL, "resolve_subject_detector", lambda: (new, None))
    result = PL.cull_photos(shoot, cfg)
    assert new.calls == len(result.frames)
    assert result.frames[0].analysis.subjects[0].label == "cat"


def test_install_hint_is_printed_once_per_process(
    shoot: Path,
    cfg: PL.CullConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(PL, "_HINTS_SHOWN", set())
    monkeypatch.setattr(
        PL, "resolve_subject_detector", lambda: (None, "animal detection is off (test)")
    )
    PL.cull_photos(shoot, cfg)
    PL.cull_photos(shoot, cfg)
    err = capsys.readouterr().err
    assert err.count("best-shot: animal detection is off (test)") == 1


def test_report_names_frames_by_id(shoot: Path, cfg: PL.CullConfig) -> None:
    report = PL.cull_photos(shoot, cfg).to_report()
    ids = {f["id"] for f in report["frames"]}
    assert all(f["close_to"] is None or f["close_to"] in ids for f in report["frames"])
    assert all(isinstance(f["why"], str) and f["why"] for f in report["frames"])
    for c in report["clusters"]:
        best = [f for f in report["frames"] if f["cluster"] == c["id"] and f["best"]]
        assert len(best) == 1 and best[0]["cluster_rank"] == 0
