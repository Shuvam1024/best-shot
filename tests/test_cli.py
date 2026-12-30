from __future__ import annotations

import json
from pathlib import Path

import pytest

from best_shot import ingest, synth
from best_shot.cli import main
from tests.conftest import requires_ffmpeg


@pytest.fixture(scope="module")
def shoot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("cli") / "shoot"
    synth.make_shoot(d, n_bursts=2, frames_per_burst=4, n_singles=1, size=(420, 280), seed=9)
    return d


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "best-shot" in capsys.readouterr().out


def test_cull_writes_report_gallery_and_summary(
    shoot: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    code, stdout, _ = _run(["cull", str(shoot), "-o", str(out), "--cache", str(tmp_path / "c.sqlite"),
                            "--analysis-size", "420", "--top", "3"], capsys)  # fmt: skip
    assert code == 0
    assert "picks" in stdout and "portfolio (MMR)" in stdout
    report = json.loads((out / "report.json").read_text())
    assert report["counts"]["frames"] == 10
    assert len(report["portfolio"]) <= 3
    assert (out / "gallery.html").stat().st_size > 10_000


def test_cull_json_and_xmp_dry_run(
    shoot: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, stdout, _ = _run(["cull", str(shoot), "-o", str(tmp_path / "o"), "--no-cache", "--json", "--dry-run",
                            "--no-gallery", "--analysis-size", "420"], capsys)  # fmt: skip
    assert code == 0
    assert json.loads(stdout)["tool"] == "best-shot"
    assert not list(shoot.glob("*.xmp"))
    assert not (tmp_path / "o" / "gallery.html").exists()


def test_cull_writes_lightroom_sidecars(
    shoot: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    work = tmp_path / "w"
    shutil.copytree(shoot, work)
    code, stdout, _ = _run(["cull", str(work), "-o", str(tmp_path / "o"), "--no-cache", "--xmp",
                            "--xmp-style", "lightroom", "--analysis-size", "420"], capsys)  # fmt: skip
    assert code == 0 and "xmp: wrote 10 new" in stdout
    assert len(list(work.glob("*.xmp"))) == 10


def test_train_prefs_from_exported_picks(
    shoot: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    main(
        [
            "cull",
            str(shoot),
            "-o",
            str(out),
            "--no-cache",
            "--no-gallery",
            "--analysis-size",
            "420",
            "-q",
        ]
    )
    report = json.loads((out / "report.json").read_text())
    truth = {f["file"]: f for f in json.loads((shoot / "labels.json").read_text())}
    picks = {"format": "best-shot-picks/1", "picks": [
        {"id": f["id"], "label": "pick" if truth[f["id"]]["is_best"] else "reject", "source": "user"}
        for f in report["frames"]
    ]}  # fmt: skip
    (tmp_path / "picks.json").write_text(json.dumps(picks))
    model = tmp_path / "prefs.json"
    capsys.readouterr()
    code, stdout, _ = _run(["train-prefs", str(tmp_path / "picks.json"), "--report", str(out / "report.json"),
                            "-o", str(model)], capsys)  # fmt: skip
    assert code == 0 and model.exists()
    assert "You favor" in stdout and "AUC" in stdout
    code, stdout, _ = _run(["cull", str(shoot), "-o", str(tmp_path / "o2"), "--no-cache", "--no-gallery",
                            "--prefs", str(model), "--analysis-size", "420"], capsys)  # fmt: skip
    assert code == 0 and "your taste" in stdout


def test_missing_folder_is_a_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(["cull", str(tmp_path / "nope"), "--no-cache"], capsys)
    assert code == 2 and "error" in err


def test_clip_aesthetic_requires_clip(shoot: Path) -> None:
    with pytest.raises(SystemExit):
        main(["cull", str(shoot), "--clip-aesthetic"])


def test_cache_commands(shoot: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache = tmp_path / "c.sqlite"
    main(["cull", str(shoot), "-o", str(tmp_path / "o"), "--cache", str(cache), "--no-gallery", "-q",
          "--analysis-size", "420"])  # fmt: skip
    capsys.readouterr()
    code, stdout, _ = _run(["cache", "info", "--cache", str(cache)], capsys)
    info = json.loads(stdout)
    assert code == 0 and any(e["extractor"] == "quality" for e in info["extractors"])
    code, stdout, _ = _run(
        ["cache", "prune", "--cache", str(cache), "--keep-sizes", "1024"], capsys
    )
    assert code == 0 and "pruned" in stdout
    code, stdout, _ = _run(["cache", "clear", "--cache", str(cache)], capsys)
    assert code == 0 and "cleared" in stdout


def test_demo_without_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, stdout, _ = _run(
        ["demo", "-o", str(tmp_path / "demo"), "--bursts", "2", "--no-video"], capsys
    )
    assert code == 0
    assert "burst hero found in 2/2 bursts" in stdout
    for name in ("gallery.html", "report.json", "prefs.json"):
        assert (tmp_path / "demo" / name).exists()
    assert list((tmp_path / "demo" / "shoot").glob("*.jpg.xmp"))


@requires_ffmpeg
def test_video_command_exports_stills(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clip = tmp_path / "clip.mp4"
    synth.make_video(clip, size=(384, 216), fps=12, shots=2, seconds_per_shot=2.0)
    code, stdout, _ = _run(
        ["video", str(clip), "-o", str(tmp_path / "v"), "--no-cache", "--top", "2"], capsys
    )
    assert code == 0 and "storyboard (MMR)" in stdout
    assert len(list((tmp_path / "v" / "stills").glob("*.jpg"))) == 2
    assert json.loads((tmp_path / "v" / "report.json").read_text())["video"]["shots"]


def test_burstpick_alias_still_works_and_points_to_the_new_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from best_shot.cli import legacy_main

    with pytest.raises(SystemExit) as exc:
        legacy_main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr()
    assert "best-shot" in out.out
    assert "renamed to best-shot" in out.err


def test_both_command_names_are_installed() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[1]
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts == {"best-shot": "best_shot.cli:main", "burstpick": "best_shot.cli:legacy_main"}


def test_models_list_shows_size_license_and_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BEST_SHOT_MODELS", str(tmp_path))
    code, out, _ = _run(["models", "list"], capsys)
    assert code == 0
    assert "face_landmarker" in out and "object_detector" in out
    assert "Apache-2.0" in out and "not downloaded" in out


def test_cull_names_skipped_files_and_why(
    shoot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ingest, "HEIF_AVAILABLE", False)
    only_heic = tmp_path / "phone"
    only_heic.mkdir()
    (only_heic / "IMG_0001.heic").write_bytes(b"x")
    code, _, err = _run(["cull", str(only_heic), "-o", str(tmp_path / "o1"), "--no-cache",
                         "--no-gallery", "--faces", "lightweight"], capsys)  # fmt: skip
    assert code == 2 and "best-shot[heic]" in err
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for p in sorted(shoot.glob("*.jpg"))[:2]:
        (mixed / p.name).write_bytes(p.read_bytes())
    (mixed / "IMG_0002.heic").write_bytes(b"x")
    code, out, _ = _run(["cull", str(mixed), "-o", str(tmp_path / "o2"), "--no-cache",
                         "--no-gallery", "--faces", "lightweight"], capsys)  # fmt: skip
    assert code == 0
    assert "skipped 1" in out and "IMG_0002.heic" in out and "best-shot[heic]" in out
