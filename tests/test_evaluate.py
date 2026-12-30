"""The constructed-defect evaluation: defects, set building, scoring and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from best_shot import evaluate as E
from best_shot import ingest
from best_shot.cli import main


def _photo(seed: int, side: int = 240) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:side, 0:side].astype(np.float32) / side
    base = np.stack([x, y, 0.5 * (x + y)], axis=-1) * 160 + 40
    n = side // 4
    blocks = rng.uniform(-50, 50, (n, n, 3)).repeat(4, 0).repeat(4, 1)
    return np.clip(base + blocks, 0, 255).astype(np.uint8)


def _grad(a: np.ndarray) -> float:
    g = a.astype(np.float32).mean(axis=2)
    return float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())


@pytest.mark.parametrize("defect", ["defocus", "motion"])
def test_blur_defects_remove_detail(defect: str) -> None:
    rgb = _photo(1, 800)  # defects scale with size; full-size photos blur by several pixels
    out = E.degrade(rgb, defect, np.random.default_rng(0))
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert _grad(out) < 0.8 * _grad(rgb)


def test_exposure_defects_move_brightness_the_right_way() -> None:
    rgb, rng = _photo(2), np.random.default_rng(0)
    assert E.degrade(rgb, "under", rng).mean() < rgb.mean() - 20
    assert E.degrade(rgb, "over", rng).mean() > rgb.mean() + 20


def test_noise_and_jpeg_change_the_pixels() -> None:
    rgb, rng = _photo(3), np.random.default_rng(0)
    for defect in ("noise", "jpeg"):
        diff = np.abs(E.degrade(rgb, defect, rng).astype(np.int16) - rgb).mean()
        assert diff > 3, defect


def test_unknown_defect_is_an_error() -> None:
    with pytest.raises(ValueError):
        E.degrade(_photo(4), "fog", np.random.default_rng(0))


def test_sources_take_the_middle_frame_of_each_folder_or_every_loose_photo(tmp_path: Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        for i in range(3):
            Image.fromarray(_photo(i, 48)).save(tmp_path / name / f"{i}.jpg")
    Image.fromarray(_photo(9, 48)).save(tmp_path / "loose.png")
    (tmp_path / "notes.txt").write_text("not a photo")
    names = sorted(str(p.relative_to(tmp_path)) for p in E.pick_sources(tmp_path))
    assert names == ["a/1.jpg", "b/1.jpg", "loose.png"]


def test_build_sets_hides_the_original_among_distinct_defects(tmp_path: Path) -> None:
    srcs = []
    for i in range(2):
        p = tmp_path / f"src{i}.png"
        Image.fromarray(_photo(i)).save(p)
        srcs.append(p)
    sets = E.build_sets(srcs, tmp_path / "out", per_set=4, seed=3)
    assert len(sets) == 2
    for s in sets:
        files = sorted(f.name for f in s.folder.iterdir())
        assert len(files) == 5 and s.original in files
        assert len(set(s.copies.values())) == 4 and set(s.copies.values()) <= set(E.DEFECTS)
    again = E.load_sets(tmp_path / "out")
    assert [(s.name, s.original, s.copies) for s in again] == [
        (s.name, s.original, s.copies) for s in sets
    ]


def _fake_sets(tmp_path: Path) -> list[E.EvalSet]:
    return [
        E.EvalSet("one", tmp_path, "o1.jpg", {"d1.jpg": "defocus", "u1.jpg": "under"}),
        E.EvalSet("two", tmp_path, "o2.jpg", {"m2.jpg": "motion", "n2.jpg": "noise"}),
    ]


def test_scoring_a_perfect_ranker(tmp_path: Path) -> None:
    sets = _fake_sets(tmp_path)
    by_set = {
        "o1.jpg": (
            ["o1.jpg", "d1.jpg", "u1.jpg"],
            {"d1.jpg": ["soft_subject"], "u1.jpg": ["underexposed"]},
        ),
        "o2.jpg": (["o2.jpg", "m2.jpg", "n2.jpg"], {"m2.jpg": ["motion_blur"], "n2.jpg": []}),
    }
    it = iter(by_set.values())
    m = E.score_sets(sets, lambda _s: next(it))
    assert m["top1"] == 1.0 and m["pairwise"] == 1.0 and m["misses"] == []
    assert m["reason_recall"]["defocus"] == 1.0 and m["reason_recall"]["noise"] == 0.0
    assert m["reason_recall"]["jpeg"] is None


def test_scoring_records_misses(tmp_path: Path) -> None:
    sets = _fake_sets(tmp_path)[:1]
    m = E.score_sets(sets, lambda _s: (["u1.jpg", "o1.jpg", "d1.jpg"], {"o1.jpg": ["overexposed"]}))
    assert m["top1"] == 0.0 and m["pairwise"] == 0.5
    assert m["misses"] == [{"set": "one", "folder": tmp_path.name, "original": "o1.jpg",
                            "kept": "u1.jpg", "kept_defect": "under",
                            "original_reasons": ["overexposed"]}]  # fmt: skip


def test_bootstrap_interval_brackets_the_mean() -> None:
    lo, hi = E.bootstrap_ci([True] * 7 + [False] * 3)
    assert 0.3 < lo < 0.7 < hi <= 1.0
    assert E.bootstrap_ci([]) == (0.0, 0.0)


def test_eval_command_writes_metrics_and_a_miss_sheet(tmp_path: Path) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for i in range(2):
        Image.fromarray(_photo(10 + i, 320)).save(photos / f"p{i}.png")
    out = tmp_path / "eval"
    code = main(["eval", str(photos), "--out", str(out), "--faces", "lightweight", "--no-cache",
                 "--workers", "1", "-q"])  # fmt: skip
    assert code == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["sets"] == 2 and 0.0 <= m["top1"] <= 1.0
    assert {"pairwise", "reason_recall", "baseline_sharpest", "baseline_random"} <= set(m)
    assert m["baseline_random"] == pytest.approx(0.2)
    assert (out / "labels.json").exists()
    assert (out / "misses.jpg").exists() == bool(m["misses"])


def test_sets_are_built_upright_from_rotated_phone_photos(tmp_path: Path) -> None:
    src = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, shown rotated 90 degrees
    Image.fromarray(_photo(5, 240)[:160]).save(src, exif=exif)  # stored 240 wide, 160 high
    (s,) = E.build_sets([src], tmp_path / "out", per_set=2, seed=0)
    for f in s.folder.iterdir():
        with Image.open(f) as im:
            assert im.size == (160, 240), f.name


def test_heic_source_without_its_decoder_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "HEIF_AVAILABLE", False)
    src = tmp_path / "IMG_0001.heic"
    src.write_bytes(b"not decodable here")
    with pytest.raises(ingest.IngestError, match=r"best-shot\[heic\]"):
        E.build_sets([src], tmp_path / "out")


def test_a_stale_miss_sheet_is_removed(tmp_path: Path) -> None:
    sheet = tmp_path / "misses.jpg"
    sheet.write_bytes(b"old")
    assert E.misses_sheet({"misses": []}, tmp_path, sheet) is None
    assert not sheet.exists()


def _eval(photos: Path, out: Path, *extra: str) -> list[str]:
    return ["eval", str(photos), "--out", str(out), "--faces", "lightweight", "--no-cache",
            "--workers", "1", *extra]  # fmt: skip


def test_eval_reuses_its_sets_and_refuses_other_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.fromarray(_photo(20, 240)).save(photos / "a.png")
    out = tmp_path / "eval"
    assert main(_eval(photos, out, "--per-set", "2")) == 0
    capsys.readouterr()
    assert main(_eval(photos, out, "--per-set", "2")) == 0
    assert "reusing 1 test set" in capsys.readouterr().out
    assert main(_eval(photos, out, "--per-set", "3")) == 2
    assert "--out" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [["--per-set", "7"], ["--per-set", "0"], ["--limit", "0"]])
def test_eval_rejects_out_of_range_options(tmp_path: Path, bad: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(_eval(tmp_path, tmp_path / "eval", *bad))
    assert exc.value.code == 2


def test_eval_needs_a_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    photo = tmp_path / "a.png"
    Image.fromarray(_photo(21, 64)).save(photo)
    assert main(_eval(photo, tmp_path / "eval")) == 2
    assert "folder" in capsys.readouterr().err
