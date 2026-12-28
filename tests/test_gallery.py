from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from burstpick import gallery, synth
from burstpick import pipeline as PL

END_TAG = "<" + "/script>"


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> PL.CullResult:
    d = tmp_path_factory.mktemp("g")
    synth.make_shoot(
        d / "shoot", n_bursts=2, frames_per_burst=3, n_singles=1, size=(360, 240), seed=2
    )
    return PL.cull_photos(d / "shoot", PL.CullConfig(use_cache=False, analysis_side=360))


def _payload(html: str) -> dict:  # type: ignore[type-arg]
    start = html.index('type="application/json">') + len('type="application/json">')
    return json.loads(html[start : html.index(END_TAG, start)])


def test_gallery_is_self_contained(result: PL.CullResult, tmp_path: Path) -> None:
    path = gallery.write_gallery(result, tmp_path / "out" / "g.html")
    html = path.read_text()
    assert html.startswith("<!doctype html>")
    assert "http://" not in html.split("<body", 1)[1].replace("http://www.w3.org", "")
    assert "https://" not in html
    data = _payload(html)
    assert len(data["frames"]) == len(result.frames)
    assert data["frames"][0]["thumb"].startswith("data:image/jpeg;base64,")
    assert data["frames"][0]["heat"].startswith("data:image/png;base64,")


def test_gallery_data_matches_decisions(result: PL.CullResult) -> None:
    data = _payload(gallery.build_gallery(result))
    for f, g in zip(result.frames, data["frames"], strict=True):
        assert g["id"] == f.record.id and g["decision"] == f.decision.decision
        assert set(g["features"]) >= {"subject_sharpness", "mean_luma"}
    assert [data["frames"][i]["portfolio"] for i in data["portfolio"]] == list(
        range(1, len(data["portfolio"]) + 1)
    )
    assert sum(len(c["members"]) for c in data["clusters"]) == len(result.frames)


def test_script_injection_is_escaped(result: PL.CullResult) -> None:
    result.frames[0].record.id = "evil" + END_TAG + "<script>alert(1)"
    html = gallery.build_gallery(result, title="<b>x</b>")
    assert html.count(END_TAG) == 2  # only the two real script closers
    assert "<b>x</b>" not in html
    assert _payload(html)["frames"][0]["id"].startswith("evil")


def test_keyboard_shortcuts_are_wired(result: PL.CullResult) -> None:
    html = gallery.build_gallery(result)
    for key in (
        '"ArrowRight"',
        'k === "p"',
        'k === "x"',
        'k === "h"',
        'k === "c"',
        "exportPicks",
        "burstpick-picks/1",
    ):
        assert key in html


def test_heatmap_png_is_valid_rgba() -> None:
    fm = np.linspace(0, 1, 24 * 16, dtype=np.float32).reshape(16, 24)
    png = gallery.heatmap_png(fm, width=96)
    img = Image.open(io.BytesIO(png))
    assert img.mode == "RGBA" and img.size == (96, 64)
    assert base64.b64encode(png)


def test_gallery_carries_face_overlays(tmp_path: Path) -> None:
    synth.make_people_shoot(tmp_path / "p", n_group=1, n_moving=0, frames_per_burst=4, seed=3)
    res = PL.cull_photos(tmp_path / "p", PL.CullConfig(use_cache=False))
    html = gallery.build_gallery(res)
    data = _payload(html)
    framed = [f for f in data["frames"] if f["faces"]]
    assert framed, "people frames should carry face overlays"
    f = framed[0]
    assert f["tw"] > 0 and f["th"] > 0
    assert f["eyesLabel"].endswith(("eyes open", "blinking"))
    face = f["faces"][0]
    assert len(face["box"]) == 4 and 0.0 <= face["expr"] <= 1.0
    assert {"blink", "half", "eye", "speech", "sharp"} <= set(face)
    assert 'id="thirdsBtn"' in html and 'id="facesBtn"' in html
