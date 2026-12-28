from __future__ import annotations

import numpy as np
import pytest

from burstpick import people as P
from burstpick import synth
from burstpick.faces import LightweightFaceBackend
from burstpick.quality import analyze


@pytest.fixture(scope="module")
def burst() -> list[tuple[np.ndarray, str, list[synth.FaceTruth], int | None]]:  # type: ignore[type-arg]
    return synth.people_burst(7, "group", frames=8, size=(960, 640))


@pytest.fixture(scope="module")
def reports(burst: list) -> list[P.PeopleReport]:  # type: ignore[type-arg]
    be = LightweightFaceBackend()
    return [P.analyze_people(rgb, be, analyze(rgb).focus_map) for rgb, *_ in burst]


def test_every_face_found(burst: list, reports: list[P.PeopleReport]) -> None:  # type: ignore[type-arg]
    for (_, variant, truth, _), rep in zip(burst, reports, strict=True):
        # A face pushed out of frame by bad framing may legitimately be missed.
        slack = 1 if variant == "off_center" else 0
        assert len(truth) - slack <= rep.features["n_faces"] <= len(truth), variant


def test_frame_features_flag_the_victim(burst: list, reports: list[P.PeopleReport]) -> None:  # type: ignore[type-arg]
    for (_, variant, _, _), rep in zip(burst, reports, strict=True):
        f = rep.features
        if variant == "blink":
            assert f["blink_count"] == 1 and f["eyes_open_min"] < 0.3
            assert rep.eyes_label == "1/3 blinking"
        elif variant == "hero":
            assert f["blink_count"] == 0 and f["mid_speech_count"] == 0
            assert rep.eyes_label == "3/3 eyes open"
            assert f["face_composition"] > 0.6
        elif variant == "mid_speech":
            assert f["mid_speech_count"] == 1
        elif variant == "turned_away":
            assert f["yaw_max"] > 0.45
        elif variant == "off_center":
            assert f["face_composition"] < 0.4


def test_report_json_roundtrip(reports: list[P.PeopleReport]) -> None:
    back = P.PeopleReport.from_json(reports[0].to_json())
    assert back.features == pytest.approx(reports[0].features)
    assert len(back.faces) == len(reports[0].faces)


def test_tracking_and_burst_relative(burst: list, reports: list[P.PeopleReport]) -> None:  # type: ignore[type-arg]
    members = list(range(len(reports)))
    tracks = P.track_people(members, dict(enumerate(reports)))
    # Three people seen in (nearly) every frame; the reframed shot may open extra tracks.
    full = [t for t in tracks if len(t) >= len(members) - 1]
    assert len(full) == 3
    bp = P.burst_relative(members, dict(enumerate(reports)))
    hero = next(i for i, b in enumerate(burst) if b[1] == "hero")
    assert bp.adjust[hero].stability > 0.9
    for i, (_, variant, _, victim) in enumerate(burst):
        if variant == "half_blink":
            assert "half_blink" in bp.adjust[i].reasons
            assert any(f"person {victim + 1}" in n for n in bp.adjust[i].person_notes)
        if variant == "motion":
            assert bp.adjust[i].face_focus_rel < 0.8
    assert all(b is not None for b in bp.best_frame)


def test_no_people_defaults() -> None:
    assert P.people_features([]) == P.NO_PEOPLE
    assert P.burst_relative([0, 1], {0: None, 1: None}).tracks == []
