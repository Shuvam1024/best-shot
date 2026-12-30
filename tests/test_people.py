from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from best_shot import people as P
from best_shot import synth
from best_shot.faces import LightweightFaceBackend
from best_shot.quality import analyze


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


def _first_face(burst: list) -> tuple[np.ndarray, P.FaceDetection]:  # type: ignore[type-arg]
    rgb = burst[0][0]
    det = LightweightFaceBackend().detect(rgb)[0]
    return rgb, det


def test_profile_face_has_unknown_eyes(burst: list) -> None:  # type: ignore[type-arg]
    from dataclasses import replace

    from best_shot.imageops import to_float

    rgb, det = _first_face(burst)
    face = P.analyze_face(to_float(rgb), replace(det, yaw=0.95))
    assert face.eye_open is None and face.eyes_unknown == "profile"
    assert not face.blinking and not face.half_open


def test_tiny_face_has_unknown_eyes(burst: list) -> None:  # type: ignore[type-arg]
    from dataclasses import replace

    from best_shot.imageops import to_float

    rgb, det = _first_face(burst)
    x, y, _, _ = det.box
    tiny = replace(det, box=(x, y, 20 / rgb.shape[1], 24 / rgb.shape[0]))
    assert P.analyze_face(to_float(rgb), tiny).eyes_unknown == "small"


def test_dark_glasses_hide_the_eyes(burst: list) -> None:  # type: ignore[type-arg]
    from best_shot.imageops import to_float

    rgb, det = _first_face(burst)
    img = to_float(rgb).copy()
    H, W = img.shape[:2]
    for eye in (det.left_eye, det.right_eye):
        x, y, w, h = eye.box
        img[int(y * H) : int((y + h) * H) + 1, int(x * W) : int((x + w) * W) + 1] = 0.04
    face = P.analyze_face(img, det)
    assert face.eyes_unknown == "sunglasses" and face.eye_open is None


def test_open_eyes_are_not_unknown(reports: list[P.PeopleReport]) -> None:
    faces = [f for r in reports for f in r.faces]
    assert faces and sum(f.eyes_unknown != "" for f in faces) <= len(faces) // 10


def test_unknown_eyes_are_counted_not_guessed() -> None:
    g = P.group_eyes([0.9, None, 0.1])
    assert (g.blinking, g.unknown) == (1, 1)
    assert P.group_eyes([0.9, None]).label == "1/2 eyes open, 1 unknown"
    assert P.group_eyes([None]).label == "eyes unknown"
    assert P.NO_PEOPLE["eyes_unknown_count"] == 0.0


def test_unknown_reason_survives_json(burst: list) -> None:  # type: ignore[type-arg]
    from dataclasses import replace

    from best_shot.imageops import to_float

    rgb, det = _first_face(burst)
    face = P.analyze_face(to_float(rgb), replace(det, yaw=-0.9))
    back = P.FaceAnalysis.from_dict(face.to_dict())
    assert back.eyes_unknown == "profile"


def test_tiny_faces_do_not_decide_expression(reports: list[P.PeopleReport]) -> None:
    """A distant bystander's mouth and head turn can't be read, so they don't count."""
    face = next(f for r in reports for f in r.faces if not f.expression.mid_speech)
    tiny = replace(
        face,
        detection=replace(face.detection, yaw=0.95),
        expression=replace(face.expression, mid_speech=True, score=0.1, mouth_open=0.9),
        eye_open=None,
        eyes_unknown="small",
    )
    alone, both = P.people_features([face]), P.people_features([face, tiny])
    assert both["n_faces"] == 2.0 and both["eyes_unknown_count"] == 1.0
    for key in (
        "mid_speech_count",
        "yaw_max",
        "expression_min",
        "expression_mean",
        "mouth_open_max",
    ):
        assert both[key] == alone[key], key
    only_tiny = P.people_features([tiny])
    assert only_tiny["mid_speech_count"] == 0.0 and only_tiny["yaw_max"] == 0.0
