from __future__ import annotations

import numpy as np
import pytest

from burstpick import eyes as E
from burstpick import synth
from burstpick.faces import LightweightFaceBackend
from burstpick.people import analyze_people


def _open_score(openness: float, tone: int = 1) -> float:
    p = synth.PersonSpec(
        0.5, 0.4, 0.22, synth.SKIN_TONES[tone], synth.HAIR[1], synth.SHIRTS[2], synth.IRIS[0]
    )
    bg = synth._people_background(np.random.default_rng(2), (720, 480))
    img, _ = synth.render_people(
        (720, 480), [p], [synth.FaceState(eye_left=openness, eye_right=openness)], bg, seed=1
    )
    rep = analyze_people(img, LightweightFaceBackend())
    assert len(rep.faces) == 1
    o = rep.faces[0].eye_open
    assert o is not None
    return o


def test_eye_aspect_ratio_formula() -> None:
    lm = [(0.0, 0.0), (1.0, -0.5), (2.0, -0.5), (3.0, 0.0), (2.0, 0.5), (1.0, 0.5)]
    assert E.eye_aspect_ratio(lm) == pytest.approx(1.0 / 3.0)
    assert E.eye_aspect_ratio([(0.0, 0.0)] * 6) == 0.0
    with pytest.raises(ValueError):
        E.eye_aspect_ratio(lm[:5])


@pytest.mark.parametrize("tone", [0, 2, 5])
def test_open_vs_closed_eyes(tone: int) -> None:
    assert _open_score(1.0, tone) > 0.8
    assert _open_score(0.0, tone) < E.CLOSED_BELOW


def test_openness_is_monotone_in_eyelid_aperture() -> None:
    scores = [_open_score(o) for o in (0.0, 0.3, 0.6, 1.0)]
    assert scores == sorted(scores)
    assert scores[1] < 0.8


def test_group_aggregation_flags_the_one_blink() -> None:
    g = E.group_eyes([0.95, 0.9, 0.05, 0.97, 0.92])
    assert g.blinking == 1 and g.min_open == pytest.approx(0.05)
    assert g.label == "1/5 blinking"
    assert E.group_eyes([0.95, 0.9, 0.99]).label == "3/3 eyes open"
    assert E.group_eyes([]).label == "no faces"
    assert E.group_eyes([None, 0.9]).n_faces == 2


def test_face_openness_ignores_invisible_eye() -> None:
    seen = E.EyeState(0.3, 0.3, 1.0, 0.9, False)
    assert E.face_openness(seen, E.UNKNOWN_EYE) == pytest.approx(0.9)
    assert E.face_openness(E.UNKNOWN_EYE, E.UNKNOWN_EYE) is None
