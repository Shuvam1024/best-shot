from __future__ import annotations

import numpy as np
import pytest

from best_shot import expression as X
from best_shot import synth
from best_shot.faces import LightweightFaceBackend
from best_shot.people import analyze_people


def _expr(state: synth.FaceState) -> X.FaceExpression:
    p = synth.PersonSpec(
        0.5, 0.4, 0.22, synth.SKIN_TONES[3], synth.HAIR[0], synth.SHIRTS[1], synth.IRIS[1]
    )
    bg = synth._people_background(np.random.default_rng(5), (720, 480))
    img, _ = synth.render_people((720, 480), [p], [state], bg, seed=2)
    rep = analyze_people(img, LightweightFaceBackend())
    assert len(rep.faces) == 1
    return rep.faces[0].expression


def test_natural_smile() -> None:
    e = _expr(synth.FaceState(smile=0.8))
    assert "natural_smile" in e.reasons
    assert e.smile > 0.5 and e.symmetry > 0.7 and not e.mid_speech
    assert e.score > 0.85


def test_mid_speech_mouth_is_penalised() -> None:
    e = _expr(synth.FaceState(smile=0.0, mouth_open=0.7, asym=0.4))
    assert e.mid_speech and "mid_speech_mouth" in e.reasons
    assert e.score < 0.6


def test_laugh_is_not_mid_speech() -> None:
    e = _expr(synth.FaceState(smile=0.9, mouth_open=0.5))
    assert not e.mid_speech


def test_turned_away() -> None:
    e = _expr(synth.FaceState(yaw=0.9))
    assert "turned_away" in e.reasons and e.frontal < 0.5


def test_score_expression_rules() -> None:
    lopsided = X.score_expression(X.MouthMeasure(30, 0.05, 0.12, 0.02), 0.9, 0.0, 0.15)
    assert "lopsided_smile" in lopsided.reasons
    neutral = X.score_expression(X.MouthMeasure(30, 0.0, 0.0, 0.02), 0.9, 0.0, 0.15)
    assert "neutral_relaxed" in neutral.reasons
    squint = X.score_expression(X.MouthMeasure(30, 0.0, 0.0, 0.02), 0.45, 0.0, 0.15)
    assert squint.squint and "squinting" in squint.reasons
    tense = X.score_expression(X.MouthMeasure(30, 0.0, 0.0, 0.02), 0.9, 0.0, 0.05)
    assert "brow_tension" in tense.reasons
    missing = X.score_expression(X.MouthMeasure(0, 0, 0, 0, False), None, 0.0, None)
    assert missing.score == pytest.approx(0.45 * 0.5 + 0.12 + 0.08 + 0.35)


def test_mesh_mouth_measure() -> None:
    from best_shot.faces import face_cues

    cues = face_cues(np.full((40, 40, 3), 0.6, dtype=np.float32))
    m = X.measure_mouth(cues, (0, 0, 40, 40), [(10, 20), (20, 22), (30, 20), (20, 26)], mesh=True)
    assert m.width == pytest.approx(20) and m.lift > 0 and m.opening == pytest.approx(0.2)
