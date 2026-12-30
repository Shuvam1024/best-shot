from __future__ import annotations

import itertools
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from best_shot import eyes as E
from best_shot import faces as F
from best_shot.people import analyze_face


def _open_eye(cx: float) -> list[tuple[float, float]]:
    # Six-point contour with a clearly open aperture (EAR ~0.35).
    return [(cx - 0.04, 0.4), (cx - 0.015, 0.386), (cx + 0.015, 0.386), (cx + 0.04, 0.4),
            (cx + 0.015, 0.414), (cx - 0.015, 0.414)]  # fmt: skip


def _mesh_face(blendshapes: dict[str, float]) -> F.FaceDetection:
    left, right = _open_eye(0.4), _open_eye(0.6)
    return F.FaceDetection(
        box=(0.3, 0.25, 0.4, 0.5),
        left_eye=F.EyeRegion((0.35, 0.37, 0.1, 0.06), left),
        right_eye=F.EyeRegion((0.55, 0.37, 0.1, 0.06), right),
        mouth=F.MouthRegion((0.42, 0.6, 0.16, 0.06), [(0.43, 0.63), (0.5, 0.62), (0.57, 0.63), (0.5, 0.645)]),
        landmark_source="mesh",
        backend="landmarker",
        blendshapes=blendshapes,
    )  # fmt: skip


def test_blendshape_openness_is_monotonic_with_clear_ends() -> None:
    xs = np.linspace(0, 1, 21)
    ys = [E.blendshape_openness(float(x)) for x in xs]
    assert all(a >= b for a, b in itertools.pairwise(ys))
    assert E.blendshape_openness(0.05) > 0.9
    assert E.blendshape_openness(0.85) < 0.15


def test_a_laughing_squint_is_not_a_blink() -> None:
    # Measured on a real laughing burst: blink ~0.5 with mouthSmile ~0.8 is a squint.
    assert E.blendshape_openness(0.55, smile=0.82) >= E.HALF_OPEN_BELOW - 0.1
    assert E.blendshape_openness(0.55, smile=0.82) >= E.CLOSED_BELOW
    assert E.blendshape_openness(0.55, smile=0.0) < E.CLOSED_BELOW
    assert E.blendshape_openness(0.9, smile=0.9) < E.CLOSED_BELOW  # eyes shut mid-laugh


def test_blendshapes_round_trip_through_the_cache_format() -> None:
    det = _mesh_face({"eyeBlinkLeft": 0.12, "jawOpen": 0.3})
    again = F.FaceDetection.from_dict(det.to_dict())
    assert again.blendshapes == {"eyeBlinkLeft": 0.12, "jawOpen": 0.3}
    assert (
        "blendshapes"
        not in F.FaceDetection.from_dict({**det.to_dict(), "blendshapes": {}}).to_dict()
    )


def test_trained_blink_score_overrides_open_looking_geometry() -> None:
    rgb = np.full((400, 400, 3), 0.6)
    closed = analyze_face(rgb, _mesh_face({"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.92}))
    opened = analyze_face(rgb, _mesh_face({"eyeBlinkLeft": 0.04, "eyeBlinkRight": 0.05}))
    assert closed.eye_open is not None and closed.eye_open < E.CLOSED_BELOW
    assert opened.eye_open is not None and opened.eye_open > E.HALF_OPEN_BELOW


def test_image_left_eye_reads_the_subjects_right_eye_blendshape() -> None:
    # MediaPipe names blendshapes from the subject's point of view.
    rgb = np.full((400, 400, 3), 0.6)
    wink = analyze_face(rgb, _mesh_face({"eyeBlinkLeft": 0.02, "eyeBlinkRight": 0.95}))
    assert wink.left.open_score < 0.2 < 0.8 < wink.right.open_score


EVAL = os.environ.get("BEST_SHOT_EVAL_DATA")


@pytest.mark.skipif(not EVAL, reason="set BEST_SHOT_EVAL_DATA to a folder of real bursts")
def test_landmarker_on_real_bursts_finds_faces_quickly() -> None:
    root = Path(str(EVAL))
    frames = sorted(root.glob("*/*.jpg"))[:60]
    backend = F.get_face_backend("landmarker")
    found, elapsed = 0, 0.0
    for p in frames:
        img = Image.open(p).convert("RGB")
        img.thumbnail((1024, 1024))
        t = time.perf_counter()
        dets = backend.detect(np.asarray(img))
        elapsed += time.perf_counter() - t
        found += bool(dets)
    assert found / len(frames) >= 0.8
    assert elapsed / len(frames) < 0.5


LABELS = os.environ.get("BEST_SHOT_EYE_LABELS")


@pytest.mark.skipif(not (EVAL and LABELS), reason="needs real bursts and their eye-state labels")
def test_closed_eye_detection_on_labelled_real_bursts() -> None:
    import json

    labels = json.loads(Path(str(LABELS)).read_text())["eye_labels"]
    backend = F.get_face_backend("landmarker")
    tp = fp = fn = 0
    for name, lab in labels.items():
        for f in sorted((Path(str(EVAL)) / name).glob("*.jpg")):
            idx = int(f.stem.rsplit("_", 1)[1])
            if idx in lab["half"]:
                continue  # half-open frames are scored separately
            img = Image.open(f).convert("RGB")
            img.thumbnail((1024, 1024))
            rgb = np.asarray(img, dtype=np.float64) / 255
            dets = backend.detect(np.asarray(img))
            closed = any(
                (a.eye_open or 1.0) < E.CLOSED_BELOW for a in (analyze_face(rgb, d) for d in dets)
            )
            truth = idx in lab["closed"]
            tp += closed and truth
            fp += closed and not truth
            fn += truth and not closed
    assert tp / max(1, tp + fn) >= 0.85, (tp, fp, fn)
    assert tp / max(1, tp + fp) >= 0.85, (tp, fp, fn)


def test_mesh_yaw_reads_eye_foreshortening() -> None:
    import numpy as np

    def eye(width: float) -> np.ndarray:
        return np.array([[0.0, 0.0], [width, 0.0]])

    assert F.mesh_yaw(eye(0.1), eye(0.1)) == 0.0
    three_quarter = F.mesh_yaw(eye(0.1 * (1 - 0.364)), eye(0.1 * (1 + 0.364)))
    assert -0.55 < three_quarter < -0.45
    assert F.mesh_yaw(eye(0.11), eye(0.09)) > 0
    assert abs(F.mesh_yaw(eye(0.0), eye(0.1))) < 1.0
