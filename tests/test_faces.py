from __future__ import annotations

import numpy as np
import pytest

from burstpick import faces as F
from burstpick import synth
from burstpick.imageops import component_stats, label_components, rgb_to_ycbcr


def _person(cx: float, skin: tuple[float, float, float], width: float = 0.2) -> synth.PersonSpec:
    return synth.PersonSpec(cx, 0.4, width, skin, synth.HAIR[0], synth.SHIRTS[0], synth.IRIS[0])


def _render(
    people: list[synth.PersonSpec], states: list[synth.FaceState] | None = None
) -> tuple[np.ndarray, list]:  # type: ignore[type-arg]
    size = (720, 480)
    bg = synth._people_background(np.random.default_rng(1), size)
    states = states or [synth.FaceState() for _ in people]
    img, boxes = synth.render_people(size, people, states, bg, seed=3)
    return img, boxes


def test_label_components_counts_blobs() -> None:
    m = np.zeros((20, 30), dtype=bool)
    m[2:6, 2:6] = True
    m[10:18, 20:28] = True
    m[3, 15] = True
    stats = component_stats(label_components(m))
    assert [s[1] for s in stats] == [64, 16, 1]
    assert stats[0][2:] == (20, 10, 28, 18)


def test_skin_mask_covers_light_to_dark_tones() -> None:
    tones = np.array([[t for t in synth.SKIN_TONES]], dtype=np.float32)
    assert F.skin_mask(rgb_to_ycbcr(tones)).all()
    not_skin = np.array([[[0.1, 0.4, 0.2], [0.2, 0.3, 0.7], [0.5, 0.5, 0.5]]], dtype=np.float32)
    assert not F.skin_mask(rgb_to_ycbcr(not_skin)).any()


@pytest.mark.parametrize("tone", range(len(synth.SKIN_TONES)))
def test_detects_single_face_for_every_skin_tone(tone: int) -> None:
    img, boxes = _render([_person(0.5, synth.SKIN_TONES[tone])])
    faces = F.LightweightFaceBackend().detect(img)
    assert len(faces) == 1
    f = faces[0]
    tx, ty, tw, th = boxes[0]
    cx, cy = f.center
    assert abs(cx - (tx + tw / 2)) < 0.25 * tw
    assert abs(cy - (ty + th / 2)) < 0.3 * th
    assert f.left_eye.visible and f.right_eye.visible and f.mouth.visible
    assert f.left_eye.center[0] < f.right_eye.center[0]
    assert f.mouth.center[1] > f.left_eye.center[1]
    assert len(f.left_eye.landmarks) == 6


def test_detects_every_member_of_a_group_left_to_right() -> None:
    people = [_person(x, synth.SKIN_TONES[i * 2], 0.13) for i, x in enumerate((0.27, 0.5, 0.73))]
    img, _ = _render(people)
    faces = F.LightweightFaceBackend().detect(img)
    assert len(faces) == 3
    xs = [f.center[0] for f in faces]
    assert xs == sorted(xs)
    for f, p in zip(faces, people, strict=True):
        assert abs(f.center[0] - p.cx) < 0.05


def test_no_faces_in_a_faceless_scene() -> None:
    bg = synth._people_background(np.random.default_rng(4), (640, 427))
    img = (bg * 255).astype(np.uint8)
    assert F.LightweightFaceBackend().detect(img) == []


def test_yaw_sign_and_magnitude() -> None:
    p = [_person(0.5, synth.SKIN_TONES[1])]
    be = F.LightweightFaceBackend()
    front = be.detect(_render(p, [synth.FaceState()])[0])[0].yaw
    right = be.detect(_render(p, [synth.FaceState(yaw=0.85)])[0])[0].yaw
    left = be.detect(_render(p, [synth.FaceState(yaw=-0.85)])[0])[0].yaw
    assert abs(front) < 0.15
    assert right > 0.45 and left < -0.45


def test_detection_roundtrips_through_dict() -> None:
    img, _ = _render([_person(0.5, synth.SKIN_TONES[2])])
    f = F.LightweightFaceBackend().detect(img)[0]
    g = F.FaceDetection.from_dict(f.to_dict())
    assert g.box == pytest.approx(f.box, abs=1e-4)
    assert [c for p in g.left_eye.landmarks for c in p] == pytest.approx(
        [c for p in f.left_eye.landmarks for c in p], abs=1e-4
    )


def test_mesh_landmarks_map_to_detection() -> None:
    pts = np.zeros((478, 2))
    pts[:, 0] = np.linspace(0.3, 0.7, 478)
    pts[:, 1] = 0.5
    for i, (x, y) in zip(
        F._MESH_LEFT_EYE,
        [(0.40, 0.45), (0.42, 0.44), (0.44, 0.44), (0.46, 0.45), (0.44, 0.46), (0.42, 0.46)],
        strict=True,
    ):
        pts[i] = (x, y)
    for i, (x, y) in zip(
        F._MESH_RIGHT_EYE,
        [(0.54, 0.45), (0.56, 0.44), (0.58, 0.44), (0.60, 0.45), (0.58, 0.46), (0.56, 0.46)],
        strict=True,
    ):
        pts[i] = (x, y)
    pts[1], pts[234], pts[454] = (0.5, 0.5), (0.35, 0.5), (0.65, 0.5)
    det = F.mesh_to_detection(pts)
    assert det.landmark_source == "mesh"
    assert det.left_eye.center[0] < det.right_eye.center[0]
    assert abs(det.yaw) < 0.05


def test_backend_registry() -> None:
    assert isinstance(F.get_face_backend("lightweight"), F.LightweightFaceBackend)
    assert F.available_face_backends()["lightweight"] is True
    with pytest.raises(ValueError):
        F.get_face_backend("nope")


def test_opencv_backend_runs_when_installed() -> None:
    pytest.importorskip("cv2")
    img, _ = _render([_person(0.5, synth.SKIN_TONES[1], 0.25)])
    faces = F.OpenCVFaceBackend().detect(img)
    assert all(0 <= f.box[0] <= 1 for f in faces)


def test_opencv_backend_is_safe_across_threads() -> None:
    """Shared Haar cascades are not thread-safe; analysis runs in a thread pool."""
    pytest.importorskip("cv2")
    from concurrent.futures import ThreadPoolExecutor

    backend = F.OpenCVFaceBackend()
    images = [
        _render([_person(0.35, synth.SKIN_TONES[1], 0.22)])[0],
        _render([_person(0.6, synth.SKIN_TONES[3], 0.18)])[0],
        _render([_person(0.5, synth.SKIN_TONES[0], 0.3)])[0],
    ]
    expected = [len(backend.detect(im)) for im in images]

    def run(i: int) -> int:
        return len(backend.detect(images[i % len(images)]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(run, range(96)))
    assert got == [expected[i % len(images)] for i in range(96)]
