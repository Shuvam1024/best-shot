"""People analysis: per-face eyes + expression + sharpness, frame-level aggregates,
and burst-relative stability across the frames of one burst.

Frame level: every face gets an eye state, an expression and a face sharpness; the
frame gets flat `PEOPLE_FEATURE_NAMES` aggregates (worst-person openness, blink count,
mid-speech count, face-anchored composition, ...).

Burst level: faces are tracked across the burst by position (no recognition), each
person's median eye openness and mouth opening form a personal baseline, and
deviations from it (half-blinks, transient mid-sentence mouths) become reasons and a
stability factor. The tracker also reports the frame each person looks best in.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .expression import TURNED_AWAY, FaceExpression, MouthMeasure, measure_mouth, score_expression
from .eyes import CLOSED_BELOW, HALF_OPEN_BELOW, EyeState, analyze_eye, face_openness, group_eyes
from .faces import FaceBackend, FaceDetection, face_cues
from .imageops import ByteArray, FloatArray, luma, noise_sigma, to_float
from .quality import SHARP_CENTER, SHARP_SCALE, burst_motion, directional_energy, face_composition

PEOPLE_FEATURE_NAMES: tuple[str, ...] = (
    "n_faces",
    "eyes_open_mean",
    "eyes_open_min",
    "blink_count",
    "half_open_count",
    "expression_mean",
    "expression_min",
    "smile_mean",
    "mouth_open_max",
    "mid_speech_count",
    "yaw_max",
    "face_sharpness_min",
    "face_sharpness_mean",
    "face_composition",
    "face_cropped",
    "eyes_unknown_count",
)

# When the eyes can't be judged, say so instead of guessing open or closed.
MIN_EYE_FACE_PX = 40  # face height (analysis pixels) below which eyes are too small to read
PROFILE_YAW = 0.8  # |yaw| (-1..1) beyond which the far eye is hidden
SUNGLASS_DARK = 0.45  # eye patch mean luma relative to the face's median luma
SUNGLASS_FLAT = 0.05  # and its luma spread: dark lenses are dark and flat
NO_PEOPLE: dict[str, float] = {
    "n_faces": 0.0, "eyes_open_mean": 1.0, "eyes_open_min": 1.0, "blink_count": 0.0,
    "half_open_count": 0.0, "expression_mean": 0.0, "expression_min": 0.0, "smile_mean": 0.0,
    "mouth_open_max": 0.0, "mid_speech_count": 0.0, "yaw_max": 0.0, "face_sharpness_min": 0.0,
    "face_sharpness_mean": 0.0, "face_composition": 0.0, "face_cropped": 0.0,
    "eyes_unknown_count": 0.0,
}  # fmt: skip


@dataclass
class FaceAnalysis:
    detection: FaceDetection
    left: EyeState
    right: EyeState
    expression: FaceExpression
    eye_open: float | None
    sharpness: float
    focus: float
    grad_energy: list[float]
    eyes_unknown: str = ""  # "", "small", "profile" or "sunglasses"

    @property
    def blinking(self) -> bool:
        return self.eye_open is not None and self.eye_open < CLOSED_BELOW

    @property
    def half_open(self) -> bool:
        return self.eye_open is not None and CLOSED_BELOW <= self.eye_open < HALF_OPEN_BELOW

    @property
    def quality(self) -> float:
        """How good this person looks in this frame, 0-1 (used for per-person best frame)."""
        eyes = 0.5 if self.eye_open is None else self.eye_open
        return float(0.45 * eyes + 0.4 * self.expression.score + 0.15 * self.sharpness)

    def to_dict(self) -> dict[str, Any]:
        return {
            "detection": self.detection.to_dict(),
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
            "expression": self.expression.to_dict(),
            "eye_open": None if self.eye_open is None else round(self.eye_open, 4),
            "sharpness": round(self.sharpness, 4),
            "focus": round(self.focus, 5),
            "grad_energy": [float(f"{v:.6g}") for v in self.grad_energy],
            "eyes_unknown": self.eyes_unknown,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FaceAnalysis:
        return cls(
            FaceDetection.from_dict(d["detection"]),
            EyeState.from_dict(d["left"]),
            EyeState.from_dict(d["right"]),
            FaceExpression.from_dict(d["expression"]),
            d["eye_open"],
            float(d["sharpness"]),
            float(d["focus"]),
            [float(v) for v in d["grad_energy"]],
            str(d.get("eyes_unknown", "")),
        )


@dataclass
class PeopleReport:
    faces: list[FaceAnalysis]
    features: dict[str, float]

    @property
    def eyes_label(self) -> str:
        return group_eyes([f.eye_open for f in self.faces]).label

    def to_json(self) -> str:
        return json.dumps({"faces": [f.to_dict() for f in self.faces], "features": self.features})

    @classmethod
    def from_json(cls, text: str) -> PeopleReport:
        d = json.loads(text)
        return cls(
            [FaceAnalysis.from_dict(f) for f in d["faces"]],
            {k: float(v) for k, v in d["features"].items()},
        )


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _px(
    box: tuple[float, float, float, float], ox: float, oy: float, W: int, H: int
) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return (
        round(x * W - ox),
        round(y * H - oy),
        round((x + w) * W - ox),
        round((y + h) * H - oy),
    )


def face_focus(focus_map: FloatArray | None, box: tuple[float, float, float, float]) -> float:
    """Raw focus (75th percentile of the focus-map tiles a face box covers)."""
    if focus_map is None:
        return SHARP_CENTER
    gh, gw = focus_map.shape
    x, y, w, h = box
    c0, c1 = int(np.floor(max(0.0, x) * gw)), int(np.ceil(min(1.0, x + w) * gw))
    r0, r1 = int(np.floor(max(0.0, y) * gh)), int(np.ceil(min(1.0, y + h) * gh))
    tiles = focus_map[r0 : max(r1, r0 + 1), c0 : max(c1, c0 + 1)]
    return float(np.quantile(tiles, 0.75)) if tiles.size else 0.0


UNREAD_EXPRESSION = 0.5  # neutral expression score when no face is big enough to read


def eyes_unknown_reason(
    det: FaceDetection, gray: FloatArray, fx0: int, fy0: int, W: int, H: int
) -> str:
    """Why this face's eyes can't be judged ("" when they can); gray is the face crop."""
    if det.box[3] * H < MIN_EYE_FACE_PX:
        return "small"
    if abs(det.yaw) >= PROFILE_YAW:
        return "profile"
    face_luma = float(np.median(gray)) if gray.size else 0.0
    patches = []
    for e in (det.left_eye, det.right_eye):
        if not e.visible:
            continue
        x0, y0, x1, y1 = _px(e.box, fx0, fy0, W, H)
        patch = gray[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
        if patch.size >= 9:
            patches.append(patch)
    if (
        patches
        and face_luma > 0.05
        and all(
            float(p.mean()) < SUNGLASS_DARK * face_luma and float(p.std()) < SUNGLASS_FLAT
            for p in patches
        )
    ):
        return "sunglasses"
    return ""


def analyze_face(
    rgb: FloatArray, det: FaceDetection, focus_map: FloatArray | None = None
) -> FaceAnalysis:
    H, W = rgb.shape[:2]
    fx0, fy0, fx1, fy1 = _px(det.box, 0, 0, W, H)
    fx0, fy0 = max(0, fx0), max(0, fy0)
    fx1, fy1 = min(W, max(fx1, fx0 + 8)), min(H, max(fy1, fy0 + 8))
    crop = rgb[fy0:fy1, fx0:fx1]
    cues = face_cues(crop)
    mesh = det.landmark_source == "mesh"

    def lms(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(p[0] * W - fx0, p[1] * H - fy0) for p in points]

    # Blendshapes are named from the subject's side: the image-left eye is their right.
    bs = det.blendshapes
    blinks = (bs.get("eyeBlinkRight"), bs.get("eyeBlinkLeft"))
    smile = 0.5 * (bs.get("mouthSmileLeft", 0.0) + bs.get("mouthSmileRight", 0.0))
    eyes = [
        analyze_eye(
            cues, _px(e.box, fx0, fy0, W, H), lms(e.landmarks), mesh, e.visible, blink, smile
        )
        for e, blink in zip((det.left_eye, det.right_eye), blinks, strict=True)
    ]
    openness = face_openness(eyes[0], eyes[1])
    gray = luma(crop)
    unknown = eyes_unknown_reason(det, gray, fx0, fy0, W, H)
    if unknown:
        openness = None
    if det.mouth.visible:
        mouth = measure_mouth(
            cues, _px(det.mouth.box, fx0, fy0, W, H), lms(det.mouth.landmarks), mesh
        )
    else:
        mouth = MouthMeasure(0.0, 0.0, 0.0, 0.0, False)
    gaps = [
        (e.center[1] - b) / max(det.box[3], 1e-6)
        for e, b in ((det.left_eye, det.brows[0]), (det.right_eye, det.brows[1]))
        if b is not None and e.visible
    ]
    expr = score_expression(mouth, openness, det.yaw, float(np.mean(gaps)) if gaps else None)
    energy = (
        directional_energy(gray, noise_sigma(gray)).tolist() if min(gray.shape) >= 8 else [0.0] * 4
    )
    focus = face_focus(focus_map, det.box)
    sharp = _sigmoid((focus - SHARP_CENTER) / SHARP_SCALE)
    return FaceAnalysis(det, eyes[0], eyes[1], expr, openness, sharp, focus, energy, unknown)


def people_features(faces: Sequence[FaceAnalysis]) -> dict[str, float]:
    if not faces:
        return dict(NO_PEOPLE)
    g = group_eyes([f.eye_open for f in faces])
    # A face too small for its eyes is too small for its mouth and head turn as well.
    readable = [f for f in faces if f.eyes_unknown != "small"]
    ex = [f.expression.score for f in readable] or [UNREAD_EXPRESSION]
    sh = [f.sharpness for f in faces]
    comp, cropped = face_composition(
        [
            (
                f.detection.box,
                0.5 * (f.detection.left_eye.center[1] + f.detection.right_eye.center[1]),
            )
            for f in faces
        ]
    )
    return {
        "n_faces": float(len(faces)),
        "eyes_open_mean": g.mean_open,
        "eyes_open_min": g.min_open,
        "blink_count": float(g.blinking),
        "half_open_count": float(g.half_open),
        "expression_mean": float(np.mean(ex)),
        "expression_min": float(np.min(ex)),
        "smile_mean": float(np.mean([f.expression.smile for f in readable])) if readable else 0.0,
        "mouth_open_max": max((f.expression.mouth_open for f in readable), default=0.0),
        "mid_speech_count": float(sum(f.expression.mid_speech for f in readable)),
        "yaw_max": max((abs(f.detection.yaw) for f in readable), default=0.0),
        "face_sharpness_min": float(np.min(sh)),
        "face_sharpness_mean": float(np.mean(sh)),
        "face_composition": comp,
        "face_cropped": float(cropped),
        "eyes_unknown_count": float(g.unknown),
    }


def analyze_people(
    rgb: ByteArray | FloatArray, backend: FaceBackend, focus_map: FloatArray | None = None
) -> PeopleReport:
    """Detect faces and analyse every one of them."""
    img = to_float(rgb)[..., :3]
    u8: ByteArray = (
        np.asarray(rgb, dtype=np.uint8)
        if rgb.dtype == np.uint8
        else (np.clip(img, 0, 1) * 255).astype(np.uint8)
    )
    dets = backend.detect(u8[..., :3])
    faces = [analyze_face(img, d, focus_map) for d in dets]
    return PeopleReport(faces, people_features(faces))


# --------------------------------------------------------------------------- bursts


@dataclass
class FrameAdjust:
    stability: float = 1.0
    face_motion: float = 0.0
    face_focus_rel: float = 1.0
    reasons: list[str] = field(default_factory=list)
    person_notes: list[str] = field(default_factory=list)


@dataclass
class BurstPeople:
    """Burst-relative people analysis for one cluster (indices are global frame indices)."""

    tracks: list[dict[int, int]]
    adjust: dict[int, FrameAdjust]
    best_frame: list[int | None]
    composite_hint: str | None = None


def track_people(
    members: Sequence[int], reports: Mapping[int, PeopleReport | None], max_dist: float = 0.6
) -> list[dict[int, int]]:
    """Greedy position tracking: {frame index: face index} per person.

    Distances are face-centre offsets in units of face width, so the tolerance scales
    with how big people are in the frame.
    """
    frames = [m for m in members if reports.get(m) is not None and reports[m].faces]  # type: ignore[union-attr]
    if not frames:
        return []
    anchor = max(frames, key=lambda m: len(reports[m].faces))  # type: ignore[union-attr]
    tracks: list[dict[int, int]] = [{anchor: j} for j in range(len(reports[anchor].faces))]  # type: ignore[union-attr]
    last: list[tuple[float, float, float]] = []
    for f in reports[anchor].faces:  # type: ignore[union-attr]
        cx, cy = f.detection.center
        last.append((cx, cy, f.detection.box[2]))
    order = sorted(frames, key=lambda m: abs(m - anchor))
    for m in order:
        if m == anchor:
            continue
        faces = reports[m].faces  # type: ignore[union-attr]
        pairs = []
        for j, f in enumerate(faces):
            cx, cy = f.detection.center
            for t, (tx, ty, tw) in enumerate(last):
                d = float(np.hypot(cx - tx, cy - ty)) / max(tw, 1e-6)
                pairs.append((d, j, t))
        used_f: set[int] = set()
        used_t: set[int] = set()
        for d, j, t in sorted(pairs):
            if d > max_dist or j in used_f or t in used_t:
                continue
            tracks[t][m] = j
            used_f.add(j)
            used_t.add(t)
            cx, cy = faces[j].detection.center
            last[t] = (cx, cy, faces[j].detection.box[2])
        for j, f in enumerate(faces):
            if j not in used_f:
                tracks.append({m: j})
                cx, cy = f.detection.center
                last.append((cx, cy, f.detection.box[2]))
    return tracks


def burst_relative(
    members: Sequence[int], reports: Mapping[int, PeopleReport | None]
) -> BurstPeople:
    """Personal baselines across a burst: half-blinks, transient mouths, best frames."""
    tracks = track_people(members, reports)
    adjust = {m: FrameAdjust() for m in members}
    best: list[int | None] = []
    for p, track in enumerate(tracks):
        obs = {m: reports[m].faces[j] for m, j in track.items()}  # type: ignore[union-attr]
        best.append(max(obs, key=lambda m: obs[m].quality) if obs else None)
        if len(obs) < 3:
            continue
        reference = len(obs) >= 6
        opens = [f.eye_open for f in obs.values() if f.eye_open is not None]
        med_open = float(np.median(opens)) if opens else None
        med_mouth = float(np.median([f.expression.mouth_open for f in obs.values()]))
        med_lift = float(np.median([f.expression.lift for f in obs.values()]))
        med_focus = float(np.median([f.focus for f in obs.values()]))
        shapes = np.array([f.grad_energy for f in obs.values()], dtype=np.float64)
        shapes = shapes / np.maximum(shapes.sum(axis=1, keepdims=True), 1e-12)
        med_energy = np.median(shapes, axis=0)
        for m, f in obs.items():
            dev = 0.0
            if med_open is not None and f.eye_open is not None and med_open >= 0.6:
                rel = f.eye_open / med_open
                dev += 2.5 * max(0.0, 0.9 - rel)
                if not f.blinking and rel < 0.75:
                    adjust[m].reasons.append("half_blink")
                    adjust[m].person_notes.append(f"person {p + 1}: half-blink")
            excess = f.expression.mouth_open - med_mouth
            if excess > 0.12 and f.eyes_unknown != "small" and f.expression.lift < med_lift + 0.03:
                dev += 3.0 * excess
                if not f.expression.mid_speech:
                    adjust[m].reasons.append("mid_speech_mouth")
                adjust[m].person_notes.append(f"person {p + 1}: mouth mid-word")
            ge = np.asarray(f.grad_energy, dtype=np.float64)
            ge = ge / max(float(ge.sum()), 1e-12)
            fm, _ = burst_motion(ge.astype(np.float32), med_energy.astype(np.float32))
            if not reference:
                fm = 0.0
            adjust[m].face_motion = max(adjust[m].face_motion, fm)
            if fm >= 0.5:
                adjust[m].reasons.append("face_motion_blur")
                adjust[m].person_notes.append(f"person {p + 1}: motion blur")
            rel_focus = f.focus / max(med_focus, 1e-6)
            adjust[m].face_focus_rel = min(adjust[m].face_focus_rel, rel_focus)
            if abs(f.detection.yaw) > TURNED_AWAY:
                adjust[m].person_notes.append(f"person {p + 1}: turned away")
            adjust[m].stability = min(adjust[m].stability, float(np.exp(-dev)))
    for a in adjust.values():
        a.reasons = sorted(set(a.reasons))
    hint = None
    distinct = {b for b in best if b is not None}
    if len(tracks) > 1 and len(distinct) > 1:
        hint = ", ".join(
            f"person {i + 1} looks best in frame {b}" for i, b in enumerate(best) if b is not None
        )
    return BurstPeople(tracks, adjust, best, hint)
