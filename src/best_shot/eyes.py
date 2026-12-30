"""Eye-open state and blink detection.

Three complementary cues per eye, each robust to a different failure:

* **Eye Aspect Ratio** (Soukupova & Cech, 2016) from six eyelid landmarks,
  `(|p2-p6| + |p3-p5|) / (2 |p1-p4|)`. Real FaceMesh landmarks when available,
  otherwise measured from the eye mask.
* **Eyelid aperture**: median vertical extent of the eye mask over its central columns,
  divided by eye width. A closed eye collapses to a thin lash line.
* **Iris/sclera contrast**: an open eye shows bright, desaturated sclera next to a dark
  iris; a closed eye shows only skin and a dark line.

Openness is judged per face (mean of the visible eyes) and per group, where the
*worst* person matters: one blink should sink a group frame.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .faces import FaceCues, Pt

# Calibration (see tests/test_eyes.py): open eyes measure EAR ~0.25-0.40, a closed eye's
# lash line ~0.05-0.12, half-closed ~0.15-0.2.
EAR_CENTER = 0.175
EAR_SCALE = 0.03
CLOSED_BELOW = 0.3
HALF_OPEN_BELOW = 0.6
UNKNOWN_OPENNESS = 0.75  # group openness when no eye could be read


@dataclass
class EyeState:
    ear: float
    aperture: float
    iris_contrast: float
    open_score: float
    closed: bool
    visible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EyeState:
        return cls(**d)


UNKNOWN_EYE = EyeState(ear=0.0, aperture=0.0, iris_contrast=0.0, open_score=0.5, closed=False, visible=False)  # fmt: skip


def eye_aspect_ratio(lm: Sequence[Pt]) -> float:
    """EAR from six (x, y) points ordered p1 (corner), p2, p3 (upper lid), p4 (corner), p5, p6."""
    if len(lm) != 6:
        raise ValueError("EAR needs exactly six landmarks")
    p = np.asarray(lm, dtype=np.float64)
    horiz = float(np.linalg.norm(p[0] - p[3]))
    if horiz <= 1e-9:
        return 0.0
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2.0 * horiz))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


# MediaPipe's eyeBlink blendshape, measured on real bursts: open eyes ~0.02-0.25 (higher
# when looking down), closed ~0.5-0.7 in a natural blink. A broad smile narrows the eyes
# and lifts eyeBlink to ~0.4-0.6 without closing them (laugh squint), so under a smile
# only a near-certain blink counts as closed.
BLINK_CENTER = 0.40
BLINK_SCALE = 0.07
SMILE_SQUINT = 0.6  # mean mouthSmile above which narrowed eyes are read as a squint
SQUINT_BLINK = 0.75  # under a smile, eyeBlink must exceed this to count as closed


def blendshape_openness(blink: float, smile: float = 0.0) -> float:
    """Openness in [0, 1] from a trained eyeBlink score, aware of laugh squints."""
    score = _sigmoid((BLINK_CENTER - blink) / BLINK_SCALE)
    if smile >= SMILE_SQUINT and blink < SQUINT_BLINK:
        score = max(score, HALF_OPEN_BELOW)
    return score


def analyze_eye(
    cues: FaceCues,
    box: tuple[int, int, int, int],
    landmarks: Sequence[Pt] = (),
    mesh: bool = False,
    visible: bool = True,
    blink: float | None = None,
    smile: float = 0.0,
) -> EyeState:
    """Openness of one eye. `box` and `landmarks` are in the face crop's pixel coordinates."""
    if not visible:
        return UNKNOWN_EYE
    h, w = cues.nonskin.shape
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return UNKNOWN_EYE
    m = cues.nonskin[y0:y1, x0:x1]
    cols = np.nonzero(m.any(axis=0))[0]
    if cols.size < 2:
        if blink is None:
            return UNKNOWN_EYE
        score = blendshape_openness(blink, smile)
        return EyeState(0.0, 0.0, 0.0, score, bool(score < CLOSED_BELOW))
    # Largest contiguous column run is the eye.
    splits = np.nonzero(np.diff(cols) > 1)[0]
    groups = np.split(cols, splits + 1)
    run = max(groups, key=lambda g: int(m[:, g].sum()))
    ex0, ex1 = int(run[0]), int(run[-1]) + 1
    ew = max(1, ex1 - ex0)
    centre = m[:, ex0 + ew // 4 : ex1 - ew // 4] if ew >= 4 else m[:, ex0:ex1]
    ext = []
    for c in range(centre.shape[1]):
        rows = np.nonzero(centre[:, c])[0]
        ext.append(float(int(rows[-1]) - int(rows[0]) + 1) if rows.size else 0.0)
    aperture = float(np.median(ext)) / ew if ext else 0.0
    ear = eye_aspect_ratio(landmarks) if len(landmarks) == 6 else aperture
    eye_px = m[:, ex0:ex1]
    n = max(1, int(eye_px.sum()))
    sclera = float((cues.bright[y0:y1, x0:x1][:, ex0:ex1] & eye_px).sum()) / n
    contrast = float(np.clip(sclera / 0.22, 0.0, 1.0))
    geo = ear if mesh else 0.5 * ear + 0.5 * aperture
    score = _sigmoid((geo - EAR_CENTER) / EAR_SCALE) * (0.7 + 0.3 * contrast)
    if mesh:
        score = _sigmoid((ear - 0.2) / 0.03)
    if blink is not None:  # a trained blink score beats any geometric estimate
        score = blendshape_openness(blink, smile)
    return EyeState(ear, aperture, contrast, float(score), bool(score < CLOSED_BELOW))


def face_openness(left: EyeState, right: EyeState) -> float | None:
    """Mean openness of the visible eyes, or None when neither eye was found."""
    vis = [e.open_score for e in (left, right) if e.visible]
    return float(np.mean(vis)) if vis else None


@dataclass(frozen=True)
class GroupEyes:
    n_faces: int
    mean_open: float
    min_open: float
    blinking: int
    half_open: int
    unknown: int = 0

    @property
    def label(self) -> str:
        if self.n_faces == 0:
            return "no faces"
        if self.unknown == self.n_faces:
            return "eyes unknown"
        tail = f", {self.unknown} unknown" if self.unknown else ""
        if self.blinking:
            return f"{self.blinking}/{self.n_faces} blinking{tail}"
        known = self.n_faces - self.unknown
        return f"{known - self.half_open}/{self.n_faces} eyes open{tail}"


def group_eyes(openness: Sequence[float | None]) -> GroupEyes:
    known = [o for o in openness if o is not None]
    unknown = len(openness) - len(known)
    if not known:  # nothing readable: neutral, so unreadable eyes neither win nor lose
        return GroupEyes(len(openness), UNKNOWN_OPENNESS, UNKNOWN_OPENNESS, 0, 0, unknown)
    blink = sum(1 for o in known if o < CLOSED_BELOW)
    half = sum(1 for o in known if CLOSED_BELOW <= o < HALF_OPEN_BELOW)
    return GroupEyes(len(openness), float(np.mean(known)), float(min(known)), blink, half, unknown)
