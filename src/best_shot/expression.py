"""Facial expression naturalness and micro-expression scoring.

Per face, from the mouth, brows, eyes and head pose:

* **Smile / lip-corner lift**: how far the mouth corners sit above the lip mid-line,
  relative to mouth width.
* **Symmetry**: left vs right corner height (a lopsided smirk or grimace scores low).
* **Mouth opening**: dark cavity (and teeth) height over mouth width. Open *without* a
  lift is the classic mid-sentence face; open *with* a symmetric lift is a laugh.
* **Brow tension**: brow-to-eye distance relative to face height.
* **Squint balance**: half-open eyes without a smile read as squinting; a Duchenne smile
  is allowed to narrow the eyes a little.
* **Frontal pose**: 1 - |yaw|.

Everything is interpretable and produces machine-readable reasons. Burst-relative
stability (the same person across the burst) lives in `people.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .faces import FaceCues, Pt
from .imageops import component_stats, label_components

MID_SPEECH_OPEN = 0.15
SMILE_FULL = 0.12
TURNED_AWAY = 0.45


@dataclass
class MouthMeasure:
    width: float
    lift: float
    asym: float
    opening: float
    found: bool = True


@dataclass
class FaceExpression:
    smile: float
    lift: float
    symmetry: float
    mouth_open: float
    mid_speech: bool
    brow_tension: float
    squint: bool
    frontal: float
    score: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FaceExpression:
        return cls(**d)


def measure_mouth(
    cues: FaceCues, box: tuple[int, int, int, int], landmarks: Sequence[Pt] = (), mesh: bool = False
) -> MouthMeasure:
    """Mouth geometry inside `box` (face-crop pixels). Mesh landmarks are used directly."""
    if mesh and len(landmarks) == 4:
        p = np.asarray(
            landmarks, dtype=np.float64
        )  # left corner, upper lip, right corner, lower lip
        width = float(np.linalg.norm(p[2] - p[0]))
        if width <= 1e-9:
            return MouthMeasure(0, 0, 0, 0, False)
        mid = 0.5 * (p[1, 1] + p[3, 1])
        lift = float((mid - 0.5 * (p[0, 1] + p[2, 1])) / width)
        return MouthMeasure(
            width, lift, float((p[0, 1] - p[2, 1]) / width), float(abs(p[3, 1] - p[1, 1]) / width)
        )
    h, w = cues.nonskin.shape
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0, y0 = max(0, int(box[0] - 0.15 * bw)), max(0, int(box[1] - 0.3 * bh))
    x1, y1 = min(w, int(box[2] + 0.15 * bw)), min(h, int(box[3] + 0.3 * bh))
    if x1 - x0 < 4 or y1 - y0 < 3:
        return MouthMeasure(0, 0, 0, 0, False)
    inside = cues.inside[y0:y1, x0:x1]
    cav = (cues.dark[y0:y1, x0:x1] | cues.bright[y0:y1, x0:x1]) & inside
    m = ((cues.redness[y0:y1, x0:x1] > 9.0) | cav) & inside
    if int(m.sum()) < 4:
        return MouthMeasure(0, 0, 0, 0, False)
    lab = label_components(m)
    best = component_stats(lab)[0]
    comp = lab == best[0]
    cols = np.nonzero(comp.any(axis=0))[0]
    if cols.size < 4:
        return MouthMeasure(0, 0, 0, 0, False)
    tops = np.array([np.nonzero(comp[:, c])[0][0] for c in cols], dtype=np.float64)
    bots = np.array([np.nonzero(comp[:, c])[0][-1] + 1 for c in cols], dtype=np.float64)
    mids = (tops + bots) / 2
    width = float(cols[-1] - cols[0] + 1)
    k = max(1, len(cols) // 10)
    left, right = float(mids[:k].mean()), float(mids[-k:].mean())
    c0, c1 = int(0.4 * len(cols)), max(int(0.6 * len(cols)), int(0.4 * len(cols)) + 1)
    centre = float(mids[c0:c1].mean())
    lift = (centre - 0.5 * (left + right)) / width
    cc = cav & comp
    ext = []
    for c in cols[c0:c1]:
        rows = np.nonzero(cc[:, c])[0]
        ext.append(float(int(rows[-1]) - int(rows[0]) + 1) if rows.size else 0.0)
    opening = float(np.max(ext)) / width if ext else 0.0
    return MouthMeasure(width, float(lift), float((left - right) / width), opening)


def score_expression(
    mouth: MouthMeasure,
    eye_open: float | None,
    yaw: float,
    brow_eye_gap: float | None,
) -> FaceExpression:
    """Fuse mouth, eyes, brows and pose into a naturalness score with reasons.

    `brow_eye_gap` is the brow-to-eye distance divided by face height.
    """
    reasons: list[str] = []
    if mouth.found:
        smile = float(np.clip(mouth.lift / SMILE_FULL, 0.0, 1.0))
        symmetry = 1.0 - float(np.clip((abs(mouth.asym) - 0.025) / 0.07, 0.0, 1.0))
        opening = mouth.opening
        mid_speech = opening > MID_SPEECH_OPEN and (mouth.lift < 0.06 or symmetry < 0.5)
        if mid_speech:
            mouth_nat = 0.15
        elif opening > MID_SPEECH_OPEN:
            mouth_nat = 0.75 + 0.25 * smile
        else:
            mouth_nat = 0.6 + 0.4 * smile
        mouth_nat *= 0.6 + 0.4 * symmetry
    else:
        smile, symmetry, opening, mid_speech, mouth_nat = 0.0, 1.0, 0.0, False, 0.5
    tension = (
        0.0 if brow_eye_gap is None else float(np.clip((0.12 - brow_eye_gap) / 0.06, 0.0, 1.0))
    )
    squint = eye_open is not None and 0.3 <= eye_open < 0.6 and smile < 0.3
    frontal = 1.0 - float(np.clip((abs(yaw) - 0.15) / 0.5, 0.0, 1.0))
    score = 0.45 * mouth_nat + 0.12 * symmetry + 0.08 * (1.0 - tension) + 0.35 * frontal
    if squint:
        score *= 0.85
    if mid_speech:
        reasons.append("mid_speech_mouth")
    elif mouth.found and smile >= 0.4 and symmetry >= 0.5:
        reasons.append("natural_smile")
    elif mouth.found and smile >= 0.25 and symmetry < 0.5:
        reasons.append("lopsided_smile")
    elif mouth.found:
        reasons.append("neutral_relaxed")
    if tension >= 0.6:
        reasons.append("brow_tension")
    if squint:
        reasons.append("squinting")
    if abs(yaw) > TURNED_AWAY:
        reasons.append("turned_away")
    return FaceExpression(
        smile=smile, lift=float(mouth.lift), symmetry=symmetry, mouth_open=float(opening),
        mid_speech=bool(mid_speech), brow_tension=tension, squint=bool(squint), frontal=frontal,
        score=float(np.clip(score, 0.0, 1.0)), reasons=reasons,
    )  # fmt: skip
