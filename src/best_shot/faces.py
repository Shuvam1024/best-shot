"""Multi-face detection and facial landmark localisation.

Detection (where are the faces?) and localisation (where are the eyes, brows and
mouth inside a face box?) are separate steps. Every backend produces the same
`FaceDetection` record, so the eye, expression and composition models downstream never
care which detector ran:

* `LandmarkerFaceBackend` (`[detect]` extra, used automatically when installed): YuNet
  boxes, then the MediaPipe Face Landmarker per face (478 landmarks, 52 blendshapes).
* `LightweightFaceBackend` (fallback without the extra): pure NumPy. Skin chroma in YCbCr, connected
  components, an elliptical head model and facial-feature evidence (dark, non-skin
  holes where eyes and a mouth should be). Deterministic and dependency-free.
* `OpenCVFaceBackend` (`[opencv]` extra): Haar cascade or YuNet boxes, refined by the
  same pixel-level localiser.
* `MediaPipeFaceBackend` (`[mediapipe]` extra): FaceMesh landmarks, giving true
  six-point eye contours for the Eye Aspect Ratio.

All coordinates in a `FaceDetection` are normalised to [0, 1] of the analysed image.
"Left" and "right" are image left and right (the viewer's point of view).
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .imageops import (
    ByteArray,
    FloatArray,
    box_blur,
    component_stats,
    label_components,
    resize,
    rgb_to_ycbcr,
    to_float,
)
from .taskpool import shared_pool

Box = tuple[float, float, float, float]  # x, y, w, h
Pt = tuple[float, float]
BoolArray = NDArray[np.bool_]

FACES_VERSION = "f4"
# Eyes sit about this far either side of the face axis (radians); see mesh_yaw.
MESH_EYE_ANGLE = float(np.radians(20.0))
# Skin chroma box (BT.601 full range). Chroma is largely independent of skin tone;
# luma is only used as a floor so deep shadows and black hair are excluded.
SKIN_CB = (77.0, 127.0)
SKIN_CR = (133.0, 173.0)
SKIN_Y_MIN = 30.0
PROXY_SIDE = 320


class FaceBackendUnavailable(RuntimeError):
    """An optional face backend's dependency is not installed."""


@dataclass
class EyeRegion:
    box: Box
    landmarks: list[Pt] = field(default_factory=list)  # p1..p6 in EAR order
    visible: bool = True

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)


@dataclass
class MouthRegion:
    box: Box
    landmarks: list[Pt] = field(default_factory=list)  # left corner, top, right corner, bottom
    visible: bool = True

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)


@dataclass
class FaceDetection:
    box: Box
    left_eye: EyeRegion
    right_eye: EyeRegion
    mouth: MouthRegion
    yaw: float = 0.0
    confidence: float = 1.0
    brows: tuple[float | None, float | None] = (None, None)
    backend: str = "lightweight"
    landmark_source: str = "estimated"
    # Trained expression scores (MediaPipe names, subject's point of view), when available.
    blendshapes: dict[str, float] = field(default_factory=dict)

    @property
    def center(self) -> Pt:
        x, y, w, h = self.box
        return (x + w / 2, y + h / 2)

    def to_dict(self) -> dict[str, Any]:
        def r(v: Sequence[float]) -> list[float]:
            return [round(float(a), 5) for a in v]

        return {
            "box": r(self.box),
            "left_eye": {"box": r(self.left_eye.box), "landmarks": [r(p) for p in self.left_eye.landmarks], "visible": self.left_eye.visible},
            "right_eye": {"box": r(self.right_eye.box), "landmarks": [r(p) for p in self.right_eye.landmarks], "visible": self.right_eye.visible},
            "mouth": {"box": r(self.mouth.box), "landmarks": [r(p) for p in self.mouth.landmarks], "visible": self.mouth.visible},
            "yaw": round(self.yaw, 4),
            "confidence": round(self.confidence, 4),
            "brows": list(self.brows),
            "backend": self.backend,
            "landmark_source": self.landmark_source,
            **({"blendshapes": {k: round(v, 4) for k, v in self.blendshapes.items()}} if self.blendshapes else {}),
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FaceDetection:
        def eye(e: dict[str, Any]) -> EyeRegion:
            return EyeRegion(_box(e["box"]), [_pt(p) for p in e["landmarks"]], bool(e["visible"]))

        m = d["mouth"]
        brows = d.get("brows") or [None, None]
        return cls(
            box=_box(d["box"]),
            left_eye=eye(d["left_eye"]),
            right_eye=eye(d["right_eye"]),
            mouth=MouthRegion(_box(m["box"]), [_pt(p) for p in m["landmarks"]], bool(m["visible"])),
            yaw=float(d["yaw"]),
            confidence=float(d["confidence"]),
            brows=(brows[0], brows[1]),
            backend=str(d.get("backend", "lightweight")),
            landmark_source=str(d.get("landmark_source", "estimated")),
            blendshapes={str(k): float(v) for k, v in (d.get("blendshapes") or {}).items()},
        )


def _box(v: Sequence[float]) -> Box:
    return (float(v[0]), float(v[1]), float(v[2]), float(v[3]))


def _pt(v: Sequence[float]) -> Pt:
    return (float(v[0]), float(v[1]))


class FaceBackend(Protocol):
    name: str
    version: str

    def detect(self, rgb: ByteArray) -> list[FaceDetection]: ...


# --------------------------------------------------------------------------- pixel cues


def skin_mask(ycc: FloatArray) -> BoolArray:
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    out: BoolArray = (
        (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1]) & (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1])
        & (y >= SKIN_Y_MIN)
    )  # fmt: skip
    return out


@dataclass
class FaceCues:
    """Per-pixel cues for one face crop, relative to that face's own skin."""

    skin: BoolArray
    nonskin: BoolArray
    dark: BoolArray
    bright: BoolArray
    redness: FloatArray
    luma: FloatArray
    inside: BoolArray
    skin_luma: float


def face_cues(crop: FloatArray) -> FaceCues:
    """Skin reference and feature masks for an RGB float crop of one face."""
    h, w = crop.shape[:2]
    ycc = rgb_to_ycbcr(crop)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (((xx + 0.5 - w / 2) / (0.47 * w)) ** 2 + ((yy + 0.5 - h / 2) / (0.5 * h)) ** 2) <= 1.0
    skin = skin_mask(ycc) & inside
    ref = skin if int(skin.sum()) >= 16 else inside
    ry, rcb, rcr = (float(np.median(c[ref])) for c in (y, cb, cr))
    mx, mn = crop.max(axis=-1), crop.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    ref_sat = float(np.median(sat[ref]))
    chroma = np.hypot(cb - rcb, cr - rcr)
    dark = (y < 0.66 * ry) & inside
    bright = (y > 0.92 * ry) & (sat < 0.55 * ref_sat + 0.02) & (y > 110.0) & inside
    nonskin = (dark | bright | (chroma > 22.0)) & inside
    redness = ((cr - rcr) - 0.6 * (cb - rcb)).astype(np.float32)
    return FaceCues(skin, nonskin, dark, bright, redness, (y / 255.0).astype(np.float32),
                    inside, ry / 255.0)  # fmt: skip


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Inclusive-exclusive [start, end) runs of True in a 1-D mask."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def _smooth1(v: NDArray[Any]) -> NDArray[np.float64]:
    p = np.pad(np.asarray(v, dtype=np.float64), 1, mode="edge")
    out: NDArray[np.float64] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4.0
    return out


@dataclass
class _Eye:
    x0: float
    x1: float
    cy: float
    landmarks: list[Pt]
    brow: float | None
    visible: bool


def _find_eye(cues: FaceCues, c0: int, c1: int, limit: float = 0.62) -> _Eye:
    h, w = cues.nonskin.shape
    r0, r1 = int(0.10 * h), max(int(limit * h), int(0.10 * h) + 3)
    sub = cues.nonskin[r0:r1, c0:c1]
    prof = _smooth1(sub.mean(axis=1))
    peak = float(np.max(prof)) if prof.size else 0.0
    runs = _runs(prof > max(0.07, 0.25 * peak)) if peak > 0.06 else []
    runs = [r for r in runs if r[1] - r[0] >= 1]
    if not runs:
        cx = (c0 + c1) / 2
        return _Eye(cx - 0.12 * w, cx + 0.12 * w, 0.42 * h, [], None, False)
    a, b = runs[-1]
    brow = None
    if len(runs) >= 2:
        pa, pb = runs[-2]
        brow = r0 + (pa + pb) / 2
    a, b = max(0, a - 1), min(sub.shape[0], b + 1)
    band = sub[a:b]
    cols: NDArray[np.bool_] = np.asarray(band.any(axis=0), dtype=np.bool_)
    cruns = _runs(cols)
    if not cruns:
        cx = (c0 + c1) / 2
        return _Eye(cx - 0.12 * w, cx + 0.12 * w, r0 + (a + b) / 2, [], brow, False)
    # Largest column run, weighted by how much of the band it fills.
    best = max(cruns, key=lambda r: float(band[:, r[0] : r[1]].sum()))
    x0, x1 = best
    ew = max(1, x1 - x0)
    ys = []
    for t in (0.0, 1 / 3, 0.5, 2 / 3, 1.0):
        col = min(x1 - 1, x0 + round(t * (ew - 1)))
        rows = np.nonzero(band[:, col])[0]
        if rows.size:
            ys.append((float(rows[0]), float(rows[-1]) + 1.0))
        else:
            ys.append((float(b - a) / 2, float(b - a) / 2))
    cy = r0 + a + (ys[2][0] + ys[2][1]) / 2

    def top(i: int) -> float:
        return r0 + a + ys[i][0]

    def bot(i: int) -> float:
        return r0 + a + ys[i][1]

    gx0, gx1 = c0 + x0, c0 + x1
    lm: list[Pt] = [
        (gx0, cy),
        (gx0 + ew / 3, top(1)),
        (gx0 + 2 * ew / 3, top(3)),
        (gx1, cy),
        (gx0 + 2 * ew / 3, bot(3)),
        (gx0 + ew / 3, bot(1)),
    ]
    return _Eye(float(gx0), float(gx1), cy, lm, brow, True)


def _find_mouth(cues: FaceCues) -> tuple[tuple[float, float, float, float], list[Pt], bool]:
    h, w = cues.nonskin.shape
    r0, r1 = int(0.60 * h), max(int(0.97 * h), int(0.60 * h) + 3)
    c0, c1 = int(0.18 * w), max(int(0.82 * w), int(0.18 * w) + 3)
    red = cues.redness[r0:r1, c0:c1]
    inside = cues.inside[r0:r1, c0:c1]
    m = ((red > 9.0) | cues.dark[r0:r1, c0:c1] | cues.bright[r0:r1, c0:c1]) & inside
    if int(m.sum()) < 4:
        cx, cy = 0.5 * w, 0.8 * h
        return (cx - 0.18 * w, cy - 0.06 * h, cx + 0.18 * w, cy + 0.06 * h), [], False
    lab = label_components(m)
    stats = component_stats(lab)
    # Prefer large components near the horizontal centre.
    mid = (c1 - c0) / 2

    def score(s: tuple[int, int, int, int, int, int]) -> float:
        cxs = (s[2] + s[4]) / 2
        return s[1] * float(np.exp(-(((cxs - mid) / (0.35 * (c1 - c0))) ** 2)))

    best = max(stats[:6], key=score)
    comp = lab == best[0]
    x0, y0, x1, y1 = best[2], best[3], best[4], best[5]
    cols = np.nonzero(comp.any(axis=0))[0]
    tops = np.array([np.nonzero(comp[:, c])[0][0] for c in cols], dtype=np.float64)
    bots = np.array([np.nonzero(comp[:, c])[0][-1] + 1 for c in cols], dtype=np.float64)
    mids = (tops + bots) / 2
    k = max(1, len(cols) // 10)
    left = (float(c0 + cols[0]), float(r0 + mids[:k].mean()))
    right = (float(c0 + cols[-1] + 1), float(r0 + mids[-k:].mean()))
    ci = len(cols) // 2
    top = (float(c0 + cols[ci]), float(r0 + tops[ci]))
    bot = (float(c0 + cols[ci]), float(r0 + bots[ci]))
    return (
        (float(c0 + x0), float(r0 + y0), float(c0 + x1), float(r0 + y1)),
        [left, top, right, bot],
        True,
    )


@dataclass
class Localized:
    left: EyeRegion
    right: EyeRegion
    mouth: MouthRegion
    brows: tuple[float | None, float | None]
    yaw: float
    evidence: float


def localize(rgb: FloatArray, box_px: tuple[int, int, int, int]) -> Localized:
    """Find eyes, brows and mouth inside a face box given in pixels (x0, y0, x1, y1)."""
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box_px)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, max(x1, x0 + 8)), min(H, max(y1, y0 + 8))
    crop = rgb[y0:y1, x0:x1]
    cues = face_cues(crop)
    h, w = cues.nonskin.shape
    mb, mlm, mvis = _find_mouth(cues)
    # Eyes are searched above the mouth so an open mouth is never mistaken for an eye.
    limit = min(0.62, mb[1] / h - 0.04) if mvis else 0.62
    limit = max(limit, 0.3)
    le = _find_eye(cues, int(0.06 * w), int(0.5 * w), limit)
    re = _find_eye(cues, int(0.5 * w), max(int(0.94 * w), int(0.5 * w) + 2), limit)

    def norm(p: Pt) -> Pt:
        return ((x0 + p[0]) / W, (y0 + p[1]) / H)

    def eye_region(e: _Eye) -> EyeRegion:
        ew = max(e.x1 - e.x0, 0.12 * w)
        pad = 0.3 * ew
        bx0, bx1 = e.x0 - pad, e.x1 + pad
        by0, by1 = e.cy - 0.55 * ew, e.cy + 0.55 * ew
        return EyeRegion(
            ((x0 + bx0) / W, (y0 + by0) / H, (bx1 - bx0) / W, (by1 - by0) / H),
            [norm(p) for p in e.landmarks],
            e.visible,
        )

    mx0, my0, mx1, my1 = mb
    mouth = MouthRegion(
        ((x0 + mx0) / W, (y0 + my0) / H, (mx1 - mx0) / W, (my1 - my0) / H),
        [norm(p) for p in mlm],
        mvis,
    )
    # Pose: offset of the facial features from the centre of the skin region.
    skin = cues.skin
    sx = float(np.nonzero(skin)[1].mean()) if skin.any() else w / 2
    feats = [(e.x0 + e.x1) / 2 for e in (le, re) if e.visible]
    if mvis:
        feats.append((mb[0] + mb[2]) / 2)
    fx = float(np.mean(feats)) if feats else sx
    yaw = float(np.clip((fx - sx) / (0.12 * w), -1.0, 1.0))
    if le.visible and re.visible:
        wl, wr = le.x1 - le.x0, re.x1 - re.x0
        cue = float(np.clip((wl - wr) / max(wl + wr, 1e-6) * 4.0, -1.0, 1.0))
        yaw = float(np.clip(0.6 * yaw + 0.4 * cue, -1.0, 1.0))
    if x0 <= 1 or x1 >= W - 1:
        # A face cut by the frame edge has a truncated skin centroid; pose is unknowable.
        yaw = 0.0
    evidence = 0.3 * le.visible + 0.3 * re.visible + 0.4 * mvis
    # Facial geometry: two eyes roughly level and apart, a mouth below and between them.
    if le.visible and re.visible:
        lx, rx = (le.x0 + le.x1) / 2, (re.x0 + re.x1) / 2
        sep = (rx - lx) / w
        level = abs(le.cy - re.cy) / h
        widths = ((le.x1 - le.x0) / w, (re.x1 - re.x0) / w)
        geo = float(sep >= 0.22) * float(sep <= 0.75) * float(level <= 0.12)
        geo *= float(all(0.08 <= v <= 0.42 for v in widths)) * float(max(le.cy, re.cy) <= 0.6 * h)
        if mvis:
            mx, my = (mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2
            geo *= float(abs(mx - (lx + rx) / 2) <= 0.22 * w) * float(
                my > max(le.cy, re.cy) + 0.12 * h
            )
        evidence *= 0.35 + 0.65 * geo
    brows = tuple(None if e.brow is None else (y0 + e.brow) / H for e in (le, re))
    return Localized(eye_region(le), eye_region(re), mouth, (brows[0], brows[1]), yaw, evidence)


# --------------------------------------------------------------------------- lightweight


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _nms(
    cands: list[tuple[tuple[float, float, float, float], float]], thr: float = 0.3
) -> list[tuple[tuple[float, float, float, float], float]]:
    keep: list[tuple[tuple[float, float, float, float], float]] = []
    for c in sorted(cands, key=lambda c: -c[1]):
        if all(_iou(c[0], k[0]) < thr for k in keep):
            keep.append(c)
    return keep


class LightweightFaceBackend:
    """Dependency-free multi-face detector (skin chroma + head model + feature evidence)."""

    name = "lightweight"
    version = FACES_VERSION

    def __init__(self, min_face: float = 0.035, min_evidence: float = 0.6) -> None:
        self.min_face = min_face  # minimum face width as a fraction of the long side
        self.min_evidence = min_evidence

    def candidates(self, rgb: FloatArray) -> list[tuple[tuple[float, float, float, float], float]]:
        """Head-shaped skin regions as (x0, y0, x1, y1) in pixels with a shape score."""
        H, W = rgb.shape[:2]
        s = min(1.0, PROXY_SIDE / max(H, W))
        sw, sh = max(16, round(W * s)), max(16, round(H * s))
        small = resize(rgb, (sw, sh)) if s < 1.0 else rgb
        ycc = rgb_to_ycbcr(small)
        mask = box_blur(skin_mask(ycc).astype(np.float32), 1) > 0.5
        labels = label_components(mask)
        min_w = self.min_face * max(sw, sh)
        out: list[tuple[tuple[float, float, float, float], float]] = []
        for lab, area, x0, y0, x1, y1 in component_stats(labels)[:24]:
            if area < 0.6 * min_w * min_w:
                break
            comp = labels[y0:y1, x0:x1] == lab
            rows = comp.any(axis=1)
            left = np.where(rows, comp.argmax(axis=1), 0)
            right = np.where(rows, comp.shape[1] - comp[:, ::-1].argmax(axis=1), 0)
            widths = (right - left) * rows
            top = int(np.argmax(rows))
            upper = widths[top : top + max(2, int(0.6 * len(widths)))]
            w_head = float(np.quantile(upper[upper > 0], 0.9)) if (upper > 0).any() else 0.0
            if w_head < min_w:
                continue
            # Skin-coloured (brown/blond) hair shares skin chroma but is much darker than
            # the face: drop pixels well below the face's own luma, then re-measure.
            yl = ycc[y0:y1, x0:x1, 0]
            core = comp[top + len(upper) // 3 : top + len(upper)]
            ref_y = (
                float(np.median(yl[top + len(upper) // 3 : top + len(upper)][core]))
                if core.any()
                else 0.0
            )
            comp = comp & (yl >= 0.7 * ref_y)
            rows = comp.any(axis=1)
            if not rows.any():
                continue
            left = np.where(rows, comp.argmax(axis=1), 0)
            right = np.where(rows, comp.shape[1] - comp[:, ::-1].argmax(axis=1), 0)
            widths = (right - left) * rows
            top = int(np.argmax(widths >= 0.25 * max(1, int(widths.max()))))
            upper = widths[top : top + max(2, int(0.6 * len(widths)))]
            w_head = float(np.quantile(upper[upper > 0], 0.9)) if (upper > 0).any() else 0.0
            if w_head < min_w:
                continue
            # Chin: below the widest row, the first row narrower than the neck threshold.
            widest = top + int(np.argmax(widths[top:]))
            below = np.nonzero(widths[widest:] < 0.7 * w_head)[0]
            chin = widest + int(below[0]) + int(0.12 * w_head) if below.size else len(widths)
            hh = int(min(chin - top, comp.shape[0] - top, round(1.5 * w_head)))
            if hh < 4:
                continue
            head = comp[top : top + hh]
            cols = np.nonzero(head.any(axis=0))[0]
            hx0, hx1 = int(cols[0]), int(cols[-1]) + 1
            bw, bh = hx1 - hx0, hh
            if bw < min_w or bh < 0.75 * bw or bh > 2.0 * bw:
                continue
            filled = float(head.sum()) / (np.pi / 4 * bw * bh)
            if filled < 0.42:
                continue
            shape = float(np.clip(filled / 0.8, 0.0, 1.0)) * float(
                np.exp(-((((bh / bw) - 1.3) / 0.45) ** 2))
            )
            box = ((x0 + hx0) / s, (y0 + top) / s, (x0 + hx1) / s, (y0 + top + hh) / s)
            out.append((box, shape))
        return out

    def detect(self, rgb: ByteArray) -> list[FaceDetection]:
        img = to_float(rgb)[..., :3]
        H, W = img.shape[:2]
        found: list[tuple[tuple[float, float, float, float], float]] = []
        locs: dict[tuple[float, float, float, float], Localized] = {}
        for box, shape in self.candidates(img):
            box = (max(0.0, box[0]), max(0.0, box[1]), min(float(W), box[2]), min(float(H), box[3]))
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                continue
            loc = localize(
                img, (int(box[0]), int(box[1]), int(np.ceil(box[2])), int(np.ceil(box[3])))
            )
            if loc.evidence < self.min_evidence:
                continue
            conf = float(0.35 * shape + 0.65 * loc.evidence)
            found.append((box, conf))
            locs[box] = loc
        faces = []
        for box, conf in _nms(found):
            loc = locs[box]
            faces.append(
                FaceDetection(
                    box=(box[0] / W, box[1] / H, (box[2] - box[0]) / W, (box[3] - box[1]) / H),
                    left_eye=loc.left,
                    right_eye=loc.right,
                    mouth=loc.mouth,
                    yaw=loc.yaw,
                    confidence=conf,
                    brows=loc.brows,
                    backend=self.name,
                )
            )
        return sorted(faces, key=lambda f: f.box[0])


# --------------------------------------------------------------------------- optional


def _require(module: str, extra: str) -> Any:
    if module == "mediapipe":
        from .models import quiet_native_logs

        quiet_native_logs()
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise FaceBackendUnavailable(
            f"this face backend needs {module}: pip install 'best-shot[{extra}]'"
        ) from exc


class OpenCVFaceBackend:
    """OpenCV Haar cascade (or YuNet, given an ONNX model path) plus pixel localisation."""

    name = "opencv"
    version = FACES_VERSION + "-cv1"

    def __init__(self, yunet_model: str | None = None, min_face: float = 0.04) -> None:
        self.cv2 = _require("cv2", "opencv")
        self.min_face = min_face
        self.yunet_model = yunet_model
        self._cascade_path = self.cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        # A CascadeClassifier keeps mutable scale data during detection, so sharing one
        # instance across analysis threads raises cv2.error or segfaults. Give each
        # thread its own classifier.
        self._local = threading.local()
        self._local.cascade = self.cv2.CascadeClassifier(self._cascade_path)

    @property
    def cascade(self) -> Any:
        cascade = getattr(self._local, "cascade", None)
        if cascade is None:
            cascade = self.cv2.CascadeClassifier(self._cascade_path)
            self._local.cascade = cascade
        return cascade

    def _boxes(self, rgb: ByteArray) -> list[tuple[float, float, float, float, float]]:
        cv2 = self.cv2
        h, w = rgb.shape[:2]
        if self.yunet_model:
            det = cv2.FaceDetectorYN.create(self.yunet_model, "", (w, h), 0.7)
            _, faces = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if faces is None:
                return []
            return [
                (float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces
            ]
        gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        side = int(self.min_face * max(h, w))
        rects = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(side, side)
        )
        return [(float(x), float(y), float(bw), float(bh), 0.9) for x, y, bw, bh in rects]

    def detect(self, rgb: ByteArray) -> list[FaceDetection]:
        img = to_float(rgb)[..., :3]
        H, W = img.shape[:2]
        out = []
        for x, y, bw, bh, conf in self._boxes(np.ascontiguousarray(rgb[..., :3])):
            # Haar boxes are square and start mid-forehead; extend to the chin.
            box = (x, y, x + bw, y + bh * 1.12)
            loc = localize(img, (int(box[0]), int(box[1]), int(box[2]), int(box[3])))
            out.append(
                FaceDetection(
                    box=(box[0] / W, box[1] / H, (box[2] - box[0]) / W, (box[3] - box[1]) / H),
                    left_eye=loc.left,
                    right_eye=loc.right,
                    mouth=loc.mouth,
                    yaw=loc.yaw,
                    confidence=conf,
                    brows=loc.brows,
                    backend=self.name,
                )
            )
        return sorted(out, key=lambda f: f.box[0])


# FaceMesh indices: six-point eye contours in EAR order, lip corners and mid-lips.
_MESH_LEFT_EYE = (33, 160, 158, 133, 153, 144)
_MESH_RIGHT_EYE = (362, 385, 387, 263, 373, 380)
_MESH_MOUTH = (61, 13, 291, 14)
_MESH_BROWS = (105, 334)


class MediaPipeFaceBackend:
    """MediaPipe FaceMesh: 468 landmarks, true eye contours for the Eye Aspect Ratio."""

    name = "mediapipe"
    version = FACES_VERSION + "-mp1"

    def __init__(self, max_faces: int = 12, min_confidence: float = 0.5) -> None:
        mp = _require("mediapipe", "mediapipe")
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=max_faces, refine_landmarks=True,
            min_detection_confidence=min_confidence,
        )  # fmt: skip

    def detect(self, rgb: ByteArray) -> list[FaceDetection]:
        res = self.mesh.process(np.ascontiguousarray(rgb[..., :3]))
        faces = []
        for fl in res.multi_face_landmarks or []:
            pts = np.array([(p.x, p.y) for p in fl.landmark], dtype=np.float64)
            faces.append(mesh_to_detection(pts, self.name))
        return sorted(faces, key=lambda f: f.box[0])


def _region(pts: NDArray[np.float64], pad: float) -> Box:
    x0, y0 = pts.min(axis=0)
    x1 = float(np.max(pts[:, 0]))
    w = x1 - x0
    return (float(x0 - pad * w), float(y0 - 0.5 * w), float(w * (1 + 2 * pad)), float(w))


def mesh_yaw(left_eye: NDArray[np.float64], right_eye: NDArray[np.float64]) -> float:
    """Head yaw in -1..1 from how foreshortened each eye is (image-left eye, image-right eye).

    On a round head with the eyes at +/-a from the face axis, turning by t gives an
    eye-width asymmetry (wl - wr) / (wl + wr) = tan(t) * tan(a). Solving for t and
    dividing by 90 degrees gives 0 frontal, 0.5 at three-quarter view and 1 in profile.
    Negative when the image-left eye is the far one.
    """
    wl = float(np.ptp(left_eye[:, 0]))
    wr = float(np.ptp(right_eye[:, 0]))
    asym = (wl - wr) / max(wl + wr, 1e-9)
    return float(np.arctan(asym / np.tan(MESH_EYE_ANGLE)) / (np.pi / 2))


def mesh_to_detection(
    pts: NDArray[np.float64],
    backend: str = "mediapipe",
    blendshapes: dict[str, float] | None = None,
    confidence: float = 1.0,
) -> FaceDetection:
    """Build a FaceDetection from (468+, 2) normalised FaceMesh landmarks."""
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    a = pts[list(_MESH_LEFT_EYE)]
    b = pts[list(_MESH_RIGHT_EYE)]
    # Image-left eye is whichever contour is further left.
    if a[:, 0].mean() > b[:, 0].mean():
        a, b = b, a
    m = pts[list(_MESH_MOUTH)]
    if m[0, 0] > m[2, 0]:
        m = m[[2, 1, 0, 3]]
    yaw = mesh_yaw(a, b)
    brow_l, brow_r = sorted((pts[_MESH_BROWS[0]], pts[_MESH_BROWS[1]]), key=lambda p: p[0])
    return FaceDetection(
        box=(float(x0), float(y0), float(x1 - x0), float(y1 - y0)),
        left_eye=EyeRegion(_region(a, 0.3), [(float(x), float(y)) for x, y in a]),
        right_eye=EyeRegion(_region(b, 0.3), [(float(x), float(y)) for x, y in b]),
        mouth=MouthRegion(_region(m, 0.15), [(float(x), float(y)) for x, y in m]),
        yaw=yaw,
        confidence=confidence,
        brows=(float(brow_l[1]), float(brow_r[1])),
        backend=backend,
        landmark_source="mesh",
        blendshapes=dict(blendshapes or {}),
    )


def crop_window(
    box: tuple[float, float, float, float], width: int, height: int, scale: float = 1.8
) -> tuple[int, int, int] | None:
    """Square window (x0, y0, side) in pixels around a face box, or None when the window
    does not overlap the image at all (the caller then keeps the detector's box)."""
    x, y, w, h = box
    side = max(1, round(scale * max(w, h)))
    x0 = round(x + w / 2 - side / 2)
    y0 = round(y + h / 2 - side / 2)
    if x0 >= width or y0 >= height or x0 + side <= 0 or y0 + side <= 0:
        return None
    return x0, y0, side


class LandmarkerFaceBackend:
    """YuNet finds every face (small and turned ones included); the MediaPipe Face
    Landmarker then reads 478 landmarks and 52 trained blendshapes (eyeBlink, jawOpen,
    mouthSmile, ...) from an upscaled crop of each face. Faces the landmarker cannot
    read fall back to YuNet's box with pixel localisation.
    """

    name = "landmarker"
    version = FACES_VERSION + "-lm2"
    CROP_SIDE = 256

    def __init__(self, min_confidence: float = 0.7, min_face_px: int = 12) -> None:
        from .models import model_path, quiet_native_logs

        quiet_native_logs()
        self.cv2 = _require("cv2", "detect")
        self.mp = _require("mediapipe", "detect")
        self.min_confidence = min_confidence
        self.min_face_px = min_face_px
        self._detector_path = str(model_path("face_detector"))
        self._landmarker_path = str(model_path("face_landmarker"))
        # Task objects are not thread-safe and are costly to build: borrow them from
        # process-wide pools so repeated runs reuse them instead of leaking new ones.
        self._landmarkers = shared_pool(
            "landmarker:" + self._landmarker_path, self._new_landmarker, lambda lm: lm.close()
        )
        self._yunets = shared_pool(
            "yunet:" + self._detector_path,
            lambda: self.cv2.FaceDetectorYN.create(
                self._detector_path, "", (320, 320), self.min_confidence
            ),
        )

    def _new_landmarker(self) -> Any:
        vision = self.mp.tasks.vision
        opts = vision.FaceLandmarkerOptions(
            base_options=self.mp.tasks.BaseOptions(model_asset_path=self._landmarker_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_face_blendshapes=True,
        )
        return vision.FaceLandmarker.create_from_options(opts)

    def _read_crop(
        self, rgb: ByteArray, box: tuple[float, float, float, float]
    ) -> tuple[NDArray[np.float64], dict[str, float]] | None:
        H, W = rgb.shape[:2]
        win = crop_window(box, W, H)
        if win is None:
            return None
        x0, y0, side_px = win
        x1, y1 = x0 + side_px, y0 + side_px
        pad = ((max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W)), (0, 0))
        crop = np.pad(rgb[max(0, y0) : min(H, y1), max(0, x0) : min(W, x1), :3], pad, mode="edge")
        if crop.size == 0:
            return None
        crop = self.cv2.resize(np.ascontiguousarray(crop), (self.CROP_SIDE, self.CROP_SIDE))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop)
        with self._landmarkers.borrow() as landmarker:
            res = landmarker.detect(img)
        if not res.face_landmarks:
            return None
        pts = np.array([(p.x, p.y) for p in res.face_landmarks[0]], dtype=np.float64)
        # Crop-normalised -> image-normalised.
        span = x1 - x0
        pts[:, 0] = (x0 + pts[:, 0] * span) / W
        pts[:, 1] = (y0 + pts[:, 1] * span) / H
        shapes = {c.category_name: float(c.score) for c in (res.face_blendshapes or [[]])[0]}
        return pts, shapes

    def detect(self, rgb: ByteArray) -> list[FaceDetection]:
        rgb = np.ascontiguousarray(rgb[..., :3])
        H, W = rgb.shape[:2]
        with self._yunets.borrow() as det:
            det.setInputSize((W, H))
            _, raw = det.detect(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        out: list[FaceDetection] = []
        img: FloatArray | None = None
        for f in [] if raw is None else raw:
            x, y, w, h, conf = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
            if min(w, h) < self.min_face_px:
                continue
            read = self._read_crop(rgb, (x, y, w, h))
            if read is not None:
                face = mesh_to_detection(read[0], self.name, read[1], conf)
                # Report YuNet's box: it is the same whether or not the landmarker read the
                # face, so face size (used to pick the set category) stays stable.
                face.box = (x / W, y / H, w / W, h / H)
                out.append(face)
                continue
            if img is None:
                img = to_float(rgb)
            box = (x, y, x + w, y + h)
            loc = localize(img, (int(box[0]), int(box[1]), int(box[2]), int(box[3])))
            out.append(
                FaceDetection(
                    box=(x / W, y / H, w / W, h / H), left_eye=loc.left, right_eye=loc.right,
                    mouth=loc.mouth, yaw=loc.yaw, confidence=conf, brows=loc.brows,
                    backend=self.name,
                )
            )  # fmt: skip
        return sorted(out, key=lambda f: f.box[0])


_BACKENDS = {"lightweight": LightweightFaceBackend, "opencv": OpenCVFaceBackend, "mediapipe": MediaPipeFaceBackend, "landmarker": LandmarkerFaceBackend}  # fmt: skip


def get_face_backend(name: str = "lightweight", **kwargs: Any) -> FaceBackend:
    if name not in _BACKENDS:
        raise ValueError(f"unknown face backend {name!r}; choose from {sorted(_BACKENDS)}")
    backend: FaceBackend = _BACKENDS[name](**kwargs)
    return backend


DETECT_HINT = (
    "using the built-in face heuristic; for trained face and animal detection run: "
    "pip install 'best-shot[detect]'"
)


def resolve_face_backend(name: str = "auto") -> tuple[FaceBackend, str | None]:
    """Build a backend. "auto" prefers the trained detector (the detect extra) and falls
    back to the NumPy heuristic, returning a one-line hint when it does."""
    if name != "auto":
        return get_face_backend(name), None
    from .models import ModelUnavailable

    try:
        return get_face_backend("landmarker"), None
    except FaceBackendUnavailable:
        return get_face_backend("lightweight"), DETECT_HINT
    except ModelUnavailable as exc:
        return get_face_backend("lightweight"), f"using the built-in face heuristic ({exc})"


def available_face_backends() -> dict[str, bool]:
    found = {"lightweight": True}
    for name, module in (
        ("opencv", "cv2"),
        ("mediapipe", "mediapipe"),
    ):
        try:
            importlib.import_module(module)
            found[name] = True
        except ImportError:
            found[name] = False
    found["landmarker"] = found["opencv"] and found["mediapipe"]
    return found
