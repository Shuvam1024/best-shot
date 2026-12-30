"""Objective checks that need a region or a line, not just global statistics.

* **Horizon tilt**: the angle of the dominant near-horizontal edge, and how much of the
  frame's strong edges agree with it. A sea, ridge or skyline tilted by a degree or two
  is the most common fixable flaw in scene sets.
* **Region sharpness**: focus measured inside the subject box (the faces or the main
  animal) instead of over the most salient tiles.
* **Edge cut**: the subject box runs into the frame edge.
* **JPEG quality**: estimated from the file's quantisation tables, so a heavily
  recompressed copy (a messaging-app forward, a screenshot of a screenshot) is caught
  exactly, without guessing from pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .imageops import FloatArray

Box = tuple[float, float, float, float]

HORIZON_RANGE = 12.0  # degrees either side of level that count as a horizon candidate
HORIZON_WINDOW = 2.0  # degrees around the dominant line that belong to it
HORIZON_MAX_SIDE = 384
EDGE_MARGIN = 0.01  # box within this fraction of the frame edge touches it


def _box(a: FloatArray, r: int) -> FloatArray:
    """Mean filter of radius r (edge-padded), via summed-area tables."""
    p = np.pad(a, r + 1, mode="edge").astype(np.float64)
    c = p.cumsum(0).cumsum(1)
    k = 2 * r + 1
    out = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    mean: FloatArray = (out[: a.shape[0], : a.shape[1]] / (k * k)).astype(np.float32)
    return mean


def horizon_tilt(gray: FloatArray) -> tuple[float, float]:
    """(tilt in degrees, positive when the line rises to the right; strength 0-1).

    Edges are read with a structure tensor (gradients averaged over a small window), which
    gives a clean orientation on stair-stepped and noisy edges. Strength is the share of the
    frame's edge energy within two degrees of the detected line: near 0 for texture,
    0.3+ for a clear horizon.
    """
    g = np.asarray(gray, dtype=np.float32)
    step = max(1, int(np.ceil(max(g.shape) / HORIZON_MAX_SIDE)))
    if step > 1:  # block mean, not striding: striding aliases edges into stair-steps
        h, w = (g.shape[0] // step) * step, (g.shape[1] // step) * step
        g = g[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3))
    if min(g.shape) < 16:
        return 0.0, 0.0
    g = _box(_box(g, 1), 1)
    grads: list[FloatArray] = list(np.gradient(g))
    gy, gx = grads[0], grads[1]
    jxx, jyy, jxy = _box(gx * gx, 5), _box(gy * gy, 5), _box(gx * gy, 5)
    energy: FloatArray = np.sqrt(
        (jxx - jyy) ** 2 + 4 * jxy**2
    )  # anisotropic part: edges, not noise
    peak_e = float(np.max(energy))
    if peak_e <= 1e-8:
        return 0.0, 0.0
    strong = energy > 0.1 * peak_e
    total = float(energy[strong].sum())
    # Gradient orientation; a level line has a vertical gradient (90 degrees). Image y points
    # down, so a line rising to the right has its gradient turned clockwise on screen.
    theta = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))
    line = -(((theta - 90.0) + 90.0) % 180.0 - 90.0)
    sel = strong & (np.abs(line) <= HORIZON_RANGE)
    if not sel.any():
        return 0.0, 0.0
    a, w = line[sel], energy[sel]
    # Coarse peak (2-degree bins) to pick the dominant line, then a weighted median of the
    # edges near it: robust to a second, weaker line and to stair-stepping.
    bins = np.arange(-HORIZON_RANGE, HORIZON_RANGE + 2.0, 2.0)
    hist, edges = np.histogram(a, bins=bins, weights=w)
    peak = float(edges[int(np.argmax(hist))] + 1.0)
    tilt = peak
    for _ in range(4):  # re-centre the window on the median until it settles
        near = np.abs(a - tilt) <= HORIZON_WINDOW
        if not near.any():
            break
        order = np.argsort(a[near])
        cum = np.cumsum(w[near][order])
        tilt = float(a[near][order][int(np.searchsorted(cum, cum[-1] / 2))])
    strength = float(w[np.abs(a - tilt) <= HORIZON_WINDOW].sum() / total)
    return tilt, strength


def region_sharpness(focus_map: FloatArray, box: Box | None) -> float:
    """75th-percentile focus of the focus-map tiles under box (-1 when there is no box)."""
    if box is None or focus_map.size == 0:
        return -1.0
    gh, gw = focus_map.shape
    x, y, w, h = box
    c0, c1 = int(np.floor(max(0.0, x) * gw)), int(np.ceil(min(1.0, x + w) * gw))
    r0, r1 = int(np.floor(max(0.0, y) * gh)), int(np.ceil(min(1.0, y + h) * gh))
    tiles = focus_map[r0 : max(r1, r0 + 1), c0 : max(c1, c0 + 1)]
    return float(np.quantile(tiles, 0.75)) if tiles.size else -1.0


def edge_cut(box: Box | None, margin: float = EDGE_MARGIN) -> bool:
    """True when the box runs into the left, right or top edge without filling that axis.

    The bottom edge is left out: bodies and animals standing in the frame routinely run
    off the bottom without the shot being cut badly.
    """
    if box is None:
        return False
    x, y, w, h = box
    side = (x <= margin or x + w >= 1.0 - margin) and w < 0.85
    top = y <= margin and h < 0.85
    return bool(side or top)


# The IJG standard luminance table (quality 50).
_STD_LUMA = np.array(
    [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
     14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99],
    dtype=np.float64,
)  # fmt: skip


def jpeg_quality(path: Path) -> float:
    """Estimated IJG quality (1-100) of a JPEG file, or -1 when it isn't one.

    Reads only the header. The luminance quantisation table is compared with the standard
    table; values are sorted on both sides, so the zigzag order of the table doesn't matter.
    """
    try:
        with Image.open(path) as im:
            tables = getattr(im, "quantization", None)
            if im.format != "JPEG" or not tables or 0 not in tables:
                return -1.0
            q = np.sort(np.asarray(tables[0], dtype=np.float64)[:64])
    except (OSError, ValueError):
        return -1.0
    scale = float(np.mean(q / np.sort(_STD_LUMA)) * 100.0)
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return float(np.clip(quality, 1.0, 100.0))
