"""Bokeh-aware focus physics and technical image quality.

The central idea: judge focus where the subject is, not over the whole frame. A local,
multi-scale, noise-corrected focus map is combined with a subject map that is built
without looking at sharpness (spectral-residual saliency, colour distinctiveness and a
centre prior). Keeping the two independent is what makes back-focus detectable.

All features are stored in one ordered vector (FEATURE_NAMES). Scores are a pure
function of that vector, so re-scoring a cached shoot with new weights never decodes an
image again.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .imageops import (
    ByteArray,
    FloatArray,
    box_blur,
    gaussian_blur,
    grid_for,
    laplacian,
    luma,
    noise_sigma,
    resize,
    sobel,
    tile_mean,
    tile_view,
    to_float,
)

QUALITY_VERSION = "q2"
GRID_CELLS = 24
# Logistic calibration of subject sharpness: ~0.9 for tack-sharp, ~0.3 for 2 px defocus.
SHARP_CENTER = 0.65
SHARP_SCALE = 0.07

FEATURE_NAMES: tuple[str, ...] = (
    # focus
    "subject_sharpness",
    "background_sharpness",
    "focus_peak",
    "subject_isolation",
    "bokeh_fraction",
    "motion_anisotropy",
    "motion_blur",
    "motion_angle",
    "spectral_anisotropy",
    "grad_e0",
    "grad_e45",
    "grad_e90",
    "grad_e135",
    "naive_laplacian",
    "noise_sigma",
    # exposure
    "mean_luma",
    "highlight_clip",
    "shadow_crush",
    "dynamic_range",
    "zone_entropy",
    "rms_contrast",
    "micro_contrast",
    # composition
    "thirds_alignment",
    "visual_balance",
    "subject_area",
    "background_clutter",
    # colour
    "colorfulness",
    "color_harmony",
    "saturation",
    "warmth",
)

SCORE_NAMES = ("sharpness", "exposure", "composition", "color", "technical")
DEFAULT_WEIGHTS: Mapping[str, float] = {
    "sharpness": 0.40,
    "exposure": 0.25,
    "composition": 0.20,
    "color": 0.15,
}


@dataclass
class QualityReport:
    features: dict[str, float]
    focus_map: FloatArray = field(repr=False)
    saliency: FloatArray = field(repr=False)
    scores: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scores:
            self.scores = score_features(self.features)

    def vector(self) -> FloatArray:
        return features_to_vector(self.features)


def features_to_vector(features: Mapping[str, float]) -> FloatArray:
    return np.array([features[n] for n in FEATURE_NAMES], dtype=np.float32)


def vector_to_features(vec: FloatArray) -> dict[str, float]:
    if vec.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"expected {len(FEATURE_NAMES)} features, got shape {vec.shape}")
    return {n: float(v) for n, v in zip(FEATURE_NAMES, vec, strict=True)}


# --------------------------------------------------------------------------- focus map


def _downsample2(img: FloatArray) -> FloatArray:
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    v = img[:h, :w]
    out: FloatArray = (
        0.25 * (v[0::2, 0::2] + v[1::2, 0::2] + v[0::2, 1::2] + v[1::2, 1::2])
    ).astype(np.float32)
    return out


def _hf_ratio(gray: FloatArray, grid: tuple[int, int]) -> FloatArray:
    """Share of each tile's AC spectral power above 1/4 of Nyquist (contrast invariant)."""
    tiles = tile_view(gray, grid)
    th, tw = tiles.shape[2:]
    win = np.outer(np.hanning(th), np.hanning(tw)).astype(np.float32)
    t = tiles - tiles.mean(axis=(2, 3), keepdims=True)
    power = np.abs(np.fft.rfft2(t * win, axes=(2, 3))) ** 2
    fy = np.abs(np.fft.fftfreq(th))[:, None]
    fx = np.fft.rfftfreq(tw)[None, :]
    radius = np.sqrt(fy**2 + fx**2)
    high = power[..., radius > 0.125].sum(axis=-1)
    total = power[..., radius > 0].sum(axis=-1) + 1e-12
    out: FloatArray = (high / total).astype(np.float32)
    return out


def focus_map(gray: FloatArray, cells: int = GRID_CELLS) -> tuple[FloatArray, float]:
    fmap, sigma, _ = _focus(gray, cells)
    return fmap, sigma


def _focus(gray: FloatArray, cells: int) -> tuple[FloatArray, float, dict[str, FloatArray]]:
    """Tile focus map in [0, 1] and the estimated noise sigma.

    Fuses three cues per tile: noise-corrected Sobel energy (tenengrad), a scale ratio
    that compares gradient energy at full and half resolution (crisp edges keep their
    energy when downsampled by 2, blurred ones gain ~4x per-pixel slope), and the
    high-frequency spectral ratio.
    """
    h, w = gray.shape
    grid = grid_for(h, w, cells)
    sigma = noise_sigma(gray)
    gx, gy = sobel(gray)
    gxx, gyy, gxy = gx * gx, gy * gy, gx * gy
    jxx, jyy, jxy = tile_mean(gxx, grid), tile_mean(gyy, grid), tile_mean(gxy, grid)
    ten = jxx + jyy
    lap = tile_mean(np.abs(laplacian(gray)), grid)
    g2 = _downsample2(gray)
    gx2, gy2 = sobel(g2)
    ten2 = tile_mean(gx2 * gx2 + gy2 * gy2, grid)

    ten_noise = 0.375 * sigma * sigma
    sig = np.maximum(ten - 1.5 * ten_noise, 0.0)
    sig2 = np.maximum(ten2 - 0.5 * ten_noise, 0.0)
    conf = sig / (sig + 6.0 * ten_noise + 2e-5)
    crisp = np.clip(np.log2(4.0 * sig / (sig2 + 1e-9) + 1e-9), 0.0, 2.0) / 2.0
    lap_sig = np.maximum(lap - 3.6 * sigma, 0.0)
    energy = np.clip((np.log10(sig + 1e-9) + 4.5) / 3.0, 0.0, 1.0)
    detail = np.clip((np.log10(lap_sig + 1e-9) + 2.6) / 1.8, 0.0, 1.0)
    hf = np.clip(_hf_ratio(gray, grid) / 0.35, 0.0, 1.0)
    fmap = conf * (0.40 * crisp + 0.20 * hf + 0.20 * energy + 0.20 * detail)
    tensor = {"jxx": jxx, "jyy": jyy, "jxy": jxy, "mag": np.sqrt(gxx + gyy)}
    return fmap.astype(np.float32), sigma, tensor


# --------------------------------------------------------------------------- saliency


def spectral_residual(gray: FloatArray, size: int = 64) -> FloatArray:
    """Hou & Zhang (2007) saliency on a size x size thumbnail, normalised to [0, 1]."""
    small = resize(gray, (size, size)).astype(np.float64)
    spec = np.fft.fft2(small)
    log_amp = np.log(np.abs(spec) + 1e-9)
    phase = np.angle(spec)
    residual = log_amp - box_blur(log_amp.astype(np.float32), 1).astype(np.float64)
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = gaussian_blur(sal.astype(np.float32), 2.5)
    sal -= float(np.min(sal))
    out: FloatArray = (sal / max(float(np.max(sal)), 1e-12)).astype(np.float32)
    return out


def subject_map(rgb: FloatArray, gray: FloatArray, grid: tuple[int, int]) -> FloatArray:
    """Where the subject probably is, at tile resolution, summing to 1. Ignores focus."""
    gh, gw = grid
    sr = resize(spectral_residual(gray), (gw, gh))
    small = resize(rgb, (gw * 4, gh * 4))
    tiles = small.reshape(gh, 4, gw, 4, 3).mean(axis=(1, 3))
    mean = tiles.reshape(-1, 3).mean(axis=0)
    dist = np.sqrt(((tiles - mean) ** 2).sum(axis=-1))
    dist = gaussian_blur(dist.astype(np.float32), 0.8)
    dist = dist / max(float(np.max(dist)), 1e-9)
    yy, xx = np.mgrid[0:gh, 0:gw]
    cy, cx = (gh - 1) / 2, (gw - 1) / 2
    center = np.exp(-(((yy - cy) / (0.55 * gh)) ** 2 + ((xx - cx) / (0.55 * gw)) ** 2))
    sal = (0.45 * sr + 0.55 * dist) * (0.35 + 0.65 * center)
    sal = np.clip(sal - np.quantile(sal, 0.5), 0.0, None) ** 1.5
    total = float(sal.sum())
    if total <= 1e-12:
        sal = center.astype(np.float32)
        total = float(sal.sum())
    out: FloatArray = (sal / total).astype(np.float32)
    return out


def _weighted_quantile(values: FloatArray, weights: FloatArray, q: float) -> float:
    v, w = values.ravel(), weights.ravel()
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    if cw[-1] <= 0:
        return float(np.quantile(v, q))
    return float(v[order][np.searchsorted(cw, q * cw[-1])].item()) if cw.size else 0.0


# --------------------------------------------------------------------------- motion blur

_ANGLE_BINS = 12


def directional_spectrum(gray: FloatArray, max_side: int = 384) -> tuple[FloatArray, FloatArray]:
    """Per-orientation high/mid spectral energy ratio of a (centre-cropped) region.

    Returns (ratio per bin, bin centre angles in degrees, image convention y-up). A
    linear motion PSF multiplies the spectrum by sinc^2 along the blur direction only,
    so the high-to-mid band ratio collapses in that orientation while staying put in
    the others. Using a band *ratio* per orientation cancels the anisotropy of the
    content itself (a scene full of vertical edges has more horizontal-frequency
    energy at every band, not just the high one).
    """
    h, w = gray.shape
    if h > max_side:
        y0 = (h - max_side) // 2
        gray = gray[y0 : y0 + max_side]
    if w > max_side:
        x0 = (w - max_side) // 2
        gray = gray[:, x0 : x0 + max_side]
    h, w = gray.shape
    g = gray - float(gray.mean())
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    power = np.abs(np.fft.rfft2(g * win)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(fy**2 + fx**2)
    # Frequency-vector orientation in [0, 180) with y pointing up.
    phi = (np.degrees(np.arctan2(fy, fx)) * -1.0) % 180.0
    bins = np.minimum((phi / (180.0 / _ANGLE_BINS)).astype(np.int64), _ANGLE_BINS - 1)
    mid = (radius >= 0.02) & (radius < 0.06)
    high = (radius >= 0.12) & (radius < 0.32)
    top = radius >= 0.42
    floor = float(np.median(power[top])) if top.any() else 0.0
    ratio = np.zeros(_ANGLE_BINS, dtype=np.float32)
    for b in range(_ANGLE_BINS):
        sel = bins == b
        pm = float(power[sel & mid].mean()) if (sel & mid).any() else 0.0
        ph = float(power[sel & high].mean()) if (sel & high).any() else 0.0
        ratio[b] = max(ph - floor, 0.0) / (pm + 1e-12)
    centres = ((np.arange(_ANGLE_BINS) + 0.5) * (180.0 / _ANGLE_BINS)).astype(np.float32)
    return ratio, centres


def motion_blur_estimate(gray: FloatArray) -> tuple[float, float]:
    """(spectral anisotropy in [0, 1], blur direction in degrees) for a region."""
    if min(gray.shape) < 32:
        return 0.0, 0.0
    ratio, centres = directional_spectrum(gray)
    # Circular 3-tap smoothing across neighbouring orientations.
    sm = (np.roll(ratio, 1) + 2 * ratio + np.roll(ratio, -1)) / 4.0
    hi = float(np.max(sm))
    if hi <= 1e-12:
        return 0.0, 0.0
    lo_i = int(np.argmin(sm))
    aniso = 1.0 - float(sm[lo_i]) / hi
    return float(np.clip(aniso, 0.0, 1.0)), float(centres[lo_i])


def directional_energy(gray: FloatArray, sigma: float = 0.0) -> FloatArray:
    """Noise-corrected mean squared derivative along 0, 45, 90 and 135 degrees (y up).

    Linear motion blur along a direction removes most of the derivative energy along
    that direction and little across it. Comparing these four numbers between frames of
    the same burst (same content, see `burst_motion`) isolates blur from the scene's own
    edge orientations.
    """
    if min(gray.shape) < 4:
        return np.zeros(4, dtype=np.float32)
    d0 = gray[:, 1:] - gray[:, :-1]
    d90 = gray[1:, :] - gray[:-1, :]
    d45 = (gray[:-1, 1:] - gray[1:, :-1]) / np.sqrt(2.0)
    d135 = (gray[1:, 1:] - gray[:-1, :-1]) / np.sqrt(2.0)
    noise = 2.0 * sigma * sigma
    e = [max(float(np.mean(d * d)) - noise, 1e-9) for d in (d0, d45, d90, d135)]
    return np.array(e, dtype=np.float32)


def burst_motion(energy: FloatArray, reference: FloatArray) -> tuple[float, float]:
    """Directional blur of one frame relative to a burst reference (median energies).

    Returns (motion score in [0, 1], blur direction in degrees). Isotropic defocus lowers
    all four ratios together and scores ~0; motion blur lowers one direction only.
    """
    ratio = np.asarray(energy, dtype=np.float64) / np.maximum(
        np.asarray(reference, dtype=np.float64), 1e-12
    )
    hi = float(ratio.max())
    if hi <= 0:
        return 0.0, 0.0
    i = int(np.argmin(ratio))
    aniso = 1.0 - float(ratio[i]) / hi
    return float(np.clip((aniso - 0.3) / 0.35, 0.0, 1.0)), float((0, 45, 90, 135)[i])


def single_frame_motion(f: Mapping[str, float]) -> float:
    """Absolute (no burst reference) motion-blur score from structure-tensor coherence.

    Used for singles and tiny bursts; with three or more frames the burst-relative
    directional-energy score (`burst_motion`) is far more reliable because it cancels
    the scene's own edge orientations.
    """
    return float(np.clip((f["motion_anisotropy"] - 0.35) / 0.25, 0.0, 1.0))


def subject_region(smap: FloatArray, shape: tuple[int, int]) -> tuple[slice, slice]:
    """Pixel bounding box of the tiles holding the top 30 % of subject mass."""
    gh, gw = smap.shape
    h, w = shape
    thr = np.quantile(smap, 0.7)
    ys, xs = np.nonzero(smap >= thr)
    if ys.size == 0:
        return slice(0, h), slice(0, w)
    th, tw = h / gh, w / gw
    y0, y1 = int(int(np.min(ys)) * th), int((int(np.max(ys)) + 1) * th)
    x0, x1 = int(int(np.min(xs)) * tw), int((int(np.max(xs)) + 1) * tw)
    # Keep at least a 128 px window so the spectrum has resolution.
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    hh, hw = max(64, (y1 - y0) // 2), max(64, (x1 - x0) // 2)
    return slice(max(0, cy - hh), min(h, cy + hh)), slice(max(0, cx - hw), min(w, cx + hw))


# --------------------------------------------------------------------------- composition


def face_composition(
    faces: list[tuple[tuple[float, float, float, float], float]],
) -> tuple[float, bool]:
    """Rule-of-thirds score anchored on people.

    `faces` holds (normalised face box, normalised eye-line y) per person. Scores the
    eye line against the upper third, the group's horizontal placement (centre or a
    vertical third), headroom above the highest head, and penalises faces cut by the
    frame edge. Returns (score in [0, 1], any_face_cropped).
    """
    if not faces:
        return 0.0, False
    areas = np.array([b[2] * b[3] for b, _ in faces])
    wts = areas / max(float(areas.sum()), 1e-12)
    eye_y = float(sum(w * e for w, (_, e) in zip(wts, faces, strict=True)))
    gx = float(sum(w * (b[0] + b[2] / 2) for w, (b, _) in zip(wts, faces, strict=True)))
    vertical = float(np.exp(-(((eye_y - 1 / 3) / 0.08) ** 2)))
    centre = float(np.exp(-(((gx - 0.5) / 0.08) ** 2)))
    third = float(np.exp(-((min(abs(gx - 1 / 3), abs(gx - 2 / 3)) / 0.06) ** 2)))
    horizontal = max(centre, third)
    # Hair and forehead sit ~25 % of a face height above the detected box.
    head_top = min(b[1] - 0.25 * b[3] for b, _ in faces)
    if head_top < 0.03:
        headroom = float(np.exp(-(((0.03 - head_top) / 0.04) ** 2)))
    elif head_top > 0.30:
        headroom = float(np.exp(-(((head_top - 0.30) / 0.10) ** 2)))
    else:
        headroom = 1.0
    cropped = any(
        b[0] < 0.004 or b[0] + b[2] > 0.996 or b[1] < 0.004 or b[1] + b[3] > 0.996 for b, _ in faces
    )
    score = 0.4 * vertical + 0.3 * horizontal + 0.3 * headroom
    if cropped:
        score *= 0.55
    return float(np.clip(score, 0.0, 1.0)), cropped


# --------------------------------------------------------------------------- analysis


def analyze(rgb_in: ByteArray | FloatArray, cells: int = GRID_CELLS) -> QualityReport:
    """Compute every technical feature for one RGB image."""
    rgb = to_float(rgb_in)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=-1)
    rgb = rgb[..., :3]
    gray = luma(rgb)
    h, w = gray.shape
    if min(h, w) < 32:
        raise ValueError(f"image too small for analysis: {w}x{h}")
    grid = grid_for(h, w, cells)
    fmap, sigma, tensor = _focus(gray, cells)
    smap = subject_map(rgb, gray, grid)

    # ---- focus features
    subj = _weighted_quantile(fmap, smap, 0.85)
    bg_w = (smap < np.quantile(smap, 0.6)).astype(np.float32)
    background = float(np.median(fmap[bg_w > 0])) if bg_w.any() else 0.0
    peak = float(np.quantile(fmap, 0.98))
    bokeh = float((fmap < 0.35 * max(peak, 1e-6)).mean())
    jxx = float((smap * tensor["jxx"]).sum())
    jyy = float((smap * tensor["jyy"]).sum())
    jxy = float((smap * tensor["jxy"]).sum())
    trace = jxx + jyy
    disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    anisotropy = float(disc / trace) if trace > 1e-12 else 0.0
    naive = float(np.log10(np.var(laplacian(gray)) + 1e-9))
    ry, rx = subject_region(smap, (h, w))
    spectral, angle = motion_blur_estimate(gray[ry, rx])
    genergy = directional_energy(gray, sigma)

    # ---- exposure
    rgb8 = rgb * 255.0
    clip_hi = float((rgb8.max(axis=-1) >= 250.0).mean())
    crush = float((gray <= 5.0 / 255.0).mean())
    lo, hi = np.quantile(gray, [0.005, 0.995])
    zones = (
        np.bincount(np.clip((gray * 11).astype(np.int64), 0, 10).ravel(), minlength=11) / gray.size
    )
    nz = zones[zones > 0]
    zone_entropy = float(-(nz * np.log(nz)).sum() / np.log(11))
    mu = box_blur(gray, 4)
    local_var = np.maximum(box_blur(gray * gray, 4) - mu * mu, 0.0)
    micro = float(np.sqrt(local_var).mean())

    # ---- composition
    gh, gw = grid
    yy, xx = np.mgrid[0:gh, 0:gw]
    cx = float(((xx + 0.5) / gw * smap).sum())
    cy = float(((yy + 0.5) / gh * smap).sum())
    # On a third line (either axis) scores 1; a centred, symmetric subject scores up to 0.8.
    dx = min(abs(cx - 1 / 3), abs(cx - 2 / 3))
    dy = min(abs(cy - 1 / 3), abs(cy - 2 / 3))
    d_c = float(np.hypot(cx - 0.5, cy - 0.5))
    on_line = max(float(np.exp(-((dx / 0.07) ** 2))), float(np.exp(-((dy / 0.07) ** 2))))
    thirds = max(on_line, 0.8 * float(np.exp(-((d_c / 0.10) ** 2))))
    balance = 1.0 - min(1.0, 2.0 * abs(cx - 0.5) * abs(cy - 0.5) * 4.0)
    area = float((smap > (1.0 / smap.size)).mean())
    th, tw_ = h // gh, w // gw
    mag_tiles = tensor["mag"][: th * gh, : tw_ * gw].reshape(gh, th, gw, tw_).swapaxes(1, 2)
    mag_bg = mag_tiles[bg_w > 0][:, ::2, ::2].ravel()
    if mag_bg.size:
        hist = np.histogram(np.clip(mag_bg, 0, 0.5), bins=16, range=(0, 0.5))[0].astype(np.float64)
        p = hist / max(hist.sum(), 1.0)
        p = p[p > 0]
        clutter = float(-(p * np.log(p)).sum() / np.log(16))
    else:
        clutter = 0.0

    # ---- colour (statistics are stable at half resolution)
    rgb = rgb[::2, ::2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    hue = _hue(rgb, mx, mn)
    sel = (sat > 0.2) & (mx > 0.15) & (mx < 0.97)
    if sel.sum() > 25:
        theta = hue[sel] * 2 * np.pi
        r1 = float(np.hypot(np.cos(theta).mean(), np.sin(theta).mean()))
        r2 = float(np.hypot(np.cos(2 * theta).mean(), np.sin(2 * theta).mean()))
        harmony = max(r1, 0.9 * r2)
    else:
        harmony = 0.5
    warmth = float(r.mean() - b.mean())

    features = {
        "subject_sharpness": subj,
        "background_sharpness": background,
        "focus_peak": peak,
        "subject_isolation": subj - background,
        "bokeh_fraction": bokeh,
        "motion_anisotropy": anisotropy,
        "motion_blur": single_frame_motion({"motion_anisotropy": anisotropy}),
        "motion_angle": angle,
        "spectral_anisotropy": spectral,
        "grad_e0": float(genergy[0]),
        "grad_e45": float(genergy[1]),
        "grad_e90": float(genergy[2]),
        "grad_e135": float(genergy[3]),
        "naive_laplacian": naive,
        "noise_sigma": sigma,
        "mean_luma": float(gray.mean()),
        "highlight_clip": clip_hi,
        "shadow_crush": crush,
        "dynamic_range": float(hi - lo),
        "zone_entropy": zone_entropy,
        "rms_contrast": float(gray.std()),
        "micro_contrast": micro,
        "thirds_alignment": thirds,
        "visual_balance": balance,
        "subject_area": area,
        "background_clutter": clutter,
        "colorfulness": colorful,
        "color_harmony": harmony,
        "saturation": float(sat.mean()),
        "warmth": warmth,
    }
    return QualityReport(features=features, focus_map=fmap, saliency=smap)


def _hue(rgb: FloatArray, mx: FloatArray, mn: FloatArray) -> FloatArray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4))
    out: FloatArray = (h / 6.0).astype(np.float32)
    return out


# --------------------------------------------------------------------------- scoring


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def score_features(
    f: Mapping[str, float], weights: Mapping[str, float] | None = None, motion: float | None = None
) -> dict[str, float]:
    """Map raw features to 0-1 sub-scores and a weighted technical score.

    `motion` overrides the single-frame motion estimate (the selector passes the
    burst-relative score).
    """
    wts = dict(DEFAULT_WEIGHTS if weights is None else weights)
    motion_pen = single_frame_motion(f) if motion is None else float(motion)
    sharp = _sigmoid((f["subject_sharpness"] - SHARP_CENTER) / SHARP_SCALE) * (
        1.0 - 0.6 * motion_pen
    )

    expo = (
        np.clip(f["dynamic_range"] / 0.6, 0.0, 1.0) ** 0.75
        * np.exp(-12.0 * max(0.0, f["highlight_clip"] - 0.005))
        * np.exp(-8.0 * max(0.0, f["shadow_crush"] - 0.01))
        * np.exp(-(((f["mean_luma"] - 0.46) / 0.30) ** 2))
    )
    comp = (
        0.55 * f["thirds_alignment"]
        + 0.20 * f["visual_balance"]
        + 0.25 * (1.0 - f["background_clutter"])
    )
    color = 0.5 * f["color_harmony"] + 0.5 * float(np.clip(f["colorfulness"] / 0.25, 0.0, 1.0))
    scores = {
        "sharpness": float(sharp),
        "exposure": float(expo),
        "composition": float(np.clip(comp, 0.0, 1.0)),
        "color": float(np.clip(color, 0.0, 1.0)),
    }
    total = sum(wts.values()) or 1.0
    scores["technical"] = float(sum(scores[k] * wts.get(k, 0.0) for k in DEFAULT_WEIGHTS) / total)
    return scores


def focus_heatmap_rgb(report: QualityReport, size: tuple[int, int]) -> FloatArray:
    """Colourised focus map (inferno-like ramp) resized to (width, height), values in [0, 1]."""
    f = np.clip(report.focus_map, 0.0, 1.0)
    big = np.clip(resize(f.astype(np.float32), size), 0.0, 1.0)
    stops = np.array(
        [
            [0.0, 0.0, 0.02],
            [0.27, 0.05, 0.42],
            [0.73, 0.21, 0.33],
            [0.98, 0.55, 0.04],
            [0.99, 0.99, 0.64],
        ],
        dtype=np.float32,
    )
    pos = big * (len(stops) - 1)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, len(stops) - 2)
    t = (pos - i0)[..., None]
    out: FloatArray = (stops[i0] * (1 - t) + stops[i0 + 1] * t).astype(np.float32)
    return out
