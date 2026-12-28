"""Procedural photo shoots and multi-shot video with ground truth.

The generator renders scenes optically rather than by filtering a finished picture: the
background and subject are separate layers, defocus is a convolution with a circular
aperture (so specular highlights turn into real bokeh balls), motion blur is a linear
point spread function, and exposure errors are applied before sensor noise and 8-bit
quantisation. That gives every frame a known answer for the benchmarks and tests:
which frame in a burst is the keeper and what is wrong with the others.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw

from .imageops import (
    ByteArray,
    FloatArray,
    disk_kernel,
    fft_convolve,
    gaussian_blur,
    motion_kernel,
    resize,
    to_uint8,
)

SceneKind = Literal["portrait", "flower", "landscape"]
VARIANTS = (
    "hero", "soft", "motion", "misfocus", "overexposed", "underexposed", "flat", "deep_soft",
)  # fmt: skip
FLAWS = {
    "soft": "soft_subject",
    "motion": "motion_blur",
    "misfocus": "misfocus",
    "overexposed": "clipped_highlights",
    "underexposed": "underexposed",
    "flat": "flat_contrast",
    "deep_soft": "soft_subject",
}

# Aperture radii in pixels at 768 px width. Background blur of ~11 px is an f/1.4-f/2
# portrait look; 1.6-2.2 px on the subject is the classic "slightly missed focus".
_BG_BOKEH = 11.0
_SOFT = 2.2
_DEEP_SOFT = 1.8


@dataclass(frozen=True)
class SceneSpec:
    seed: int
    kind: SceneKind
    width: int = 768
    height: int = 512
    subject_x: float = 1 / 3
    subject_y: float = 0.55
    scale: float = 1.0
    hue: float = 0.3


@dataclass
class Layers:
    background: FloatArray
    subject: FloatArray
    alpha: FloatArray


@dataclass(frozen=True)
class SynthFrame:
    file: str
    burst: int
    variant: str
    is_best: bool
    kind: str
    flaw: str | None
    timestamp: str


# --------------------------------------------------------------------------- layers


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


def _fractal(rng: np.random.Generator, h: int, w: int, octaves: int = 5) -> FloatArray:
    out = np.zeros((h, w), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, h >> (octaves - o)), max(2, w >> (octaves - o))
        grid = rng.random((gh, gw)).astype(np.float32)
        out += amp * resize(grid, (w, h))
        total += amp
        amp *= 0.55
    out /= total
    lo, hi = float(np.min(out)), float(np.max(out))
    norm: FloatArray = ((out - lo) / max(1e-6, hi - lo)).astype(np.float32)
    return norm


def _canvas(spec: SceneSpec) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (spec.width, spec.height))
    return img, ImageDraw.Draw(img)


def _background(spec: SceneSpec, rng: np.random.Generator, busy: bool = True) -> FloatArray:
    h, w = spec.height, spec.width
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array(_hsv(spec.hue + 0.25, 0.25, 0.85), dtype=np.float32)
    bottom = np.array(_hsv(spec.hue, 0.55, 0.35), dtype=np.float32)
    bg = top * (1 - y) + bottom * y
    bg = np.broadcast_to(bg, (h, w, 3)).copy()
    foliage = _fractal(rng, h, w)
    leaf = np.array(_hsv(spec.hue, 0.6, 0.55), dtype=np.float32)
    mask = np.clip((foliage - 0.35) * 3.0, 0, 1)[..., None]
    bg = bg * (1 - 0.8 * mask) + leaf * 0.8 * mask
    if busy:
        # Leaves, twigs and grain: the high-contrast detail that fools global sharpness.
        img, draw = _canvas(spec)
        img.paste((0, 0, 0), (0, 0, w, h))
        for _ in range(int(900 * spec.width * spec.height / (768 * 512))):
            cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(2, 9))
            c = tuple(
                int(v * 255)
                for v in _hsv(spec.hue + rng.normal(0, 0.05), 0.6, rng.uniform(0.2, 0.9))
            )
            draw.ellipse((cx - r, cy - r // 2, cx + r, cy + r // 2), fill=c)
        for _ in range(60):
            x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
            x1, y1 = x0 + int(rng.integers(-120, 120)), y0 + int(rng.integers(-60, 60))
            draw.line((x0, y0, x1, y1), fill=(30, 22, 15), width=int(rng.integers(1, 3)))
        detail = np.asarray(img, dtype=np.float32) / 255.0
        dmask = (detail.sum(axis=2) > 0)[..., None]
        bg = np.where(dmask, detail, bg)
        bg += (rng.random((h, w, 1)).astype(np.float32) - 0.5) * 0.12
    # Specular points that defocus into bokeh balls (HDR values, clipped after blur).
    for _ in range(40):
        cy, cx = int(rng.integers(0, h // 2)), int(rng.integers(0, w))
        bg[max(0, cy - 1) : cy + 1, max(0, cx - 1) : cx + 1] = (
            np.array(_hsv(rng.random(), 0.3, 1.0)) * 7.0
        )
    return bg.astype(np.float32)


def _portrait(spec: SceneSpec, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    w, h, s = spec.width, spec.height, spec.scale * spec.height / 512
    cx, cy = spec.subject_x * w, spec.subject_y * h
    col, draw = _canvas(spec)
    mask = Image.new("L", (w, h))
    md = ImageDraw.Draw(mask)
    skin = tuple(int(v * 255) for v in _hsv(0.07, rng.uniform(0.35, 0.5), rng.uniform(0.6, 0.85)))
    cloth_hue = (spec.hue + 0.5) % 1.0
    cloth = tuple(int(v * 255) for v in _hsv(cloth_hue, 0.65, 0.6))
    body = (cx - 95 * s, cy + 40 * s, cx + 95 * s, cy + 330 * s)
    head = (cx - 55 * s, cy - 120 * s, cx + 55 * s, cy + 15 * s)
    for d in (draw, md):
        fill_b = cloth if d is draw else 255
        fill_h = skin if d is draw else 255
        d.rounded_rectangle(body, radius=int(60 * s), fill=fill_b)
        d.rectangle((cx - 20 * s, cy, cx + 20 * s, cy + 50 * s), fill=fill_h)
        d.ellipse(head, fill=fill_h)
    # fabric weave
    for fx in range(int(body[0]), int(body[2]), max(2, int(4 * s))):
        draw.line(
            (fx, body[1] + 30 * s, fx, body[3]), fill=tuple(int(c * 0.7) for c in cloth), width=1
        )
    # hair strands
    hair = tuple(int(v * 255) for v in _hsv(0.08, 0.6, rng.uniform(0.12, 0.3)))
    draw.chord(
        (head[0] - 4 * s, head[1] - 10 * s, head[2] + 4 * s, head[3] - 30 * s), 180, 360, fill=hair
    )
    md.chord(
        (head[0] - 4 * s, head[1] - 10 * s, head[2] + 4 * s, head[3] - 30 * s), 180, 360, fill=255
    )
    for _ in range(140):
        x = rng.uniform(head[0], head[2])
        y0 = rng.uniform(head[1] - 8 * s, head[1] + 25 * s)
        tone = int(rng.uniform(0.6, 2.2) * hair[0])
        draw.line(
            (x, y0, x + rng.normal(0, 6 * s), y0 + rng.uniform(10, 30) * s),
            fill=(min(255, tone), int(tone * 0.8), int(tone * 0.6)),
            width=1,
        )
    # eyes, brows, mouth: the detail a photographer zooms in on
    for ex in (cx - 22 * s, cx + 22 * s):
        ey = cy - 55 * s
        draw.ellipse((ex - 11 * s, ey - 6 * s, ex + 11 * s, ey + 6 * s), fill=(240, 240, 235))
        draw.ellipse((ex - 5 * s, ey - 5 * s, ex + 5 * s, ey + 5 * s), fill=(40, 30, 25))
        draw.ellipse((ex - 1.5 * s, ey - 3.5 * s, ex + 1.5 * s, ey - 0.5 * s), fill=(255, 255, 255))
        draw.line(
            (ex - 12 * s, ey - 14 * s, ex + 12 * s, ey - 16 * s),
            fill=hair,
            width=max(1, int(3 * s)),
        )
    draw.line(
        (cx - 14 * s, cy - 18 * s, cx + 14 * s, cy - 18 * s),
        fill=(150, 60, 60),
        width=max(1, int(3 * s)),
    )
    rgb = np.asarray(col, dtype=np.float32) / 255.0
    rgb = rgb + (rng.random((*rgb.shape[:2], 1)).astype(np.float32) - 0.5) * 0.05
    alpha = gaussian_blur(np.asarray(mask, dtype=np.float32) / 255.0, 0.6)
    return np.clip(rgb, 0, 1), alpha


def _flower(spec: SceneSpec, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    w, h, s = spec.width, spec.height, spec.scale * spec.height / 512
    cx, cy = spec.subject_x * w, spec.subject_y * h
    col, draw = _canvas(spec)
    mask = Image.new("L", (w, h))
    md = ImageDraw.Draw(mask)
    petal_hue = float(rng.choice([0.95, 0.08, 0.15, 0.75]))
    n = int(rng.integers(9, 15))
    for k in range(n):
        a = 2 * np.pi * k / n
        px, py = cx + np.cos(a) * 70 * s, cy + np.sin(a) * 70 * s
        poly = [
            (cx + np.cos(a + da) * r * s, cy + np.sin(a + da) * r * s)
            for r, da in ((20, -0.35), (75, -0.28), (120, 0.0), (75, 0.28), (20, 0.35))
        ]
        c = tuple(
            int(v * 255) for v in _hsv(petal_hue, rng.uniform(0.55, 0.8), rng.uniform(0.75, 0.95))
        )
        draw.polygon(poly, fill=c)
        md.polygon(poly, fill=255)
        for t in np.linspace(0.2, 1.0, 7):  # veins
            draw.line(
                (
                    cx + np.cos(a) * 20 * s,
                    cy + np.sin(a) * 20 * s,
                    px + (np.cos(a) * 50 * s) * t,
                    py + (np.sin(a) * 50 * s) * t + rng.normal(0, 3),
                ),
                fill=tuple(int(v * 0.75) for v in c),
                width=1,
            )
    draw.ellipse((cx - 28 * s, cy - 28 * s, cx + 28 * s, cy + 28 * s), fill=(90, 60, 10))
    md.ellipse((cx - 28 * s, cy - 28 * s, cx + 28 * s, cy + 28 * s), fill=255)
    for _ in range(220):  # pollen
        r, a = rng.uniform(0, 26) * s, rng.uniform(0, 2 * np.pi)
        x, y = cx + np.cos(a) * r, cy + np.sin(a) * r
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(240, 200, 40))
    rgb = np.asarray(col, dtype=np.float32) / 255.0
    rgb = rgb + (rng.random((*rgb.shape[:2], 1)).astype(np.float32) - 0.5) * 0.05
    alpha = gaussian_blur(np.asarray(mask, dtype=np.float32) / 255.0, 0.6)
    return np.clip(rgb, 0, 1), alpha


def build_layers(spec: SceneSpec, jitter: tuple[float, float] = (0.0, 0.0)) -> Layers:
    rng = np.random.default_rng(spec.seed)
    bg = _background(spec, rng, busy=True)
    moved = SceneSpec(
        **{
            **asdict(spec),
            "subject_x": spec.subject_x + jitter[0],
            "subject_y": spec.subject_y + jitter[1],
        }
    )
    srng = np.random.default_rng(spec.seed + 1)
    if spec.kind == "flower":
        subj, alpha = _flower(moved, srng)
    elif spec.kind == "portrait":
        subj, alpha = _portrait(moved, srng)
    else:  # landscape: everything is "subject"; deep depth of field
        subj = np.clip(bg, 0, 1)
        ridge = _fractal(np.random.default_rng(spec.seed + 2), 1, spec.width, 4)[0]
        yy = np.arange(spec.height)[:, None]
        alpha = (yy > (0.35 + 0.15 * ridge[None, :]) * spec.height).astype(np.float32)
        rock = np.array(_hsv(0.08, 0.3, 0.45), dtype=np.float32) * (
            0.6 + 0.8 * _fractal(srng, spec.height, spec.width, 6)[..., None]
        )
        subj = np.where(alpha[..., None] > 0, rock, subj)
        alpha = np.ones_like(alpha)
    return Layers(background=bg, subject=subj.astype(np.float32), alpha=alpha.astype(np.float32))


# --------------------------------------------------------------------------- optics


def compose(layers: Layers, subject_blur: float, background_blur: float) -> FloatArray:
    """Thin-lens composite: blur each depth layer with its own aperture disc."""
    bg = (
        layers.background
        if background_blur < 0.6
        else fft_convolve(layers.background, disk_kernel(background_blur))
    )
    if subject_blur < 0.6:
        sub, a = layers.subject * layers.alpha[..., None], layers.alpha
    else:
        k = disk_kernel(subject_blur)
        sub = fft_convolve(layers.subject * layers.alpha[..., None], k)
        a = fft_convolve(layers.alpha, k)
    return (np.clip(bg, 0, None) * (1 - a[..., None]) + sub).astype(np.float32)


def apply_variant(
    layers: Layers, variant: str, rng: np.random.Generator, deep: bool = False
) -> FloatArray:
    bg_blur = 1.0 if deep else _BG_BOKEH
    if variant == "soft":
        img = compose(layers, _SOFT, bg_blur if not deep else _SOFT)
    elif variant == "misfocus":
        img = compose(layers, 5.0, 0.0)
    elif variant == "deep_soft":
        img = compose(layers, _DEEP_SOFT, _DEEP_SOFT)
    else:
        img = compose(layers, 0.0, bg_blur)
    if variant == "motion":
        img = fft_convolve(
            img, motion_kernel(float(rng.uniform(11, 16)), float(rng.uniform(0, 180)))
        )
    img = np.clip(img, 0.0, 1.0)
    if variant == "overexposed":
        img = np.clip(img * 2.1 + 0.08, 0, 1)
    elif variant == "underexposed":
        img = img * 0.22
    elif variant == "flat":
        img = img * 0.42 + 0.33
    noise = rng.normal(0, 0.006, img.shape).astype(np.float32)
    out: FloatArray = np.clip(img + noise, 0, 1).astype(np.float32)
    return out


def render(
    spec: SceneSpec, variant: str = "hero", seed: int = 0, jitter: tuple[float, float] = (0.0, 0.0)
) -> ByteArray:
    """Render one frame of a scene as RGB uint8."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    layers = build_layers(spec, jitter)
    return to_uint8(
        apply_variant(layers, variant, np.random.default_rng(seed), deep=spec.kind == "landscape")
    )


# --------------------------------------------------------------------------- shoots


def _write_jpeg(path: Path, rgb: ByteArray, when: datetime, spec: SceneSpec) -> None:
    img = Image.fromarray(rgb)
    exif = Image.Exif()
    exif[271] = "burstpick"
    exif[272] = "Synthetic Body S1"
    sub = exif.get_ifd(0x8769)
    sub[36867] = when.strftime("%Y:%m:%d %H:%M:%S")
    sub[37521] = f"{when.microsecond // 10000:02d}"
    portrait = spec.kind != "landscape"
    sub[33437] = 1.8 if portrait else 8.0
    sub[33434] = 1 / 1000 if portrait else 1 / 250
    sub[34855] = 200
    sub[37386] = 85.0 if portrait else 24.0
    sub[42036] = "Synthetic 85mm F1.8" if portrait else "Synthetic 24mm F2.8"
    img.save(path, quality=93, exif=exif)


def make_shoot(
    out_dir: Path,
    n_bursts: int = 6,
    frames_per_burst: int = 5,
    n_singles: int = 2,
    seed: int = 7,
    size: tuple[int, int] = (768, 512),
    duplicate_reshoot: bool = True,
) -> list[SynthFrame]:
    """Write a synthetic shoot of JPEGs with EXIF plus labels.json ground truth."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = datetime(2026, 9, 12, 17, 4, 0)
    frames: list[SynthFrame] = []
    kinds: Sequence[SceneKind] = (
        "portrait",
        "flower",
        "portrait",
        "landscape",
        "flower",
        "portrait",
    )
    flawed = [v for v in VARIANTS if v != "hero"]
    specs: list[SceneSpec] = []
    idx = 0
    for b in range(n_bursts + n_singles):
        kind = kinds[b % len(kinds)]
        spec = SceneSpec(
            seed=int(rng.integers(1, 1 << 30)), kind=kind, width=size[0], height=size[1],
            subject_x=float(rng.choice([1 / 3, 2 / 3, 0.5])), subject_y=float(rng.uniform(0.5, 0.58)),
            scale=float(rng.uniform(0.85, 1.1)), hue=float(rng.uniform(0.2, 0.45)),
        )  # fmt: skip
        specs.append(spec)
        single = b >= n_bursts
        if single:
            variants = [str(rng.choice(["hero", "hero", "motion", "overexposed"]))]
        else:
            pool = [
                v for v in flawed if not (kind == "landscape" and v in ("misfocus", "deep_soft"))
            ]
            variants = [
                "hero",
                *rng.choice(pool, size=frames_per_burst - 1, replace=False).tolist(),
            ]
            rng.shuffle(variants)
        for k, variant in enumerate(variants):
            jitter = (float(rng.normal(0, 0.006)), float(rng.normal(0, 0.004))) if k else (0.0, 0.0)
            rgb = render(spec, variant, seed=int(rng.integers(1 << 30)), jitter=jitter)
            name = f"DSC_{idx:04d}.jpg"
            when = t + timedelta(milliseconds=110 * k)
            _write_jpeg(out_dir / name, rgb, when, spec)
            frames.append(
                SynthFrame(
                    name, b, variant, variant == "hero", kind, FLAWS.get(variant), when.isoformat()
                )
            )
            idx += 1
        t += timedelta(seconds=int(rng.integers(25, 90)))
    if duplicate_reshoot and n_bursts:
        spec = specs[0]
        t += timedelta(minutes=5)
        rgb = render(spec, "hero", seed=99, jitter=(0.004, 0.0))
        name = f"DSC_{idx:04d}.jpg"
        _write_jpeg(out_dir / name, rgb, t, spec)
        frames.append(
            SynthFrame(name, 0, "hero", False, spec.kind, "near_duplicate", t.isoformat())
        )
    (out_dir / "labels.json").write_text(json.dumps([asdict(f) for f in frames], indent=2))
    return frames


# --------------------------------------------------------------------------- video


def make_video(
    path: Path,
    seed: int = 11,
    size: tuple[int, int] = (640, 360),
    fps: int = 24,
    shots: int = 3,
    seconds_per_shot: float = 2.5,
) -> list[dict[str, float | int | bool]]:
    """Encode a multi-shot clip (focus pull, pan, whip-pan blur) with per-frame truth."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to synthesise video")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    cw, ch = int(w * 1.25), int(h * 1.25)
    rng = np.random.default_rng(seed)
    kinds: Sequence[SceneKind] = ("portrait", "flower", "landscape")
    truth: list[dict[str, float | int | bool]] = []
    encoder = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"]
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
    )
    if "libx264" not in probe.stdout:
        encoder = ["-c:v", "mpeg4", "-q:v", "3"]
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
        "-r", str(fps), "-i", "pipe:0", *encoder, "-pix_fmt", "yuv420p", str(path),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    n = int(seconds_per_shot * fps)
    frame_no = 0
    try:
        for s in range(shots):
            kind = kinds[s % len(kinds)]
            spec = SceneSpec(seed=int(rng.integers(1, 1 << 30)), kind=kind, width=cw, height=ch,
                             subject_x=0.5, subject_y=0.55, scale=0.9, hue=float(rng.uniform(0.15, 0.5)))  # fmt: skip
            layers = build_layers(spec)
            deep = kind == "landscape"
            radii = [0.0, 1.2, 2.4, 4.0, 6.0]
            renders = {r: np.clip(compose(layers, r, 1.0 if deep else 9.0), 0, 1) for r in radii}
            for i in range(n):
                u = i / max(1, n - 1)
                blur = 6.0 * max(0.0, 1 - u / 0.35) if not deep else 0.0  # focus pull
                r = radii[int(np.argmin([abs(v - blur) for v in radii]))]
                pan = int((cw - w) * u)
                frame = renders[r][(ch - h) // 2 : (ch - h) // 2 + h, pan : pan + w]
                whip = u > 0.85
                if whip:
                    frame = np.clip(fft_convolve(frame, motion_kernel(24.0, 0.0)), 0, 1)
                frame = np.clip(frame + rng.normal(0, 0.004, frame.shape), 0, 1)
                proc.stdin.write(to_uint8(frame.astype(np.float32)).tobytes())
                truth.append({"frame": frame_no, "time": frame_no / fps, "shot": s,
                              "subject_blur": r, "whip": whip, "is_good": r == 0.0 and not whip})  # fmt: skip
                frame_no += 1
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg encode failed: {err.strip()[:300]}")
    path.with_suffix(".truth.json").write_text(json.dumps(truth))
    return truth


# --------------------------------------------------------------------------- people


SKIN_TONES: tuple[tuple[float, float, float], ...] = (
    (0.96, 0.80, 0.69),
    (0.88, 0.68, 0.54),
    (0.78, 0.56, 0.41),
    (0.62, 0.42, 0.29),
    (0.45, 0.29, 0.20),
    (0.32, 0.20, 0.14),
)
HAIR = ((0.07, 0.05, 0.04), (0.20, 0.12, 0.07), (0.33, 0.22, 0.12), (0.12, 0.10, 0.10))
SHIRTS = ((0.15, 0.25, 0.45), (0.12, 0.35, 0.30), (0.30, 0.30, 0.34), (0.42, 0.42, 0.48),
          (0.10, 0.12, 0.18), (0.25, 0.40, 0.55))  # fmt: skip
IRIS = ((0.25, 0.15, 0.08), (0.12, 0.08, 0.05), (0.20, 0.32, 0.45), (0.22, 0.30, 0.18))

PeopleVariant = Literal[
    "hero", "blink", "half_blink", "mid_speech", "motion", "turned_away", "off_center", "soft",
]  # fmt: skip
PEOPLE_VARIANTS: tuple[str, ...] = (
    "blink", "half_blink", "mid_speech", "motion", "turned_away", "off_center", "soft",
)  # fmt: skip
PEOPLE_FLAWS = {
    "blink": "blink_detected",
    "half_blink": "half_blink",
    "mid_speech": "mid_speech_mouth",
    "motion": "motion_blur",
    "turned_away": "turned_away",
    "off_center": "weak_composition",
    "soft": "soft_subject",
}


@dataclass(frozen=True)
class FaceState:
    """Expression of one rendered face. Openness 0 = closed, 1 = fully open."""

    eye_left: float = 1.0
    eye_right: float = 1.0
    smile: float = 0.6
    mouth_open: float = 0.0
    asym: float = 0.0
    yaw: float = 0.0
    brow: float = 0.0


@dataclass(frozen=True)
class PersonSpec:
    cx: float
    cy: float
    width: float  # face width as a fraction of image width
    skin: tuple[float, float, float]
    hair: tuple[float, float, float]
    shirt: tuple[float, float, float]
    iris: tuple[float, float, float]


@dataclass(frozen=True)
class FaceTruth:
    box: tuple[float, float, float, float]
    eye_open: float
    blink: bool
    half_blink: bool
    mid_speech: bool
    smile: float
    yaw: float


@dataclass(frozen=True)
class PeopleFrame:
    file: str
    burst: int
    scene: str
    variant: str
    is_best: bool
    flaw: str | None
    timestamp: str
    faces: tuple[FaceTruth, ...]
    victim: int | None = None


def _ellipse(
    xx: FloatArray, yy: FloatArray, cx: float, cy: float, rx: float, ry: float
) -> FloatArray:
    out: FloatArray = ((((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0).astype(np.float32)
    return out


def _paint(canvas: FloatArray, mask: FloatArray, color: FloatArray | Sequence[float]) -> None:
    m = mask[..., None]
    canvas *= 1.0 - m
    canvas += m * np.asarray(color, dtype=np.float32)


def render_person(
    size: tuple[int, int], person: PersonSpec, state: FaceState, ss: int = 2
) -> tuple[FloatArray, FloatArray, tuple[float, float, float, float]]:
    """Rasterise one person (head, hair, face features, neck, shoulders), anti-aliased.

    Returns an (H, W, 3) colour layer, an (H, W) alpha and the face box (normalised).
    """
    w, h = size
    fw = person.width * w
    fh = 1.3 * fw
    fx, fy = person.cx * w, person.cy * h
    x0 = int(max(0, fx - 1.3 * fw))
    x1 = int(min(w, fx + 1.3 * fw + 1))
    y0 = int(max(0, fy - 0.8 * fh))
    y1 = h
    if x1 <= x0 or y1 <= y0:
        return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), (0, 0, 0, 0)
    gy, gx = np.mgrid[0 : (y1 - y0) * ss, 0 : (x1 - x0) * ss].astype(np.float32)
    xx = x0 + (gx + 0.5) / ss
    yy = y0 + (gy + 0.5) / ss
    col = np.zeros((*xx.shape, 3), np.float32)
    alpha = np.zeros(xx.shape, np.float32)
    skin = np.asarray(person.skin, np.float32)
    hair = np.asarray(person.hair, np.float32)
    s = state.yaw * 0.18 * fw
    # Fine skin texture (pores, micro-contrast) and hair strands: real faces are not flat,
    # and this detail is exactly what defocus and motion blur destroy.
    trng = np.random.default_rng(abs(hash((person.skin, person.hair, person.shirt))) % (1 << 32))
    grain = trng.normal(0.0, 1.0, xx.shape).astype(np.float32)
    grain = 0.5 * grain + 0.25 * (np.roll(grain, 1, 0) + np.roll(grain, 1, 1))
    skin_tex = (1.0 + 0.07 * grain)[..., None]
    strands = (1.0 + 0.22 * (0.6 * np.roll(grain, 3, 0) + 0.4 * np.sin(xx * 1.7 + 4.0 * grain)))[
        ..., None
    ]

    def add(mask: FloatArray, color: FloatArray | Sequence[float]) -> None:
        _paint(col, mask, color)
        np.maximum(alpha, mask, out=alpha)

    torso = _ellipse(xx, yy, fx, fy + 1.3 * fh, 1.1 * fw, 0.85 * fh)
    shade = 1.0 - 0.25 * np.clip((yy - fy - 0.6 * fh) / fh, 0, 1)[..., None]
    add(torso, np.asarray(person.shirt, np.float32) * shade)
    neck = ((np.abs(xx - fx) < 0.22 * fw) & (yy > fy + 0.2 * fh) & (yy < fy + 0.9 * fh)).astype(
        np.float32
    )
    add(neck, skin * 0.86 * skin_tex)
    add(_ellipse(xx, yy, fx + 0.2 * s, fy - 0.1 * fh, 0.57 * fw, 0.56 * fh), hair * strands)
    rx = 0.5 * fw * (1 - 0.1 * abs(state.yaw))
    head = _ellipse(xx, yy, fx + 0.3 * s, fy, rx, 0.5 * fh)
    r2 = ((xx - fx - 0.3 * s) / rx) ** 2 + ((yy - fy) / (0.5 * fh)) ** 2
    add(head, skin * (1.0 - 0.12 * np.clip(r2, 0, 1))[..., None] * skin_tex)
    fringe_edge = fy - 0.27 * fh + 0.03 * fh * np.cos((xx - fx) / fw * 9.0)
    fringe = _ellipse(xx, yy, fx + 0.2 * s, fy - 0.1 * fh, 0.57 * fw, 0.56 * fh) * (
        yy < fringe_edge
    )
    add(fringe.astype(np.float32), hair * strands)

    # Brows and eyes. k = -1 image-left, +1 image-right.
    ey = fy - 0.06 * fh
    ew = 0.2 * fw
    lash = np.array([0.06, 0.04, 0.04], np.float32)
    for k, openness in ((-1, state.eye_left), (1, state.eye_right)):
        ex = fx + s + k * 0.21 * fw
        # Foreshortening: the eye on the side the head turns toward gets narrower.
        ewk = ew * (1.0 - 0.4 * max(0.0, k * state.yaw))
        bx = (xx - ex) / (0.13 * fw)
        inner = np.clip(-k * bx, 0, 1)  # 1 toward the nose
        by = ey - 0.115 * fh - state.brow * 0.03 * fh - 0.02 * fh * (1 - bx**2)
        by = by + max(0.0, -state.brow) * 0.025 * fh * inner
        brow = ((np.abs(bx) <= 1) & (np.abs(yy - by) < 0.013 * fh)).astype(np.float32)
        add(brow, hair * 0.9)
        if openness > 0.12:
            b = 0.18 * ewk * openness
            sclera = _ellipse(xx, yy, ex, ey, ewk / 2, b)
            ring = _ellipse(xx, yy, ex, ey - 0.25 * b, ewk / 2 + 0.04 * ewk, b + 0.05 * ewk) * (
                yy < ey
            )
            add(ring.astype(np.float32), lash)
            add(sclera, (0.93, 0.92, 0.90))
            add(sclera * _ellipse(xx, yy, ex, ey, 0.22 * ewk, 0.22 * ewk), person.iris)
            add(sclera * _ellipse(xx, yy, ex, ey, 0.09 * ewk, 0.09 * ewk), (0.02, 0.02, 0.02))
            add(
                sclera * _ellipse(xx, yy, ex + 0.06 * ewk, ey - 0.05 * ewk, 0.03 * ewk, 0.03 * ewk),
                (1, 1, 1),
            )
        else:
            dx = (xx - ex) / (ewk / 2)
            cy_l = ey + 0.06 * ewk * (1 - dx**2)
            closed = ((np.abs(dx) <= 1) & (np.abs(yy - cy_l) < 0.035 * ewk)).astype(np.float32)
            add(closed, lash)
    nose = _ellipse(xx, yy, fx + 1.2 * s, fy + 0.13 * fh, 0.07 * fw, 0.035 * fh)
    add(nose, skin * 0.88)

    # Mouth: centre line with smile curvature and asymmetry, opening and lips.
    mcx, mcy = fx + 1.1 * s, fy + 0.25 * fh
    mw = 0.40 * fw * (1 + 0.15 * max(state.smile, 0.0))
    u = (xx - mcx) / (mw / 2)
    inside = np.abs(u) <= 1
    uu = np.clip(u, -1, 1) ** 2
    c = mcy - state.smile * 0.065 * fh * uu + state.asym * 0.045 * fh * np.clip(u, -1, 1)
    o = state.mouth_open * 0.10 * fh * (1 - uu) ** 0.6
    t = 0.026 * fh * np.sqrt(1 - uu) + 0.004 * fh
    lips = (inside & (np.abs(yy - c) < o + t)).astype(np.float32)
    lip = 0.45 * skin + 0.55 * np.array([0.70, 0.22, 0.27], np.float32)
    add(lips, lip)
    if state.mouth_open > 0.02:
        cav = inside & (np.abs(yy - c) < o)
        add(cav.astype(np.float32), (0.12, 0.03, 0.04))
        if state.smile > 0.3:
            teeth = cav & (yy < c - 0.25 * o)
            add(teeth.astype(np.float32), (0.92, 0.90, 0.85))
    # Downsample the supersampled layer (premultiplied) back to pixels.
    hh, ww = y1 - y0, x1 - x0
    a = alpha.reshape(hh, ss, ww, ss).mean(axis=(1, 3))
    pc = (col * alpha[..., None]).reshape(hh, ss, ww, ss, 3).mean(axis=(1, 3))
    out_c = np.zeros((h, w, 3), np.float32)
    out_a = np.zeros((h, w), np.float32)
    out_a[y0:y1, x0:x1] = a
    out_c[y0:y1, x0:x1] = pc / np.maximum(a[..., None], 1e-6)
    box = ((fx + 0.3 * s - 0.5 * fw) / w, (fy - 0.5 * fh) / h, fw / w, fh / h)
    return out_c, out_a, box


def _people_background(rng: np.random.Generator, size: tuple[int, int]) -> FloatArray:
    """Out-of-focus, cool-toned background with bokeh highlights (never skin coloured)."""
    w, h = size
    hue = float(rng.uniform(0.28, 0.68))
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top = np.array(_hsv(hue, 0.35, 0.75), np.float32)
    bot = np.array(_hsv(hue + 0.08, 0.55, 0.35), np.float32)
    bg = np.broadcast_to(top * (1 - y) + bot * y, (h, w, 3)).copy()
    tex = _fractal(rng, h, w, 4)[..., None]
    bg *= 0.75 + 0.5 * tex
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(int(rng.integers(10, 22))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, 0.7 * h)
        r = rng.uniform(0.008, 0.03) * w
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r).astype(np.float32)[..., None]
        c = np.array(_hsv(hue + float(rng.uniform(-0.1, 0.1)), 0.25, 1.0), np.float32)
        bg = bg * (1 - 0.6 * disk) + 0.6 * disk * c
    out: FloatArray = np.clip(fft_convolve(bg.astype(np.float32), disk_kernel(0.012 * w)), 0, 1)
    return out


def _random_person(rng: np.random.Generator, cx: float, cy: float, width: float) -> PersonSpec:
    def pick(opts: Sequence[tuple[float, float, float]]) -> tuple[float, float, float]:
        return opts[int(rng.integers(len(opts)))]

    return PersonSpec(cx, cy, width, pick(SKIN_TONES), pick(HAIR), pick(SHIRTS), pick(IRIS))


def _base_state(rng: np.random.Generator) -> FaceState:
    return FaceState(smile=float(rng.uniform(0.55, 0.85)), brow=float(rng.uniform(-0.1, 0.2)))


def render_people(
    size: tuple[int, int],
    people: Sequence[PersonSpec],
    states: Sequence[FaceState],
    background: FloatArray,
    *,
    motion: tuple[float, float] | None = None,
    defocus: float = 0.0,
    noise: float = 0.006,
    seed: int = 0,
) -> tuple[ByteArray, list[tuple[float, float, float, float]]]:
    img = background.copy()
    boxes = []
    for p, st in zip(people, states, strict=True):
        c, a, box = render_person(size, p, st)
        img = img * (1 - a[..., None]) + c * a[..., None]
        boxes.append(box)
    if defocus > 0:
        img = fft_convolve(img.astype(np.float32), disk_kernel(defocus))
    if motion is not None:
        img = fft_convolve(img.astype(np.float32), motion_kernel(motion[0], motion[1]))
    rng = np.random.default_rng(seed)
    img = (img + rng.normal(0, noise, img.shape)).astype(np.float32)
    return to_uint8(np.clip(img, 0, 1).astype(np.float32)), boxes


def _truth(box: tuple[float, float, float, float], st: FaceState) -> FaceTruth:
    e = min(st.eye_left, st.eye_right)
    return FaceTruth(
        box=tuple(round(v, 5) for v in box),  # type: ignore[arg-type]
        eye_open=round(e, 3), blink=e <= 0.12, half_blink=0.12 < e < 0.5,
        mid_speech=st.mouth_open >= 0.35 and st.smile < 0.3, smile=round(st.smile, 3),
        yaw=round(st.yaw, 3),
    )  # fmt: skip


def people_burst(
    seed: int,
    scene: Literal["group", "moving"] = "group",
    frames: int = 8,
    size: tuple[int, int] = (960, 640),
    n_people: int = 3,
) -> list[tuple[ByteArray, str, list[FaceTruth], int | None]]:
    """Render one burst: exactly one hero frame plus flawed variants of the same moment.

    The hero has everyone's eyes open, natural expressions, no blur and good framing.
    Every other frame carries one controlled flaw (a single person blinking, half-
    blinking, mid-speech or turned away; camera shake; missed focus; weak framing).
    """
    rng = np.random.default_rng(seed)
    bg = _people_background(rng, size)
    if scene == "group":
        width = float(rng.uniform(0.12, 0.145))
        gap = width * float(rng.uniform(1.55, 1.8))
        cy = float(rng.uniform(0.36, 0.39))
        xs = [0.5 + (i - (n_people - 1) / 2) * gap for i in range(n_people)]
        people = [_random_person(rng, x, cy + float(rng.normal(0, 0.01)), width) for x in xs]
    else:
        n_people = 1
        people = [_random_person(rng, float(rng.uniform(0.4, 0.6)), float(rng.uniform(0.37, 0.40)),
                                 float(rng.uniform(0.2, 0.24)))]  # fmt: skip
    base = [_base_state(rng) for _ in people]
    pool = list(PEOPLE_VARIANTS)
    if scene == "moving":
        pool = [v for v in pool if v != "turned_away"]
    k = frames - 1
    flawed = (rng.choice(pool, size=k, replace=k > len(pool))).tolist()
    variants = ["hero", *flawed]
    rng.shuffle(variants)
    out = []
    for i, v in enumerate(variants):
        st = [
            replace(b, smile=float(np.clip(b.smile + rng.normal(0, 0.05), 0.45, 0.9))) for b in base
        ]
        ppl = list(people)
        drift = (i - frames / 2) * (0.012 if scene == "moving" else 0.0015)
        ppl = [replace(p, cx=p.cx + drift + float(rng.normal(0, 0.002))) for p in ppl]
        victim: int | None = None
        motion = None
        defocus = 0.0
        if v in ("blink", "half_blink", "mid_speech", "turned_away"):
            victim = int(rng.integers(len(ppl)))
            b = st[victim]
            if v == "blink":
                st[victim] = replace(b, eye_left=0.0, eye_right=0.0)
            elif v == "half_blink":
                e = float(rng.uniform(0.28, 0.38))
                st[victim] = replace(b, eye_left=e, eye_right=e)
            elif v == "mid_speech":
                st[victim] = replace(b, smile=float(rng.uniform(-0.1, 0.1)), mouth_open=float(rng.uniform(0.55, 0.8)),
                                     asym=float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.5)))  # fmt: skip
            else:
                st[victim] = replace(b, yaw=float(rng.choice([-1, 1]) * rng.uniform(0.75, 0.95)))
        elif v == "motion":
            angle = 0.0 if scene == "moving" else float(rng.uniform(0, 180))
            motion = (float(rng.uniform(9, 15)) * size[0] / 960, angle)
        elif v == "soft":
            defocus = float(rng.uniform(2.4, 3.2)) * size[0] / 960
        elif v == "off_center":
            dx = float(rng.choice([-1, 1])) * (0.24 if scene == "group" else 0.36)
            ppl = [replace(p, cx=p.cx + dx, cy=p.cy + 0.17) for p in ppl]
        rgb, boxes = render_people(size, ppl, st, bg, motion=motion, defocus=defocus,
                                   seed=int(rng.integers(1 << 30)))  # fmt: skip
        out.append((rgb, v, [_truth(bx, s_) for bx, s_ in zip(boxes, st, strict=True)], victim))
    return out


def make_people_shoot(
    out_dir: Path,
    n_group: int = 4,
    n_moving: int = 2,
    frames_per_burst: int = 8,
    seed: int = 21,
    size: tuple[int, int] = (960, 640),
) -> list[PeopleFrame]:
    """Write group and moving-subject bursts as EXIF-stamped JPEGs plus labels.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = datetime(2026, 10, 3, 16, 20, 0)
    frames: list[PeopleFrame] = []
    idx = 0
    group: Literal["group", "moving"] = "group"
    moving: Literal["group", "moving"] = "moving"
    scenes = [group] * n_group + [moving] * n_moving
    order = rng.permutation(len(scenes))
    spec = SceneSpec(seed=0, kind="portrait")
    for b, j in enumerate(order):
        scene = scenes[int(j)]
        burst = people_burst(int(rng.integers(1 << 30)), scene, frames_per_burst, size)
        for k, (rgb, variant, truth, victim) in enumerate(burst):
            name = f"IMG_{idx:04d}.jpg"
            when = t + timedelta(milliseconds=95 * k)
            _write_jpeg(out_dir / name, rgb, when, spec)
            frames.append(PeopleFrame(name, b, scene, variant, variant == "hero",
                                      PEOPLE_FLAWS.get(variant), when.isoformat(), tuple(truth), victim))  # fmt: skip
            idx += 1
        t += timedelta(seconds=int(rng.integers(30, 120)))
    (out_dir / "labels.json").write_text(json.dumps([asdict(f) for f in frames], indent=2))
    return frames


def load_people_labels(path: Path) -> list[PeopleFrame]:
    rows = json.loads(Path(path).read_text())
    return [
        PeopleFrame(
            **{**r, "faces": tuple(FaceTruth(**{**f, "box": tuple(f["box"])}) for f in r["faces"])}
        )
        for r in rows
    ]
