"""Real-photo evaluation: does the tool keep the clean frame, and say why the rest lost?

Preference labels need several blind human raters, so this measures what can be measured
without them. Each real photo becomes a small set: the original plus copies with one
known, visible defect each (defocus, motion blur, under- or over-exposure, sensor noise,
heavy JPEG). The original is the right keeper by construction, and every copy has a known
reason it should lose. Reported:

* **top-1**: the keeper is the original (with a bootstrap 95 % interval),
* **pairwise**: the original outranks each copy,
* **reason recall** per defect: a losing copy's reasons name its defect,
* the same top-1 for two simple baselines (sharpest frame; random frame).

Run it with `best-shot eval PHOTOS --out DIR`. PHOTOS is a folder of photos, or of folders
whose middle frame is used. Everything it writes stays in DIR.
"""

from __future__ import annotations

import io
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .imageops import ByteArray, FloatArray, disk_kernel, fft_convolve, motion_kernel, to_float
from .ingest import IMAGE_EXTS, IngestError, require_decoder
from .pipeline import CullConfig, cull_photos

DEFECTS: dict[str, frozenset[str]] = {
    # defect -> reason codes that count as naming it
    "defocus": frozenset({"soft_subject", "misfocus", "softer_than_keeper", "softer_than_burst",
                          "soft_face", "soft_animal"}),
    "motion": frozenset({"motion_blur", "face_motion_blur", "softer_than_keeper",
                         "softer_than_burst", "soft_subject"}),
    "under": frozenset({"underexposed", "crushed_shadows", "darker_than_keeper"}),
    "over": frozenset({"overexposed", "clipped_highlights", "brighter_than_keeper"}),
    "noise": frozenset({"softer_than_keeper", "noisy", "soft_subject"}),
    "jpeg": frozenset({"softer_than_keeper", "soft_subject", "jpeg_artifacts"}),
}  # fmt: skip
EVAL_SIDE = 1600


def _srgb_to_linear(x: FloatArray) -> FloatArray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _linear_to_srgb(x: FloatArray) -> FloatArray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)


def degrade(rgb: ByteArray, defect: str, rng: np.random.Generator) -> ByteArray:
    """One visible, realistic defect, scaled to the image size."""
    img = to_float(rgb)
    side = max(img.shape[:2])
    if defect == "defocus":
        out = fft_convolve(img, disk_kernel(side * rng.uniform(0.004, 0.008)))
    elif defect == "motion":
        out = fft_convolve(
            img, motion_kernel(side * rng.uniform(0.012, 0.025), rng.uniform(0, 180))
        )
    elif defect in ("under", "over"):
        ev = rng.uniform(1.3, 2.0) * (-1 if defect == "under" else 1)
        out = _linear_to_srgb(_srgb_to_linear(img) * 2.0**ev)
    elif defect == "noise":
        sigma = rng.uniform(0.05, 0.08)
        out = img + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    elif defect == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(
            buf, "JPEG", quality=int(rng.integers(6, 12))
        )
        return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    else:
        raise ValueError(f"unknown defect {defect!r}")
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


@dataclass
class EvalSet:
    name: str
    folder: Path
    original: str
    copies: dict[str, str] = field(default_factory=dict)  # file -> defect


def build_sets(
    sources: Sequence[Path], out: Path, per_set: int = 4, seed: int = 0
) -> list[EvalSet]:
    """Write one folder per source: the original and per_set defective copies, under
    shuffled names so file order says nothing about which is which."""
    rng = np.random.default_rng(seed)
    shuffle = random.Random(seed)
    sets: list[EvalSet] = []
    out.mkdir(parents=True, exist_ok=True)
    for k, src in enumerate(sources):
        require_decoder(src)
        try:
            with Image.open(src) as im:
                pil = (ImageOps.exif_transpose(im) or im).convert("RGB")
        except (OSError, ValueError) as exc:
            raise IngestError(f"cannot read {src}: {exc}") from exc
        pil.thumbnail((EVAL_SIDE, EVAL_SIDE), Image.Resampling.LANCZOS)
        rgb = np.asarray(pil, dtype=np.uint8)
        folder = out / f"set{k:03d}"
        folder.mkdir(exist_ok=True)
        defects = shuffle.sample(sorted(DEFECTS), per_set)
        names = [f"{shuffle.getrandbits(32):08x}.jpg" for _ in range(per_set + 1)]
        es = EvalSet(src.stem, folder, names[0])
        Image.fromarray(rgb).save(folder / names[0], quality=95)
        for name, d in zip(names[1:], defects, strict=True):
            if d == "jpeg":  # the file itself is the low-quality copy, as a forwarded photo is
                Image.fromarray(rgb).save(folder / name, quality=int(rng.integers(6, 12)))
            else:
                Image.fromarray(degrade(rgb, d, rng)).save(folder / name, quality=95)
            es.copies[name] = d
        sets.append(es)
    (out / "labels.json").write_text(
        json.dumps(
            [
                {
                    "name": s.name,
                    "folder": s.folder.name,
                    "original": s.original,
                    "copies": s.copies,
                }
                for s in sets
            ],
            indent=1,
        )
    )
    return sets


def bootstrap_ci(hits: Sequence[bool], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not hits:
        return (0.0, 0.0)
    a = np.asarray(hits, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), (n, len(a)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


Ranker = Callable[[EvalSet], tuple[list[str], dict[str, list[str]]]]


def score_sets(sets: Sequence[EvalSet], rank: Ranker) -> dict[str, Any]:
    """rank(set) -> (file names best-first, reasons per file)."""
    top1: list[bool] = []
    pairwise: list[bool] = []
    named: dict[str, list[bool]] = {d: [] for d in DEFECTS}
    misses: list[dict[str, Any]] = []
    for s in sets:
        order, reasons = rank(s)
        top1.append(order[0] == s.original)
        pos = {f: i for i, f in enumerate(order)}
        for f, d in s.copies.items():
            pairwise.append(pos[s.original] < pos[f])
            named[d].append(bool(DEFECTS[d].intersection(reasons.get(f, []))))
        if order[0] != s.original:
            misses.append({"set": s.name, "folder": s.folder.name, "original": s.original,
                           "kept": order[0],
                           "kept_defect": s.copies.get(order[0]),
                           "original_reasons": reasons.get(s.original, [])})  # fmt: skip
    lo, hi = bootstrap_ci(top1)
    return {
        "sets": len(sets),
        "top1": float(np.mean(top1)) if top1 else 0.0,
        "top1_ci95": [lo, hi],
        "pairwise": float(np.mean(pairwise)) if pairwise else 0.0,
        "reason_recall": {d: (float(np.mean(v)) if v else None) for d, v in named.items()},
        "misses": misses,
    }


def _is_photo(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")


def pick_sources(root: Path) -> list[Path]:
    """The middle photo of each sub-folder (one per burst), plus every photo directly in root."""
    out: list[Path] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        frames = sorted(p for p in d.iterdir() if _is_photo(p))
        if frames:
            out.append(frames[len(frames) // 2])
    out += sorted(p for p in root.iterdir() if _is_photo(p))
    return out


def load_sets(out: Path) -> list[EvalSet]:
    rows = json.loads((out / "labels.json").read_text())
    return [EvalSet(r["name"], out / r["folder"], r["original"], dict(r["copies"])) for r in rows]


def misses_sheet(metrics: dict[str, Any], out: Path, path: Path, tile: int = 220) -> Path | None:
    """One row per miss: the original, then the copy that was kept instead."""
    misses = metrics["misses"]
    if not misses:
        path.unlink(missing_ok=True)  # never leave an earlier run's sheet behind
        return None
    pad, label = 8, 18
    rows: list[tuple[str, list[tuple[Image.Image, str]]]] = []
    for m in misses:
        pair = []
        for name, caption in (
            (m["original"], "original"),
            (m["kept"], f"kept: {m['kept_defect']}"),
        ):
            with Image.open(out / m["folder"] / name) as im:
                pair.append((ImageOps.contain(im.convert("RGB"), (tile, tile)), caption))
        rows.append((m["set"], pair))
    height = pad + sum(label + max(t.height for t, _ in pair) + pad for _, pair in rows)
    sheet = Image.new("RGB", (2 * tile + 3 * pad, height), "#111")
    draw = ImageDraw.Draw(sheet)
    y = pad
    for name, pair in rows:
        for col, (thumb, caption) in enumerate(pair):
            x = pad + col * (tile + pad)
            draw.text((x, y + 2), f"{name[:24]}  {caption}", fill="#ddd")
            sheet.paste(thumb, (x, y + label))
        y += label + max(t.height for t, _ in pair) + pad
    sheet.save(path, quality=90)
    return path


def evaluate(
    photos: Path,
    out: Path,
    config: CullConfig,
    per_set: int = 4,
    seed: int = 0,
    limit: int | None = None,
) -> dict[str, Any]:
    """Build (or reuse) the defect sets in out, rank each one, and write metrics.json.

    Sets are reused when out already holds sets built from the same photos and settings;
    out holding sets built any other way is an error, so numbers never mix.
    """
    if not photos.is_dir():
        raise ValueError(f"{photos} is not a folder: point eval at a folder of photos")
    settings = {"photos": str(photos.resolve()), "per_set": per_set, "seed": seed, "limit": limit}
    reused = (out / "labels.json").exists()
    if reused:
        saved = out / "settings.json"
        if saved.exists() and json.loads(saved.read_text()) != settings:
            raise ValueError(
                f"{out} already holds test sets built from other photos or settings "
                f"({saved.read_text().strip()}); use a new --out"
            )
        sets = load_sets(out)
    else:
        sources = pick_sources(photos)
        random.Random(seed).shuffle(sources)
        if not sources:
            raise FileNotFoundError(f"no photos found in {photos}")
        sets = build_sets(sources[:limit] if limit else sources, out, per_set=per_set, seed=seed)
        (out / "settings.json").write_text(json.dumps(settings))
    ranked: dict[Path, tuple[list[str], list[str], dict[str, list[str]]]] = {}
    for s in sets:
        res = cull_photos(s.folder, config)
        best = sorted(res.frames, key=lambda f: (not f.decision.best, -f.decision.score))
        sharp = sorted(res.frames, key=lambda f: -f.analysis.features.get("subject_sharpness", 0.0))
        ranked[s.folder] = (
            [f.record.source.name for f in best],
            [f.record.source.name for f in sharp],
            {f.record.source.name: list(f.decision.reasons) for f in res.frames},
        )
    metrics = score_sets(sets, lambda s: (ranked[s.folder][0], ranked[s.folder][2]))
    metrics["baseline_sharpest"] = score_sets(sets, lambda s: (ranked[s.folder][1], {}))["top1"]
    metrics["baseline_random"] = 1.0 / (1 + max((len(s.copies) for s in sets), default=0))
    metrics["reused_sets"] = reused
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    misses_sheet(metrics, out, out / "misses.jpg")
    return metrics
