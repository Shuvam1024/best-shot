"""Benchmark harness and README figures (needs the 'figures' extra: matplotlib).

Everything is generated from the procedural shoots in synth.py, so the numbers are
reproducible on any machine: "best-shot benchmark" re-creates docs/assets/*.png and
docs/benchmark.json.
"""

from __future__ import annotations

import io
import json
import platform
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import synth
from .cluster import adjusted_rand_index, labels_from_clusters
from .imageops import ByteArray, FloatArray, to_float, to_uint8
from .pipeline import CullConfig, CullResult, cull_photos, cull_video
from .quality import analyze, focus_heatmap_rgb

FOCUS_FLAWS = ("soft", "motion", "misfocus", "deep_soft")
BG = "#0b0c0f"
FG = "#e8e6e1"
MUTED = "#8b8f98"
ACCENT = "#ff8a3d"
NAIVE = "#5b6b8c"
GOOD = "#3ddc84"
BAD = "#ff5d5d"


# --------------------------------------------------------------------------- benchmark


def focus_benchmark(
    n_scenes: int = 24, seed: int = 2026, size: tuple[int, int] = (768, 512)
) -> dict[str, Any]:
    """Pairwise and top-1 accuracy of naive Laplacian vs best-shot on focus flaws."""
    rng = np.random.default_rng(seed)
    pair = {m: {f: 0 for f in FOCUS_FLAWS} for m in ("naive", "best-shot")}
    top1 = {"naive": 0, "best-shot": 0}
    rows: list[dict[str, Any]] = []
    for s in range(n_scenes):
        spec = synth.SceneSpec(
            seed=int(rng.integers(1, 1 << 30)), kind="portrait" if s % 2 == 0 else "flower",
            width=size[0], height=size[1], subject_x=float(rng.choice([1 / 3, 2 / 3])),
            scale=float(rng.uniform(0.85, 1.1)), hue=float(rng.uniform(0.2, 0.45)),
        )  # fmt: skip
        layers = synth.build_layers(spec)
        vals: dict[str, tuple[float, float]] = {}
        for v in ("hero", *FOCUS_FLAWS):
            img = synth.apply_variant(layers, v, np.random.default_rng(s * 31 + len(vals)))
            rep = analyze(img)
            vals[v] = (rep.features["naive_laplacian"], rep.scores["sharpness"])
            rows.append({"scene": s, "variant": v, "naive": vals[v][0], "best-shot": vals[v][1],
                         "subject_sharpness": rep.features["subject_sharpness"]})  # fmt: skip
        for k, m in enumerate(("naive", "best-shot")):
            for f in FOCUS_FLAWS:
                pair[m][f] += int(vals["hero"][k] > vals[f][k])
            top1[m] += int(max(vals, key=lambda v, k=k: vals[v][k]) == "hero")  # type: ignore[misc]
    return {
        "scenes": n_scenes,
        "pairwise_accuracy": {m: {f: c / n_scenes for f, c in d.items()} for m, d in pair.items()},
        "top1_accuracy": {m: c / n_scenes for m, c in top1.items()},
        "rows": rows,
    }


def culling_benchmark(
    work: Path, n_bursts: int = 10, seed: int = 11
) -> tuple[dict[str, Any], CullResult]:
    shoot = work / "shoot"
    frames = synth.make_shoot(shoot, n_bursts=n_bursts, frames_per_burst=5, n_singles=3, seed=seed)
    cache = work / "bench-cache.sqlite"
    cfg = CullConfig(cache_path=cache, faces="lightweight")
    t = time.perf_counter()
    cold = cull_photos(shoot, cfg)
    t_cold = time.perf_counter() - t
    t = time.perf_counter()
    warm = cull_photos(shoot, cfg)
    t_warm = time.perf_counter() - t
    t = time.perf_counter()
    cull_photos(shoot, CullConfig(use_cache=False, workers=1, faces="lightweight"))
    t_single = time.perf_counter() - t

    truth = {f.file: f for f in frames}
    ids = [f.record.id for f in cold.frames]
    burst_truth = [truth[i].burst for i in ids]
    ari = adjusted_rand_index(burst_truth, labels_from_clusters(cold.clusters, len(ids)))
    hits = naive_hits = total = 0
    for b in range(n_bursts):
        members = [k for k, i in enumerate(ids) if truth[i].burst == b]
        if not members:
            continue
        total += 1
        picks = [k for k in members if cold.frames[k].decision.decision == "pick"]
        hits += int(bool(picks) and truth[ids[picks[0]]].variant == "hero")
        naive_best = max(members, key=lambda k: cold.frames[k].analysis.features["naive_laplacian"])
        naive_hits += int(truth[ids[naive_best]].variant == "hero")
    n = len(ids)
    stats = {
        "images": n,
        "bursts": n_bursts,
        "cluster_ari": ari,
        "hero_top1": hits / max(total, 1),
        "naive_hero_top1": naive_hits / max(total, 1),
        "cold_seconds": t_cold,
        "warm_seconds": t_warm,
        "single_thread_seconds": t_single,
        "cold_images_per_s": n / t_cold,
        "warm_images_per_s": n / t_warm,
        "single_thread_images_per_s": n / t_single,
        "workers": cfg.n_workers(),
        "reasons": cold.reason_counts(),
    }
    _ = warm
    return stats, cold


def video_benchmark(work: Path, seed: int = 5) -> dict[str, Any]:
    clip = work / "clip.mp4"
    synth.make_video(clip, seed=seed, size=(1280, 720), fps=24, shots=4, seconds_per_shot=3.0)
    res = cull_video(clip, CullConfig(use_cache=False, faces="lightweight"))
    v = res.video
    assert v is not None
    return {
        "resolution": "1280x720",
        "duration_s": v.info.duration,
        "decoded_frames": v.decoded,
        "candidates": len(res.frames),
        "shots": len(v.shots),
        "hero_stills": len(res.portfolio),
        "timings_s": res.timings,
    }


def run_benchmark(
    out_dir: Path, n_scenes: int = 24, work_dir: Path | None = None
) -> dict[str, Any]:
    """Run all benchmarks, write figures and benchmark.json into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="best-shot-bench-") as tmp:
        work = Path(work_dir) if work_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        focus = focus_benchmark(n_scenes)
        cull_stats, cold = culling_benchmark(work)
        video = video_benchmark(work)
        people, presult = people_benchmark(work)
        fig_group_burst(presult, people, out_dir / "group_burst_ranking.png")
        fig_detector_accuracy(people, out_dir / "detector_accuracy_benchmark.png")
        fig_contact_sheet(cold, out_dir / "burst_culling_contact_sheet.png")
        fig_bokeh_vs_naive(focus, out_dir / "bokeh_vs_naive_sharpness.png")
        fig_throughput(cull_stats, video, out_dir / "throughput_and_cache_benchmark.png")
    summary = {
        "machine": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "focus": {k: v for k, v in focus.items() if k != "rows"},
        "people": people,
        "culling": cull_stats,
        "video": video,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


# --------------------------------------------------------------------------- people benchmark


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "tp": tp, "fp": fp, "fn": fn}  # fmt: skip


def _auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def people_benchmark(
    work: Path, n_group: int = 8, n_moving: int = 4, frames_per_burst: int = 8, seed: int = 21
) -> tuple[dict[str, Any], CullResult]:
    """Detector accuracy and group-burst hero ranking on rendered people bursts.

    Every burst has exactly one hero (everyone's eyes open, natural expressions, sharp,
    well framed) and one controlled flaw per other frame, so every number below is
    checked against ground truth rather than eyeballed.
    """
    shoot = work / "people"
    labels = synth.make_people_shoot(shoot, n_group, n_moving, frames_per_burst, seed=seed)
    t = time.perf_counter()
    # Synthetic faces are drawn for the built-in heuristic; trained detectors are
    # measured on real photos instead (eval/).
    full = cull_photos(shoot, CullConfig(use_cache=False, faces="lightweight"))
    t_full = time.perf_counter() - t
    t = time.perf_counter()
    plain = cull_photos(shoot, CullConfig(use_cache=False, use_faces=False))
    t_plain = time.perf_counter() - t
    truth = {f.file: f for f in labels}
    ids = [fr.record.id for fr in full.frames]
    plain_idx = {fr.record.id: k for k, fr in enumerate(plain.frames)}

    det_tp = det_fp = det_fn = 0
    blink = [0, 0, 0]
    half = [0, 0, 0]
    speech = [0, 0, 0]
    state_ok = state_n = 0
    open_true: list[float] = []
    open_closed: list[float] = []
    for k, i in enumerate(ids):
        fr, lab = full.frames[k], truth[i]
        faces = fr.analysis.people.faces if fr.analysis.people else []
        used: set[int] = set()
        for ft in lab.faces:
            best, bj = 0.0, -1
            for j, fa in enumerate(faces):
                o = _iou(ft.box, fa.detection.box)
                if j not in used and o > best:
                    best, bj = o, j
            if bj < 0 or best < 0.3:
                det_fn += 1
                continue
            used.add(bj)
            det_tp += 1
            fa = faces[bj]
            for acc, pred, real in (
                (blink, fa.blinking, ft.blink),
                (half, fa.half_open, ft.half_blink),
                (speech, fa.expression.mid_speech, ft.mid_speech),
            ):
                acc[0] += int(pred and real)
                acc[1] += int(pred and not real)
                acc[2] += int(real and not pred)
            if abs(ft.yaw) < 0.3 and fa.eye_open is not None:
                real_state = "blink" if ft.blink else "half" if ft.half_blink else "open"
                pred_state = "blink" if fa.blinking else "half" if fa.half_open else "open"
                state_ok += int(real_state == pred_state)
                state_n += 1
                (open_closed if ft.blink else open_true if real_state == "open" else []).append(
                    fa.eye_open
                )
        det_fp += len(faces) - len(used)

    bursts = sorted({f.burst for f in labels})
    hits = {"best-shot": 0, "no_faces": 0, "naive": 0}
    reason_hit: dict[str, list[int]] = {}
    motion_pos: list[float] = []
    motion_neg: list[float] = []
    for b in bursts:
        members = [k for k, i in enumerate(ids) if truth[i].burst == b]
        hero = next(k for k in members if truth[ids[k]].is_best)
        best = max(members, key=lambda k: full.frames[k].decision.score)
        hits["best-shot"] += int(best == hero)
        pm = [plain_idx[ids[k]] for k in members]
        pbest = max(pm, key=lambda k: plain.frames[k].decision.score)
        hits["no_faces"] += int(plain.frames[pbest].record.id == ids[hero])
        nbest = max(members, key=lambda k: full.frames[k].analysis.features["naive_laplacian"])
        hits["naive"] += int(nbest == hero)
        for k in members:
            lab, d = truth[ids[k]], full.frames[k].decision
            m = d.scores.get("motion", 0.0)
            (motion_pos if lab.variant == "motion" else motion_neg).append(m)
            if lab.flaw:
                reason_hit.setdefault(lab.variant, [0, 0])
                reason_hit[lab.variant][0] += int(lab.flaw in d.reasons)
                reason_hit[lab.variant][1] += 1
    n = len(ids)
    stats = {
        "images": n,
        "bursts": len(bursts),
        "group_bursts": n_group,
        "moving_bursts": n_moving,
        "faces": det_tp + det_fn,
        "face_detection": _f1(det_tp, det_fp, det_fn),
        "blink": _f1(*blink),
        "half_blink": _f1(*half),
        "mid_speech": _f1(*speech),
        "eye_state_accuracy": state_ok / max(state_n, 1),
        "eye_state_faces": state_n,
        "open_score_open_eyes": float(np.mean(open_true)) if open_true else float("nan"),
        "open_score_blinks": float(np.mean(open_closed)) if open_closed else float("nan"),
        "motion_auc": _auc(motion_pos, motion_neg),
        "hero_top1": {k: v / len(bursts) for k, v in hits.items()},
        "flaw_explained": {k: v[0] / v[1] for k, v in sorted(reason_hit.items())},
        "seconds_with_faces": t_full,
        "seconds_without_faces": t_plain,
        "images_per_s_with_faces": n / t_full,
    }
    return stats, full


def _frame_image(f: Any, side: int) -> ByteArray:
    """The frame itself, downscaled (sharper than the gallery thumbnail)."""
    try:
        with Image.open(f.record.source) as src:
            im = src.convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)
    except (OSError, ValueError):
        return _thumb(f)


def _face_boxes(ax: Any, f: Any, w: int, h: int) -> None:
    from matplotlib.patches import Rectangle

    if f.analysis.people is None:
        return
    for fa in f.analysis.people.faces:
        x, y, bw, bh = fa.detection.box
        c = BAD if fa.blinking else "#f5c542" if fa.half_open else GOOD
        ax.add_patch(
            Rectangle((x * w, y * h), bw * w, bh * h, fill=False, edgecolor=c, linewidth=2)
        )


def fig_group_burst(result: CullResult, stats: dict[str, Any], path: Path) -> Path:
    """One group burst ranked best to worst, with per-face eye state and reasons."""
    plt = _plt()
    groups = [c for c in result.clusters if len(c) >= 6]

    def interest(c: Any) -> tuple[int, int, int]:
        top = list(c.members)[:8]
        reasons = {r for m in top for r in result.frames[m].decision.reasons}
        crowd = sum(1 for m in top if result.frames[m].analysis.features.get("n_faces", 0) >= 3)
        return (int("blink_detected" in reasons), crowd, len(reasons))

    cluster = max(groups, key=interest)
    members = sorted(cluster.members, key=lambda m: result.frames[m].decision.cluster_rank)[:8]
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.15], hspace=0.42, wspace=0.1)
    colors = {"pick": GOOD, "maybe": "#f5c542", "reject": BAD}
    for col, m in enumerate(members):
        f = result.frames[m]
        d = f.decision
        img = _frame_image(f, 720)
        ax = fig.add_subplot(gs[col // 4, col % 4])
        ax.imshow(img)
        _face_boxes(ax, f, img.shape[1], img.shape[0])
        for k in (1, 2):
            ax.axvline(img.shape[1] * k / 3, color="#ffffff30", lw=0.8, ls="--")
            ax.axhline(img.shape[0] * k / 3, color="#ffffff30", lw=0.8, ls="--")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(colors[d.decision])
            s.set_linewidth(3)
        ax.text(0.03, 0.95, f"#{col + 1} {d.decision.upper()}", transform=ax.transAxes, va="top",
                fontsize=10, fontweight="bold", color=colors[d.decision],
                bbox={"facecolor": "#000000aa", "edgecolor": "none", "pad": 3})  # fmt: skip
        eyes = d.eyes_label or "no faces"
        ecol = BAD if "blinking" in eyes else FG
        ax.set_title(eyes, fontsize=12, color=ecol, fontweight="bold")
        expr = d.scores.get("expression")
        sub = f"score {d.score:.2f}  ·  blur {d.scores.get('motion', 0.0):.2f}"
        if expr is not None:
            sub = f"expr {expr:.2f}  ·  " + sub
        reasons = [
            r.replace("_", " ") for r in d.reasons if r not in ("burst_runner_up", "low_score")
        ]
        ax.set_xlabel(
            sub + "\n" + (", ".join(reasons[:2]) or "burst hero"), color=MUTED, fontsize=10
        )
    a1 = fig.add_subplot(gs[2, 0:2])
    h = stats["hero_top1"]
    names = [
        "naive sharpness\n(Laplacian variance)",
        "best-shot\nwithout faces",
        "best-shot\nfaces + eyes + expression",
    ]
    vals = [h["naive"], h["no_faces"], h["best-shot"]]
    bars = a1.barh(names, vals, color=[NAIVE, "#8a6a4a", ACCENT])
    for b, v in zip(bars, vals, strict=True):
        a1.text(
            v + 0.015,
            b.get_y() + b.get_height() / 2,
            f"{v:.0%}",
            va="center",
            color=FG,
            fontweight="bold",
        )
    a1.set_xlim(0, 1.12)
    a1.invert_yaxis()
    a1.set_title(
        f"Picks the true hero frame\n({stats['bursts']} bursts, {stats['images']} frames)",
        color=FG,
        fontsize=11,
    )
    a1.grid(axis="x", color="#1d2027")
    a1.set_axisbelow(True)
    a2 = fig.add_subplot(gs[2, 2:4])
    fe = stats["flaw_explained"]
    keys = list(fe)
    a2.barh([k.replace("_", " ") for k in keys], [fe[k] for k in keys], color=GOOD)
    for y, k in enumerate(keys):
        a2.text(fe[k] + 0.015, y, f"{fe[k]:.0%}", va="center", color=FG)
    a2.set_xlim(0, 1.15)
    a2.invert_yaxis()
    a2.set_title("Flawed frames whose flaw is named\nin best-shot's reasons", color=FG, fontsize=11)
    a2.grid(axis="x", color="#1d2027")
    a2.set_axisbelow(True)
    fig.suptitle("One group burst, ranked best to worst: blinks, half-blinks and mid-word mouths sink a frame",
                 fontsize=14, color=FG, fontweight="bold", y=0.995)  # fmt: skip
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_detector_accuracy(stats: dict[str, Any], path: Path) -> Path:
    plt = _plt()
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3}
    )
    rows = [("face detection", stats["face_detection"]), ("blink", stats["blink"]),
            ("half-blink", stats["half_blink"]), ("mid-speech mouth", stats["mid_speech"])]  # fmt: skip
    y = np.arange(len(rows))
    hgt = 0.26
    for off, key, col in ((-hgt, "precision", NAIVE), (0.0, "recall", GOOD), (hgt, "f1", ACCENT)):
        vals = [r[1][key] for r in rows]
        a1.barh(y + off, vals, height=hgt, color=col, label=key)
        for yy, v in zip(y + off, vals, strict=True):
            a1.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=8.5, color=FG)
    a1.set_yticks(y, [r[0] for r in rows])
    a1.set_xlim(0, 1.13)
    a1.invert_yaxis()
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, labelcolor=FG, ncol=3)
    a1.set_title(
        f"Per-face detectors vs ground truth ({stats['faces']} faces)", color=FG, fontsize=11
    )
    a1.grid(axis="x", color="#1d2027")
    a1.set_axisbelow(True)
    names = ["eye state\n(open / half / closed)", "motion-blur\nranking AUC"]
    vals = [stats["eye_state_accuracy"], stats["motion_auc"]]
    bars = a2.bar(names, vals, color=[GOOD, ACCENT], width=0.55)
    for b, v in zip(bars, vals, strict=True):
        a2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.0%}" if b is bars[0] else f"{v:.3f}",
                ha="center", color=FG, fontweight="bold")  # fmt: skip
    a2.set_ylim(0, 1.15)
    a2.set_title(
        f"Open eyes score {stats['open_score_open_eyes']:.2f} on average, blinks {stats['open_score_blinks']:.2f}",
        color=FG, fontsize=11,
    )  # fmt: skip
    a2.grid(axis="y", color="#1d2027")
    a2.set_axisbelow(True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- figures


def _plt() -> Any:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise RuntimeError("figures need matplotlib: pip install 'best-shot[figures]'") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#2a2d35", "font.size": 10.5, "axes.titleweight": "bold",
        "font.family": "DejaVu Sans",
    })  # fmt: skip
    return plt


def _thumb(f: Any) -> ByteArray:
    return np.asarray(Image.open(io.BytesIO(f.analysis.thumb_jpeg)).convert("RGB"), dtype=np.uint8)


def _overlay(img: ByteArray, fmap: FloatArray, alpha: float = 0.6) -> FloatArray:
    from .quality import QualityReport

    rep = QualityReport(
        features={}, focus_map=fmap.astype(np.float32), saliency=fmap, scores={"x": 0.0}
    )
    heat = focus_heatmap_rgb(rep, (img.shape[1], img.shape[0]))
    base = to_float(img) * 0.45
    out: FloatArray = np.clip(base * (1 - alpha) + heat * alpha + base * alpha * 0.4, 0, 1).astype(
        np.float32
    )
    return out


def fig_contact_sheet(result: CullResult, path: Path) -> Path:
    plt = _plt()
    bursts = [c for c in result.clusters if c.kind == "burst" and len(c) >= 5]
    cluster = max(
        bursts, key=lambda c: len({r for m in c.members for r in result.frames[m].decision.reasons})
    )
    members = sorted(cluster.members, key=lambda m: result.frames[m].decision.cluster_rank)[:5]
    fig, axes = plt.subplots(2, len(members), figsize=(3.3 * len(members), 5.6))
    colors = {"pick": GOOD, "maybe": "#f5c542", "reject": BAD}
    for col, m in enumerate(members):
        f = result.frames[m]
        d = f.decision
        img = _thumb(f)
        for row, pic in enumerate((img, _overlay(img, f.analysis.focus_map))):
            ax = axes[row, col]
            ax.imshow(pic)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_edgecolor(colors[d.decision] if row == 0 else "#2a2d35")
                s.set_linewidth(3 if row == 0 else 1)
        top = axes[0, col]
        top.text(0.03, 0.95, d.decision.upper(), transform=top.transAxes, va="top", fontsize=10, fontweight="bold",
                 color=colors[d.decision], bbox={"facecolor": "#000000aa", "edgecolor": "none", "pad": 3})  # fmt: skip
        top.set_title(
            f"score {d.score:.2f}   sharp {d.scores['sharpness']:.2f}", fontsize=10, color=FG
        )
        reasons = (
            ", ".join(r.replace("_", " ") for r in d.reasons if r != "burst_runner_up")
            or "burst hero"
        )
        axes[1, col].set_xlabel(reasons, color=MUTED, fontsize=9.5)
    axes[0, 0].set_ylabel("frames", color=MUTED)
    axes[1, 0].set_ylabel("focus heatmap", color=MUTED)
    fig.suptitle("One burst, culled: the sharp, well exposed frame wins, every reject explains itself",
                 fontsize=13, color=FG, fontweight="bold")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fig_bokeh_vs_naive(focus: dict[str, Any], path: Path) -> Path:
    plt = _plt()
    spec = synth.SceneSpec(seed=4242, kind="portrait", width=768, height=512, subject_x=2 / 3)
    layers = synth.build_layers(spec)
    hero = synth.apply_variant(layers, "hero", np.random.default_rng(1))
    back = synth.apply_variant(layers, "misfocus", np.random.default_rng(2))
    rh, rb = analyze(hero), analyze(back)

    fig = plt.figure(figsize=(14, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35], hspace=0.28, wspace=0.12)
    for col, (img, rep, name) in enumerate(((hero, rh, "Subject in focus, creamy bokeh"),
                                             (back, rb, "Back-focused: background sharp"))):  # fmt: skip
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(img)
        ax.set_title(name, color=FG, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax2 = fig.add_subplot(gs[1, col])
        ax2.imshow(_overlay(to_uint8(img), rep.focus_map))
        ax2.set_xticks([])
        ax2.set_yticks([])
        ok = col == 0
        ax2.set_xlabel(
            f"naive Laplacian (log var): {rep.features['naive_laplacian']:+.2f}"
            + ("  (lower)" if ok else "  (higher: fooled)")
            + f"\nbest-shot sharpness: {rep.scores['sharpness']:.2f}",
            color=GOOD if ok else BAD, fontsize=9.5, linespacing=1.5,
        )  # fmt: skip
    ax = fig.add_subplot(gs[:, 2])
    labels = [*FOCUS_FLAWS, "top-1"]
    naive = [focus["pairwise_accuracy"]["naive"][f] for f in FOCUS_FLAWS] + [
        focus["top1_accuracy"]["naive"]
    ]
    ours = [focus["pairwise_accuracy"]["best-shot"][f] for f in FOCUS_FLAWS] + [
        focus["top1_accuracy"]["best-shot"]
    ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.2, naive, 0.36, color=NAIVE, label="naive Laplacian variance")
    b2 = ax.bar(x + 0.2, ours, 0.36, color=ACCENT, label="best-shot bokeh-aware")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height() * 100:.0f}",
                    ha="center", fontsize=7, color=FG)  # fmt: skip
    ax.set_xticks(
        x, [lab.replace("_", "\n") if lab != "deep_soft" else "uniformly\nsoft" for lab in labels]
    )
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(
        f"How often the in-focus frame ranks above each flaw\n({focus['scenes']} synthetic scenes)",
        color=FG,
        fontsize=11,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, labelcolor=FG)
    ax.grid(axis="y", color="#1d2027")
    ax.set_axisbelow(True)
    fig.suptitle(
        "Bokeh-aware subject sharpness vs. naive Laplacian variance",
        fontsize=14,
        color=FG,
        fontweight="bold",
    )
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_throughput(cull: dict[str, Any], video: dict[str, Any], path: Path) -> Path:
    plt = _plt()
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.35}
    )
    names = ["cold, 1 thread", f"cold, {cull['workers']} threads", "cached re-cull"]
    vals = [
        cull["single_thread_images_per_s"],
        cull["cold_images_per_s"],
        cull["warm_images_per_s"],
    ]
    bars = a1.barh(names, vals, color=[NAIVE, ACCENT, GOOD])
    a1.set_xscale("log")
    for b, v in zip(bars, vals, strict=True):
        a1.text(v * 1.08, b.get_y() + b.get_height() / 2, f"{v:,.0f} img/s", va="center", color=FG)
    a1.set_xlim(1, max(vals) * 6)
    speed = cull["warm_images_per_s"] / cull["cold_images_per_s"]
    a1.set_title(f"Photo culling: {cull['images']} JPEGs (768x512)\ncached re-cull is {speed:,.0f}x faster",
                 color=FG, fontsize=11)  # fmt: skip
    a1.invert_yaxis()
    a1.grid(axis="x", color="#1d2027", which="both")
    a1.set_axisbelow(True)

    t = video["timings_s"]
    stages = [("decode + shot detection", t.get("decode", 0.0), NAIVE), ("focus & quality analysis", t.get("analyze", 0.0), ACCENT),
              ("embed + cluster + MMR", t.get("embed", 0.0) + t.get("cluster", 0.0) + t.get("select", 0.0), GOOD)]  # fmt: skip
    left = 0.0
    for name, v, c in stages:
        a2.barh([0], [v], left=left, color=c, label=f"{name}: {v * 1000:,.0f} ms")
        left += v
    a2.set_yticks([])
    a2.set_xlabel("seconds")
    a2.set_xlim(0, left * 1.15)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, labelcolor=FG)
    a2.set_title(
        f"Video hero frames: {video['duration_s']:.0f} s {video['resolution']} clip\n"
        f"{video['shots']} shots -> {video['hero_stills']} hero stills in {left:.2f} s",
        color=FG, fontsize=11,
    )  # fmt: skip
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def summarize(summary: dict[str, Any]) -> Sequence[str]:
    f, c, v = summary["focus"], summary["culling"], summary["video"]
    p = summary.get("people")
    lines = []
    if p:
        h = p["hero_top1"]
        lines += [
            f"group-burst hero top-1: best-shot {h['best-shot']:.0%} vs no-faces {h['no_faces']:.0%} vs naive {h['naive']:.0%}",
            f"faces: detection F1 {p['face_detection']['f1']:.2f}, blink F1 {p['blink']['f1']:.2f}, "
            f"eye state {p['eye_state_accuracy']:.0%}, motion AUC {p['motion_auc']:.3f}",
        ]
    return [
        *lines,
        f"focus top-1: best-shot {f['top1_accuracy']['best-shot']:.0%} vs naive {f['top1_accuracy']['naive']:.0%}",
        f"burst hero top-1: {c['hero_top1']:.0%} (naive {c['naive_hero_top1']:.0%}), cluster ARI {c['cluster_ari']:.3f}",
        f"throughput: cold {c['cold_images_per_s']:.0f} img/s, cached {c['warm_images_per_s']:.0f} img/s",
        f"video: {v['duration_s']:.0f}s {v['resolution']} -> {v['shots']} shots in {v['timings_s']['total']:.2f}s",
    ]
