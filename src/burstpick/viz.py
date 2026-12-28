"""Benchmark harness and README figures (needs the 'figures' extra: matplotlib).

Everything is generated from the procedural shoots in synth.py, so the numbers are
reproducible on any machine: "framecull benchmark" re-creates docs/assets/*.png and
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
    """Pairwise and top-1 accuracy of naive Laplacian vs framecull on focus flaws."""
    rng = np.random.default_rng(seed)
    pair = {m: {f: 0 for f in FOCUS_FLAWS} for m in ("naive", "framecull")}
    top1 = {"naive": 0, "framecull": 0}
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
            rows.append({"scene": s, "variant": v, "naive": vals[v][0], "framecull": vals[v][1],
                         "subject_sharpness": rep.features["subject_sharpness"]})  # fmt: skip
        for k, m in enumerate(("naive", "framecull")):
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
    cfg = CullConfig(cache_path=cache)
    t = time.perf_counter()
    cold = cull_photos(shoot, cfg)
    t_cold = time.perf_counter() - t
    t = time.perf_counter()
    warm = cull_photos(shoot, cfg)
    t_warm = time.perf_counter() - t
    t = time.perf_counter()
    cull_photos(shoot, CullConfig(use_cache=False, workers=1))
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
    res = cull_video(clip, CullConfig(use_cache=False))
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
    with tempfile.TemporaryDirectory(prefix="framecull-bench-") as tmp:
        work = Path(work_dir) if work_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        focus = focus_benchmark(n_scenes)
        cull_stats, cold = culling_benchmark(work)
        video = video_benchmark(work)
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
        "culling": cull_stats,
        "video": video,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


# --------------------------------------------------------------------------- figures


def _plt() -> Any:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise RuntimeError("figures need matplotlib: pip install 'framecull[figures]'") from exc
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
            + f"\nframecull sharpness: {rep.scores['sharpness']:.2f}",
            color=GOOD if ok else BAD, fontsize=9.5, linespacing=1.5,
        )  # fmt: skip
    ax = fig.add_subplot(gs[:, 2])
    labels = [*FOCUS_FLAWS, "top-1"]
    naive = [focus["pairwise_accuracy"]["naive"][f] for f in FOCUS_FLAWS] + [
        focus["top1_accuracy"]["naive"]
    ]
    ours = [focus["pairwise_accuracy"]["framecull"][f] for f in FOCUS_FLAWS] + [
        focus["top1_accuracy"]["framecull"]
    ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.2, naive, 0.36, color=NAIVE, label="naive Laplacian variance")
    b2 = ax.bar(x + 0.2, ours, 0.36, color=ACCENT, label="framecull bokeh-aware")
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
    return [
        f"focus top-1: framecull {f['top1_accuracy']['framecull']:.0%} vs naive {f['top1_accuracy']['naive']:.0%}",
        f"burst hero top-1: {c['hero_top1']:.0%} (naive {c['naive_hero_top1']:.0%}), cluster ARI {c['cluster_ari']:.3f}",
        f"throughput: cold {c['cold_images_per_s']:.0f} img/s, cached {c['warm_images_per_s']:.0f} img/s",
        f"video: {v['duration_s']:.0f}s {v['resolution']} -> {v['shots']} shots in {v['timings_s']['total']:.2f}s",
    ]
