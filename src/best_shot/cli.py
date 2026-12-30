"""Command line interface: cull, video, eval, train-prefs, demo, benchmark, models, cache."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .cache import FeatureCache, default_cache_path
from .cluster import ClusterConfig
from .ingest import IngestError, has_ffmpeg
from .pipeline import (
    CullConfig,
    CullResult,
    cull_photos,
    cull_video,
    export_stills,
    write_xmp_sidecars,
)
from .preference import PreferenceModel, load_labels, train
from .quality import QUALITY_VERSION
from .selector import SelectConfig

_TTY = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text


GREEN, YELLOW, RED, DIM, BOLD = "32", "33", "31", "2", "1"
BEST_LISTED = 12  # sets listed in the terminal summary; the JSON report has all


def _progress(enabled: bool) -> Any:
    if not enabled or not sys.stderr.isatty():
        return None

    def report(stage: str, done: int, total: int) -> None:
        width = 28
        fill = int(width * done / max(total, 1))
        sys.stderr.write(f"\r  {stage:8s} [{'#' * fill}{'.' * (width - fill)}] {done}/{total}")
        if done == total:
            sys.stderr.write("\n")
        sys.stderr.flush()

    return report


# --------------------------------------------------------------------------- shared options


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("best-shot-out"),
        help="output folder (default: ./best-shot-out)",
    )
    p.add_argument(
        "--top", type=int, default=12, help="portfolio / storyboard size chosen by MMR (default 12)"
    )
    p.add_argument(
        "--diversity",
        type=float,
        default=0.7,
        help="MMR lambda: 1 = pure quality, 0 = pure diversity",
    )
    p.add_argument(
        "--picks-per-group", type=int, default=1, help="hero frames kept per burst or shot"
    )
    p.add_argument("--min-score", type=float, default=0.45, help="minimum score for a pick")
    p.add_argument(
        "--prefs", type=Path, help="personal preference model from 'best-shot train-prefs'"
    )
    p.add_argument(
        "--prefs-weight", type=float, default=0.5, help="blend weight of the personal model (0-1)"
    )
    p.add_argument("--embedding", default="spectral",
                   help="spectral (default), torchvision[:resnet18|mobilenet_v3_small|convnext_tiny], clip[:ViT-B-32]")  # fmt: skip
    p.add_argument(
        "--clip-aesthetic",
        action="store_true",
        help="add CLIP zero-shot aesthetic score (needs --embedding clip)",
    )
    p.add_argument(
        "--analysis-size", type=int, default=1024, help="long side used for analysis (default 1024)"
    )
    p.add_argument(
        "--workers", type=int, default=0, help="analysis threads (default: min(8, CPUs))"
    )
    p.add_argument("--faces", default="auto", choices=["auto", "landmarker", "lightweight", "opencv", "mediapipe"],
                   help="face detector: auto uses the trained detector when best-shot[detect] is "
                        "installed, else the built-in heuristic")  # fmt: skip
    p.add_argument("--no-faces", action="store_true",
                   help="skip face, eye and expression analysis (landscapes, objects)")  # fmt: skip
    p.add_argument("--cache", type=Path, help=f"cache file (default {default_cache_path()})")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the feature cache")
    p.add_argument("--no-gallery", action="store_true", help="skip the HTML contact sheet")
    p.add_argument(
        "--json", action="store_true", help="print the report JSON to stdout instead of a summary"
    )
    p.add_argument("-q", "--quiet", action="store_true")


def _config(a: argparse.Namespace, **extra: Any) -> CullConfig:
    if a.clip_aesthetic and not a.embedding.startswith("clip"):
        raise SystemExit("--clip-aesthetic needs --embedding clip")
    sel = SelectConfig(picks_per_cluster=a.picks_per_group, portfolio_k=a.top, mmr_lambda=a.diversity,
                       min_pick_score=a.min_score, preference_alpha=a.prefs_weight)  # fmt: skip
    return CullConfig(analysis_side=a.analysis_size, workers=a.workers, embedding=a.embedding,
                      clip_aesthetic=a.clip_aesthetic, use_cache=not a.no_cache, cache_path=a.cache,
                      faces=a.faces, use_faces=not a.no_faces, select=sel, **extra)  # fmt: skip


def _load_prefs(a: argparse.Namespace) -> PreferenceModel | None:
    return PreferenceModel.load(a.prefs) if a.prefs else None


def _write_outputs(result: CullResult, a: argparse.Namespace) -> dict[str, Path]:
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    paths = {"report": out / "report.json"}
    paths["report"].write_text(json.dumps(result.to_report(), indent=1))
    if not a.no_gallery:
        from .gallery import write_gallery

        paths["gallery"] = write_gallery(result, out / "gallery.html")
    return paths


def _summary(result: CullResult, paths: dict[str, Path], quiet: bool) -> None:
    if quiet:
        return
    c = result.counts()
    t = result.timings
    unit = "shots" if result.kind == "video" else "groups"
    print(_c(f"best-shot {__version__}", BOLD), _c(f"· {result.source}", DIM))
    print(f"  {c['frames']} frames in {c['clusters']} {unit}   "
          f"{_c(str(c['pick']) + ' picks', GREEN)}  {_c(str(c['maybe']) + ' maybes', YELLOW)}  "
          f"{_c(str(c['reject']) + ' rejects', RED)}   {t['total']:.2f}s total")  # fmt: skip
    if result.cache_stats:
        cs = result.cache_stats
        hits, misses = cs["hits"], cs["misses"]
        rate = hits / max(1, hits + misses)
        print(_c(f"  cache: {rate:.0%} hit rate ({hits} hits, {misses} misses)", DIM))
    if result.skipped:
        print(_c(f"  skipped {len(result.skipped)} file(s):", YELLOW))
        for path, why in result.skipped[:5]:
            print(_c(f"   {path.name}: {why}", DIM))
    reasons = result.reason_counts()
    if reasons:
        top = ", ".join(f"{k} x{v}" for k, v in list(reasons.items())[:6])
        print(_c(f"  reasons: {top}", DIM))
    keepers = sorted(result.keepers().values(), key=lambda f: f.decision.cluster)
    if keepers:
        print(_c(f"  best of each set ({len(keepers)}):", BOLD))
        for f in keepers[:BEST_LISTED]:
            mark = _c("*", GREEN if f.decision.decision == "pick" else YELLOW)
            print(f"   {mark} {f.record.id:<40} {_c(result.why(f), DIM)}")
        if len(keepers) > BEST_LISTED:
            print(_c(f"   ... {len(keepers) - BEST_LISTED} more in the JSON report", DIM))
    if result.preference_notes:
        print("  your taste: " + "; ".join(result.preference_notes[:3]))
    label = "storyboard" if result.kind == "video" else "portfolio"
    print(_c(f"  {label} (MMR):", BOLD))
    for f in result.portfolio:
        d = f.decision
        extra = f"t={f.record.video_time:.2f}s" if f.record.video_time is not None else ""
        eyes = f"  {d.eyes_label}" if d.eyes_label else ""
        print(f"   #{d.portfolio_rank:<2} {f.record.id:<40} score {d.score:.2f}  {extra}{eyes}")
    for k, p in paths.items():
        print(_c(f"  {k}: {p}", DIM))


# --------------------------------------------------------------------------- commands


def cmd_cull(a: argparse.Namespace) -> int:
    cfg = _config(a, recursive=not a.no_recursive, hash_mode="full" if a.full_hash else "fast",
                  cluster=ClusterConfig(burst_window_s=a.burst_window))  # fmt: skip
    result = cull_photos(a.folder, cfg, _load_prefs(a), _progress(not a.quiet))
    paths = _write_outputs(result, a)
    if a.xmp or a.dry_run:
        res = write_xmp_sidecars(result, a.xmp_style, dry_run=a.dry_run, backup=not a.no_backup)
        n = {k: sum(r.action == k for r in res) for k in ("create", "update", "unchanged")}
        verb = "would write" if a.dry_run else "wrote"
        if not a.quiet and not a.json:
            print(
                f"  xmp: {verb} {n['create']} new, {n['update']} merged, {n['unchanged']} unchanged ({a.xmp_style} naming)"
            )
    if a.json:
        print(json.dumps(result.to_report(), indent=1))
    else:
        _summary(result, paths, a.quiet)
    return 0


def cmd_video(a: argparse.Namespace) -> int:
    cfg = _config(a, sample_fps=a.fps, video_side=a.max_side)
    result = cull_video(a.file, cfg, _load_prefs(a), _progress(not a.quiet))
    paths = _write_outputs(result, a)
    if not a.no_stills:
        stills = export_stills(result, a.out / "stills", "picks" if a.all_picks else "portfolio")
        paths["stills"] = a.out / "stills"
        if not a.quiet and not a.json:
            print(_c(f"  exported {len(stills)} full-resolution stills", DIM))
    if a.json:
        print(json.dumps(result.to_report(), indent=1))
    else:
        _summary(result, paths, a.quiet)
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    data = json.loads(a.picks.read_text())
    report = json.loads(a.report.read_text()) if a.report else None
    frames = load_labels(data, report)
    if a.only_user:
        user_ids = {p["id"] for p in data.get("picks", []) if p.get("source") == "user"}
        frames = [f for f in frames if f.id in user_ids]
    model = train(frames, l2=a.l2, pairwise=not a.no_pairwise)
    model.save(a.out)
    m = model.metrics
    print(
        _c(f"trained on {m['n_frames']} frames ({m['n_keep']} keep / {m['n_reject']} reject)", BOLD)
    )

    def fmt(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1%}"

    print(
        f"  cross-validated within-burst ranking accuracy: {fmt(m['cv_pairwise_accuracy'])} (chance 50%)"
    )
    print(f"  cross-validated keep/reject AUC: {fmt(m['cv_auc'])}   accuracy {fmt(m['cv_accuracy'])} "
          f"(majority baseline {fmt(m['baseline_accuracy'])})")  # fmt: skip
    for line in model.explain(top=a.explain):
        print("  - " + line)
    print(_c(f"  saved {a.out}; use it with: best-shot cull <dir> --prefs {a.out}", DIM))
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    from . import synth
    from .gallery import write_gallery

    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(_c("best-shot demo", BOLD), _c(f"· writing into {out}", DIM))
    frames = synth.make_shoot(
        out / "shoot", n_bursts=a.bursts, frames_per_burst=5, n_singles=2, seed=a.seed
    )
    print(
        f"  synthesised a {len(frames)}-frame shoot (bokeh portraits, macro, landscapes; 7 kinds of flaw)"
    )
    cfg = CullConfig(cache_path=out / "cache.sqlite", faces="lightweight",
                    select=SelectConfig(portfolio_k=8))  # fmt: skip
    result = cull_photos(out / "shoot", cfg, progress=_progress(True))
    (out / "report.json").write_text(json.dumps(result.to_report(), indent=1))
    write_gallery(result, out / "gallery.html")
    write_xmp_sidecars(result, "darktable")

    truth = {f.file: f for f in frames}
    bursts = [c for c in result.clusters if len(c) >= 3]
    hits = sum(any(result.frames[m].decision.decision == "pick" and truth[result.frames[m].record.id].variant == "hero"
                   for m in c.members) for c in bursts)  # fmt: skip
    print(f"  culled in {result.timings['total']:.2f}s: {result.counts()['pick']} picks, "
          f"burst hero found in {hits}/{len(bursts)} bursts")  # fmt: skip

    # Learn a "photographer" who keeps the ground-truth heroes, then re-rank with it.
    from .preference import LabeledFrame

    labeled = [LabeledFrame(f.record.id, f.analysis.features, truth[f.record.id].is_best, str(f.decision.cluster))
               for f in result.frames]  # fmt: skip
    model = train(labeled)
    model.save(out / "prefs.json")
    print("  learned preference model (prefs.json):")
    for line in model.explain(top=3):
        print("    - " + line)

    if a.people_bursts > 0:
        people = synth.make_people_shoot(out / "people", n_group=a.people_bursts,
                                         n_moving=max(1, a.people_bursts // 2), seed=a.seed)  # fmt: skip
        pres = cull_photos(out / "people", cfg)
        (out / "people-report.json").write_text(json.dumps(pres.to_report(), indent=1))
        write_gallery(pres, out / "people.html")
        ptruth = {f.file: f for f in people}
        n_b = len({f.burst for f in people})
        heroes = 0
        for b in range(n_b):
            ms = [k for k, f in enumerate(pres.frames) if ptruth[f.record.id].burst == b]
            best = max(ms, key=lambda k: pres.frames[k].decision.score)
            heroes += int(ptruth[pres.frames[best].record.id].is_best)
        blinks = pres.reason_counts().get("blink_detected", 0)
        print(f"  group bursts: {len(people)} frames, hero (everyone's eyes open) found in "
              f"{heroes}/{n_b} bursts, {blinks} blinks caught -> {out / 'people.html'}")  # fmt: skip

    if not a.no_video and has_ffmpeg():
        synth.make_video(out / "clip.mp4", seed=a.seed)
        vres = cull_video(out / "clip.mp4", cfg)
        (out / "video-report.json").write_text(json.dumps(vres.to_report(), indent=1))
        write_gallery(vres, out / "video.html")
        stills = export_stills(vres, out / "stills")
        print(
            f"  video: {len(vres.clusters)} shots -> {len(stills)} hero stills in {vres.timings['total']:.2f}s"
        )
    elif not a.no_video:
        print(_c("  (skipping video: ffmpeg not found)", DIM))

    if a.figures:
        from .viz import run_benchmark, summarize

        summary = run_benchmark(out / "figures", n_scenes=12)
        for line in summarize(summary):
            print("  " + line)
    print(
        _c(
            f"  done in {time.perf_counter() - t0:.1f}s. open {out / 'gallery.html'} and press ? for shortcuts",
            BOLD,
        )
    )
    return 0


def cmd_benchmark(a: argparse.Namespace) -> int:
    from .viz import run_benchmark, summarize

    summary = run_benchmark(a.out, n_scenes=a.scenes)
    for line in summarize(summary):
        print(line)
    print(f"figures and benchmark.json written to {a.out}")
    return 0


def cmd_models(a: argparse.Namespace) -> int:
    from . import models

    for spec in models.MODELS.values():
        if a.action == "fetch":
            path = models.model_path(spec.name)
            print(f"{spec.name:<16} {spec.bytes / 1e6:5.1f} MB  {path}")
            continue
        try:
            status = str(models.model_path(spec.name, fetch=False))
        except models.ModelUnavailable:
            status = "not downloaded"
        print(f"{spec.name:<16} {spec.bytes / 1e6:5.1f} MB  {spec.license:<10} {status}")
    return 0


def _int_range(lo: int, hi: int | None) -> Any:
    def parse(text: str) -> int:
        value = int(text)
        if value < lo or (hi is not None and value > hi):
            bound = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
            raise argparse.ArgumentTypeError(f"must be {bound}, got {value}")
        return value

    return parse


def cmd_eval(a: argparse.Namespace) -> int:
    from .evaluate import evaluate

    cfg = CullConfig(workers=a.workers, use_cache=not a.no_cache, cache_path=a.cache, faces=a.faces)
    t0 = time.perf_counter()
    m = evaluate(a.photos, a.out, cfg, per_set=a.per_set, seed=a.seed, limit=a.limit)
    if a.quiet:
        return 0
    lo, hi = m["top1_ci95"]
    if m["reused_sets"]:
        print(f"reusing {m['sets']} test set(s) in {a.out}")
    print(f"{m['sets']} sets in {time.perf_counter() - t0:.1f}s")
    print(f"kept the original  {m['top1']:.0%}  (95% CI {lo:.0%}-{hi:.0%})")
    print(f"  sharpest frame   {m['baseline_sharpest']:.0%}")
    print(f"  random frame     {m['baseline_random']:.0%}")
    print(f"original beats each copy  {m['pairwise']:.0%}")
    named = ", ".join(f"{d} {v:.0%}" for d, v in m["reason_recall"].items() if v is not None)
    print(f"defect named in the reasons: {named}")
    sheet = " (see misses.jpg)" if m["misses"] else ""
    print(f"{len(m['misses'])} misses{sheet}; details in {a.out / 'metrics.json'}")
    return 0


def cmd_cache(a: argparse.Namespace) -> int:
    with FeatureCache(a.cache) as cache:
        if a.action == "info":
            print(json.dumps(cache.info(), indent=2))
        elif a.action == "clear":
            cache.clear()
            print(f"cleared {cache.path}")
        else:
            current = [("quality", f"{QUALITY_VERSION}@{s}") for s in a.keep_sizes]
            current += [("focus_map", v) for _, v in current] + [
                ("saliency", v) for _, v in current
            ]
            info = cache.info()
            keep_other = [(e["extractor"], e["version"]) for e in info["extractors"]
                          if e["extractor"] not in ("quality", "focus_map", "saliency")]  # fmt: skip
            n = cache.prune(current + keep_other)
            print(f"pruned {n} stale rows from {cache.path}")
    return 0


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="best-shot",
        description="Tiebreak: keep the best frame of every set of similar photos, with a reason for each.",
    )
    p.add_argument("--version", action="version", version=f"best-shot {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("cull", help="cull a folder of photos")
    c.add_argument("folder", type=Path)
    _add_common(c)
    c.add_argument("--xmp", action="store_true", help="write XMP sidecars next to the photos")
    c.add_argument("--xmp-style", choices=["darktable", "lightroom"], default="darktable",
                   help="sidecar naming: IMG.jpg.xmp (darktable) or IMG.xmp (Lightroom)")  # fmt: skip
    c.add_argument("--dry-run", action="store_true", help="show what sidecars would be written")
    c.add_argument(
        "--no-backup", action="store_true", help="do not keep .xmp.bak copies when merging"
    )
    c.add_argument(
        "--burst-window", type=float, default=2.0, help="seconds between frames of one burst"
    )
    c.add_argument("--no-recursive", action="store_true")
    c.add_argument(
        "--full-hash", action="store_true", help="hash every byte instead of size + head/tail"
    )
    c.set_defaults(func=cmd_cull)

    v = sub.add_parser("video", help="pick hero stills and a storyboard from a video")
    v.add_argument("file", type=Path)
    _add_common(v)
    v.add_argument("--fps", type=float, default=4.0, help="analysis sampling rate (default 4)")
    v.add_argument(
        "--max-side", type=int, default=640, help="decode size for analysis (default 640)"
    )
    v.add_argument(
        "--no-stills", action="store_true", help="do not export full-resolution JPEG stills"
    )
    v.add_argument(
        "--all-picks", action="store_true", help="export every shot hero, not just the storyboard"
    )
    v.set_defaults(func=cmd_video)

    e = sub.add_parser("eval", help="measure picks on copies of your photos with known defects")
    e.add_argument("photos", type=Path, help="a folder of photos, or of burst folders")
    e.add_argument("--out", type=Path, required=True, help="where the test sets and metrics go")
    e.add_argument("--per-set", type=_int_range(1, 6), default=4,
                   help="defective copies per photo, 1 to 6 (default 4)")  # fmt: skip
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--limit", type=_int_range(1, None), help="use at most this many photos")
    e.add_argument("--faces", default="auto",
                   choices=["auto", "landmarker", "lightweight", "opencv", "mediapipe"])  # fmt: skip
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--cache", type=Path, help=f"cache file (default {default_cache_path()})")
    e.add_argument("--no-cache", action="store_true")
    e.add_argument("-q", "--quiet", action="store_true")
    e.set_defaults(func=cmd_eval)

    t = sub.add_parser("train-prefs", help="learn your taste from gallery picks")
    t.add_argument("picks", type=Path, help="picks.json exported from the gallery")
    t.add_argument("--report", type=Path, help="report.json, if the picks lack inline features")
    t.add_argument("-o", "--out", type=Path, default=Path("prefs.json"))
    t.add_argument("--l2", type=float, default=1.0, help="regularisation strength")
    t.add_argument(
        "--no-pairwise", action="store_true", help="disable within-burst pairwise examples"
    )
    t.add_argument(
        "--only-user", action="store_true", help="train only on labels you changed yourself"
    )
    t.add_argument("--explain", type=int, default=5, help="how many learned preferences to print")
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("demo", help="synthesise a shoot and a video, then run everything")
    d.add_argument("-o", "--out", type=Path, default=Path("best-shot-demo"))
    d.add_argument("--bursts", type=int, default=8)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--no-video", action="store_true")
    d.add_argument("--people-bursts", type=int, default=4,
                   help="rendered group-photo bursts (blinks, mid-word mouths); 0 to skip")  # fmt: skip
    d.add_argument(
        "--figures",
        action="store_true",
        help="also render the benchmark figures (needs matplotlib)",
    )
    d.set_defaults(func=cmd_demo)

    b = sub.add_parser("benchmark", help="reproduce the README figures and benchmark.json")
    b.add_argument("-o", "--out", type=Path, default=Path("docs/assets"))
    b.add_argument("--scenes", type=int, default=24)
    b.set_defaults(func=cmd_benchmark)

    m = sub.add_parser("models", help="list or download the detector model files")
    m.add_argument("action", choices=["list", "fetch"])
    m.set_defaults(func=cmd_models)

    k = sub.add_parser("cache", help="inspect or maintain the feature cache")
    k.add_argument("action", choices=["info", "prune", "clear"])
    k.add_argument("--cache", type=Path, default=None)
    k.add_argument(
        "--keep-sizes", type=int, nargs="*", default=[1024], help="analysis sizes to keep on prune"
    )
    k.set_defaults(func=cmd_cache)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (IngestError, FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        # RuntimeError covers FaceBackendUnavailable, ModelUnavailable and BackendUnavailable.
        print(f"best-shot: error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        return 130


def legacy_main(argv: Sequence[str] | None = None) -> int:
    """The `burstpick` command from before the rename; removed in 0.4."""
    print(
        "burstpick has been renamed to best-shot; this alias will be removed in 0.4.",
        file=sys.stderr,
    )
    return main(argv)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
