"""End-to-end orchestration: ingest -> analyse (cached) -> cluster -> select -> report.

Analysis runs in a thread pool (Pillow decoding and NumPy release the GIL). Each frame's
features, focus map, saliency, hashes, thumbnail and embedding are cached by content
hash, so a second cull of the same shoot only hashes files and reads SQLite rows.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from . import __version__
from .cache import FeatureCache
from .category import Category, frame_category, set_category, subject_box
from .cluster import Cluster, ClusterConfig, cluster_frames
from .embeddings import (
    EmbeddingBackend,
    OpenClipBackend,
    SpectralSpatialBackend,
    dhash,
    get_backend,
    phash,
)
from .faces import FACES_VERSION, FaceBackend, resolve_face_backend
from .imageops import ByteArray, FloatArray, fit_size, luma, to_float
from .ingest import (
    FrameRecord,
    HashMode,
    IngestError,
    VideoIngest,
    ingest_photos,
    ingest_video,
    load_image,
)
from .objective import edge_cut, horizon_tilt, jpeg_quality, region_sharpness
from .objects import Subject, resolve_subject_detector
from .people import NO_PEOPLE, PeopleReport, analyze_people
from .preference import PreferenceModel
from .quality import FEATURE_NAMES, QUALITY_VERSION, analyze, features_to_vector, vector_to_features
from .reasons import REASON_TEXT, sentence
from .selector import FrameDecision, SelectConfig, select
from .xmp import SidecarResult, SidecarStyle, XmpUpdate, write_sidecar

Progress = Callable[[str, int, int], None]


@dataclass
class CullConfig:
    analysis_side: int = 1024
    hash_mode: HashMode = "fast"
    recursive: bool = True
    workers: int = 0
    embedding: str = "spectral"
    faces: str = "auto"
    use_faces: bool = True
    # People and animal boxes from the trained detector (detect extra), when installed.
    use_subjects: bool = True
    clip_aesthetic: bool = False
    use_cache: bool = True
    cache_path: Path | None = None
    thumb_side: int = 480
    sample_fps: float = 4.0
    video_side: int = 640
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    select: SelectConfig = field(default_factory=SelectConfig)

    def n_workers(self) -> int:
        return self.workers if self.workers > 0 else min(8, os.cpu_count() or 2)


@dataclass
class FrameAnalysis:
    features: dict[str, float]
    focus_map: FloatArray
    saliency: FloatArray
    dhash: int
    phash: int
    thumb_jpeg: bytes
    embedding: FloatArray | None = None
    cached: bool = False
    people: PeopleReport | None = None
    subjects: list[Subject] = field(default_factory=list)

    @property
    def category(self) -> Category:
        faces = [f.detection.box for f in self.people.faces] if self.people else []
        return frame_category(faces, self.subjects)


@dataclass
class FrameResult:
    record: FrameRecord
    analysis: FrameAnalysis
    decision: FrameDecision


@dataclass
class CullResult:
    kind: Literal["photo", "video"]
    source: Path
    frames: list[FrameResult]
    clusters: list[Cluster]
    timings: dict[str, float]
    config: CullConfig
    embedding: str
    cache_stats: dict[str, Any] | None = None
    skipped: list[tuple[Path, str]] = field(default_factory=list)
    video: VideoIngest | None = None
    preference_notes: list[str] = field(default_factory=list)

    @property
    def portfolio(self) -> list[FrameResult]:
        ranked = [f for f in self.frames if f.decision.portfolio_rank is not None]
        return sorted(ranked, key=lambda f: f.decision.portfolio_rank or 0)

    def counts(self) -> dict[str, int]:
        c = Counter(f.decision.decision for f in self.frames)
        return {"frames": len(self.frames), "clusters": len(self.clusters), "pick": c["pick"],
                "maybe": c["maybe"], "reject": c["reject"], "portfolio": len(self.portfolio)}  # fmt: skip

    def _close_id(self, f: FrameResult) -> str | None:
        c = f.decision.close_to
        return None if c is None else self.frames[c].record.id

    def keepers(self) -> dict[int, FrameResult]:
        """The one frame each set keeps, by cluster id."""
        return {f.decision.cluster: f for f in self.frames if f.decision.best}

    def why(self, f: FrameResult) -> str:
        """One plain-English line: why this frame was kept, or what it lost to and why."""
        keeper = self.keepers().get(f.decision.cluster)
        name = keeper.record.id if keeper is not None and keeper is not f else None
        shared = keeper.decision.reasons if keeper is not None else []
        return sentence(f.decision.reasons, f.decision.best, name, keeper_reasons=shared)

    def reason_counts(self) -> dict[str, int]:
        return dict(Counter(r for f in self.frames for r in f.decision.reasons).most_common())

    def to_report(self) -> dict[str, Any]:
        cfg = asdict(self.config)
        cfg["cache_path"] = str(self.config.cache_path) if self.config.cache_path else None
        report: dict[str, Any] = {
            "tool": "best-shot",
            "version": __version__,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "kind": self.kind,
            "source": str(self.source),
            "embedding": self.embedding,
            "config": cfg,
            "counts": self.counts(),
            "reasons": self.reason_counts(),
            "timings_s": {k: round(v, 4) for k, v in self.timings.items()},
            "cache": self.cache_stats,
            "preference": self.preference_notes,
            "portfolio": [f.record.id for f in self.portfolio],
            "clusters": [
                {
                    "id": c.id,
                    "kind": c.kind,
                    "category": set_category([self.frames[m].analysis.category for m in c.members]),
                    "members": [self.frames[m].record.id for m in c.members],
                }
                for c in self.clusters
            ],
            "skipped": [{"path": str(p), "error": e} for p, e in self.skipped],
            "frames": [
                {**_frame_dict(f, self.clusters), "why": self.why(f), "close_to": self._close_id(f)}
                for f in self.frames
            ],
        }
        if self.video is not None:
            info = self.video.info
            report["video"] = {
                "width": info.width, "height": info.height, "fps": info.fps,
                "duration": info.duration, "codec": info.codec, "decoded_frames": self.video.decoded,
                "sample_fps": self.video.sample_fps,
                "shots": [{"start": round(a, 3), "end": round(b, 3)} for a, b in self.video.shots],
            }  # fmt: skip
        return report


def _frame_dict(f: FrameResult, clusters: Sequence[Cluster]) -> dict[str, Any]:
    d, r = f.decision, f.record
    return {
        "id": r.id,
        "path": str(r.source),
        "kind": r.kind,
        "content_hash": r.content_hash,
        "width": r.width,
        "height": r.height,
        "exif": r.exif.to_dict(),
        "video_time": r.video_time,
        "shot": r.shot,
        "cluster": d.cluster,
        "cluster_kind": clusters[d.cluster].kind,
        "cluster_rank": d.cluster_rank,
        "best": d.best,
        "decision": d.decision,
        "rating": d.rating,
        "label": d.label,
        "score": round(d.score, 4),
        "scores": {k: round(v, 4) for k, v in d.scores.items()},
        "preference": None if d.preference is None else round(d.preference, 4),
        "aesthetic": None if d.aesthetic is None else round(d.aesthetic, 4),
        "reasons": d.reasons,
        "reason_text": [REASON_TEXT.get(x, x) for x in d.reasons],
        "relative_sharpness": round(d.relative_sharpness, 4),
        "portfolio_rank": d.portfolio_rank,
        "dhash": f"{f.analysis.dhash:016x}",
        "features": {k: round(v, 5) for k, v in f.analysis.features.items()},
        "cached": f.analysis.cached,
        "eyes_label": d.eyes_label,
        "people_notes": d.people_notes,
        "faces": [fa.to_dict() for fa in f.analysis.people.faces] if f.analysis.people else [],
        "category": f.analysis.category,
        "subjects": [s.to_dict() for s in f.analysis.subjects],
    }


# --------------------------------------------------------------------------- analysis


def _thumb(img: ByteArray, side: int) -> bytes:
    pil = Image.fromarray(img)
    size = fit_size(pil.width, pil.height, side)
    if size != pil.size:
        pil = pil.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=84, optimize=True)
    return buf.getvalue()


class _Analyzer:
    def __init__(
        self,
        cfg: CullConfig,
        cache: FeatureCache | None,
        backend: EmbeddingBackend,
        faces: FaceBackend | None = None,
        subjects: Any = None,
    ) -> None:
        self.cfg = cfg
        self.subjects = subjects
        self.skey = f"subjects:{subjects.name}" if subjects is not None else ""
        self.sv = f"{subjects.version}@{cfg.analysis_side}" if subjects is not None else ""
        self.cache = cache
        self.backend = backend
        self.faces = faces
        self.pkey = f"people:{faces.name}" if faces else "people:none"
        self.pv = (
            f"{faces.version if faces else FACES_VERSION}+{QUALITY_VERSION}@{cfg.analysis_side}"
        )
        self.inline = isinstance(backend, SpectralSpatialBackend)
        side = cfg.analysis_side
        self.qv = f"{QUALITY_VERSION}@{side}"
        self.ev = f"{backend.version}@{side}"
        self.tv = f"t1@{cfg.thumb_side}"
        self.ekey = f"embed:{backend.name}"

    def __call__(self, rec: FrameRecord) -> tuple[FrameAnalysis, ByteArray | None]:
        c, key = self.cache, rec.content_hash
        vec = fm = sal = emb = thumb = None
        hashes: Any = None
        if c is not None:
            vec = c.get_array(key, "quality", self.qv)
            fm = c.get_array(key, "focus_map", self.qv)
            sal = c.get_array(key, "saliency", self.qv)
            hashes = c.get_json(key, "hashes", "h1")
            thumb = c.get_array(key, "thumb", self.tv)
            emb = c.get_array(key, self.ekey, self.ev)
        people: Any = None
        if self.faces is None:
            people = {"faces": [], "features": dict(NO_PEOPLE)}
        elif c is not None:
            people = c.get_json(key, self.pkey, self.pv)
        subj: Any = [] if self.subjects is None else None
        if self.subjects is not None and c is not None:
            subj = c.get_json(key, self.skey, self.sv)
        cached = all(v is not None for v in (vec, fm, sal, hashes, thumb, emb, people, subj))
        small: ByteArray | None = None
        if not cached:
            img = (
                rec.pixels
                if rec.pixels is not None
                else load_image(rec.source, self.cfg.analysis_side)
            )
            if vec is None or fm is None or sal is None:
                rep = analyze(img)
                vec, fm, sal = rep.vector(), rep.focus_map, rep.saliency
                if c is not None:
                    c.put_array(key, "quality", self.qv, vec)
                    c.put_array(key, "focus_map", self.qv, fm)
                    c.put_array(key, "saliency", self.qv, sal)
            if people is None and self.faces is not None:
                rep_p = analyze_people(img, self.faces, np.asarray(fm, dtype=np.float32))
                people = json.loads(rep_p.to_json())
                if c is not None:
                    c.put_json(key, self.pkey, self.pv, people)
            if subj is None and self.subjects is not None:
                subj = [x.to_dict() for x in self.subjects.detect(img)]
                if c is not None:
                    c.put_json(key, self.skey, self.sv, subj)
            if hashes is None:
                hashes = {"dhash": f"{dhash(img):016x}", "phash": f"{phash(img):016x}"}
                if c is not None:
                    c.put_json(key, "hashes", "h1", hashes)
            if thumb is None:
                thumb = np.frombuffer(_thumb(img, self.cfg.thumb_side), dtype=np.uint8)
                if c is not None:
                    c.put_array(key, "thumb", self.tv, thumb)
            if emb is None:
                if self.inline:
                    emb = self.backend.embed([img])[0]
                    if c is not None:
                        c.put_array(key, self.ekey, self.ev, emb)
                else:
                    pil = Image.fromarray(img)
                    pil.thumbnail((288, 288), Image.Resampling.BILINEAR)
                    small = np.asarray(pil, dtype=np.uint8)
        assert vec is not None and fm is not None and sal is not None and thumb is not None
        preport = PeopleReport.from_json(json.dumps(people))
        fa = FrameAnalysis(
            features={**vector_to_features(np.asarray(vec, dtype=np.float32)), **preport.features},
            focus_map=np.asarray(fm, dtype=np.float32),
            saliency=np.asarray(sal, dtype=np.float32),
            dhash=int(hashes["dhash"], 16),
            phash=int(hashes["phash"], 16),
            thumb_jpeg=bytes(np.asarray(thumb, dtype=np.uint8).tobytes()),
            embedding=None if emb is None else np.asarray(emb, dtype=np.float32),
            cached=cached,
            people=preport if self.faces is not None else None,
            subjects=[Subject.from_dict(x) for x in subj or []],
        )
        return fa, small


_HINTS_SHOWN: set[str] = set()


def _hint_once(hint: str | None) -> None:
    if hint and hint not in _HINTS_SHOWN:
        _HINTS_SHOWN.add(hint)
        print(f"best-shot: {hint}", file=sys.stderr)


def analyze_records(
    records: Sequence[FrameRecord],
    cfg: CullConfig,
    cache: FeatureCache | None,
    backend: EmbeddingBackend,
    progress: Progress | None = None,
    timings: dict[str, float] | None = None,
) -> list[FrameAnalysis]:
    faces = None
    if cfg.use_faces:
        faces, hint = resolve_face_backend(cfg.faces)
        _hint_once(hint)
    subjects = None
    if cfg.use_subjects:
        subjects, subject_hint = resolve_subject_detector()
        _hint_once(subject_hint)
    worker = _Analyzer(cfg, cache, backend, faces, subjects)
    t0 = time.perf_counter()
    results: list[tuple[FrameAnalysis, ByteArray | None]] = []
    with ThreadPoolExecutor(max_workers=cfg.n_workers()) as pool:
        for i, res in enumerate(pool.map(worker, records)):
            results.append(res)
            if progress:
                progress("analyze", i + 1, len(records))
    t1 = time.perf_counter()
    pending = [
        i for i, (fa, small) in enumerate(results) if fa.embedding is None and small is not None
    ]
    if pending:
        embs = backend.embed([results[i][1] for i in pending])  # type: ignore[misc]
        for i, e in zip(pending, embs, strict=True):
            results[i][0].embedding = e
            if cache is not None:
                cache.put_array(records[i].content_hash, worker.ekey, worker.ev, e)
    if cache is not None:
        cache.flush()
    if timings is not None:
        timings["analyze"] = t1 - t0
        timings["embed"] = time.perf_counter() - t1
    return [fa for fa, _ in results]


# --------------------------------------------------------------------------- cull


def _open_cache(cfg: CullConfig) -> FeatureCache | None:
    return FeatureCache(cfg.cache_path) if cfg.use_cache else None


def _finish(
    kind: Literal["photo", "video"],
    source: Path,
    records: list[FrameRecord],
    analyses: list[FrameAnalysis],
    cfg: CullConfig,
    backend: EmbeddingBackend,
    preference: PreferenceModel | None,
    timings: dict[str, float],
    groups: Sequence[int | None] | None,
) -> tuple[list[Cluster], list[FrameDecision]]:
    emb = (
        np.stack([a.embedding for a in analyses if a.embedding is not None])
        if analyses
        else np.zeros((0, backend.dim), dtype=np.float32)
    )
    aesthetic: list[float] | None = None
    if cfg.clip_aesthetic and isinstance(backend, OpenClipBackend) and len(emb):
        aesthetic = backend.score_prompts(emb).tolist()
        for a, s in zip(analyses, aesthetic, strict=True):
            a.features["aesthetic"] = float(s)
    t = time.perf_counter()
    clusters = cluster_frames(
        [r.timestamp for r in records], emb, [a.dhash for a in analyses], cfg.cluster, groups
    )
    timings["cluster"] = time.perf_counter() - t
    t = time.perf_counter()
    add_objective_features(analyses, clusters, records)
    people = [a.people for a in analyses] if cfg.use_faces else None
    decisions = select(
        [a.features for a in analyses], clusters, emb, cfg.select, preference, aesthetic, people
    )
    timings["select"] = time.perf_counter() - t
    return clusters, decisions


CATEGORY_CODE: dict[Category, float] = {"people": 0.0, "animal": 1.0, "scene": 2.0}


def add_objective_features(
    analyses: Sequence[FrameAnalysis],
    clusters: Sequence[Cluster],
    records: Sequence[FrameRecord] | None = None,
) -> None:
    """Category, subject-region focus, subject edge cuts and horizon tilt, per set.

    Every frame in a set is judged as the set's category, so a dog that leaves the frame in
    one shot is still judged against the dog in the others.
    """
    for c in clusters:
        cat = set_category([analyses[m].category for m in c.members])
        with_faces = sum(1 for m in c.members if analyses[m].features.get("n_faces", 0.0) >= 1)
        face_share = with_faces / max(1, len(c.members))
        for m in c.members:
            a = analyses[m]
            faces = [fa.detection.box for fa in a.people.faces] if a.people else []
            box = subject_box(cat, faces, a.subjects)
            feats = a.features
            feats["category_code"] = CATEGORY_CODE[cat]
            feats["set_face_share"] = face_share
            feats["region_sharpness"] = region_sharpness(a.focus_map, box)
            feats["region_edge_cut"] = float(cat == "animal" and edge_cut(box))
            tilt, strength = 0.0, 0.0
            if cat == "scene":
                thumb = np.asarray(Image.open(io.BytesIO(a.thumb_jpeg)).convert("RGB"))
                tilt, strength = horizon_tilt(luma(to_float(thumb)))
            feats["horizon_tilt"], feats["horizon_strength"] = tilt, strength
            src = records[m].source if records is not None else None
            still = records is not None and records[m].kind != "video"
            is_file = still and isinstance(src, Path) and src.is_file()
            feats["jpeg_quality"] = jpeg_quality(src) if is_file and src is not None else -1.0


def cull_photos(
    root: Path,
    config: CullConfig | None = None,
    preference: PreferenceModel | None = None,
    progress: Progress | None = None,
    backend: EmbeddingBackend | None = None,
) -> CullResult:
    """Cull a folder (or single file) of photos."""
    cfg = config or CullConfig()
    root = Path(root)
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    backend = backend or get_backend(cfg.embedding)
    records, skipped = ingest_photos(root, cfg.recursive, cfg.hash_mode)
    timings["ingest"] = time.perf_counter() - t_start
    if not records:
        why = "; ".join(sorted({reason for _, reason in skipped}))[:300]
        raise IngestError(f"no supported photos found under {root}" + (f" ({why})" if why else ""))
    cache = _open_cache(cfg)
    try:
        analyses = analyze_records(records, cfg, cache, backend, progress, timings)
        stats = None if cache is None else {**asdict(cache.stats), "path": str(cache.path)}
    finally:
        if cache is not None:
            cache.close()
    clusters, decisions = _finish(
        "photo", root, records, analyses, cfg, backend, preference, timings, None
    )
    timings["total"] = time.perf_counter() - t_start
    frames = [FrameResult(r, a, d) for r, a, d in zip(records, analyses, decisions, strict=True)]
    return CullResult("photo", root, frames, clusters, timings, cfg, backend.name, stats, skipped,
                      None, preference.explain() if preference else [])  # fmt: skip


def cull_video(
    path: Path,
    config: CullConfig | None = None,
    preference: PreferenceModel | None = None,
    progress: Progress | None = None,
    backend: EmbeddingBackend | None = None,
) -> CullResult:
    """Detect shots in a video and choose hero stills per shot plus an MMR storyboard."""
    cfg = config or CullConfig()
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    backend = backend or get_backend(cfg.embedding)
    vi = ingest_video(Path(path), cfg.sample_fps, cfg.video_side)
    timings["decode"] = time.perf_counter() - t_start
    cache = _open_cache(cfg)
    try:
        analyses = analyze_records(vi.frames, cfg, cache, backend, progress, timings)
        stats = None if cache is None else {**asdict(cache.stats), "path": str(cache.path)}
    finally:
        if cache is not None:
            cache.close()
    clusters, decisions = _finish(
        "video",
        Path(path),
        vi.frames,
        analyses,
        cfg,
        backend,
        preference,
        timings,
        [f.shot for f in vi.frames],
    )
    timings["total"] = time.perf_counter() - t_start
    frames = [FrameResult(r, a, d) for r, a, d in zip(vi.frames, analyses, decisions, strict=True)]
    return CullResult("video", Path(path), frames, clusters, timings, cfg, backend.name, stats, [],
                      vi, preference.explain() if preference else [])  # fmt: skip


# --------------------------------------------------------------------------- exports


def xmp_update_for(frame: FrameResult, clusters: Sequence[Cluster]) -> XmpUpdate:
    d = frame.decision
    c = clusters[d.cluster]
    tags = [d.decision, f"{c.kind}-{c.id:03d}"]
    if d.portfolio_rank is not None:
        tags.append("portfolio")
    if d.decision == "pick":
        tags.append("hero")
    tags += [f"reason/{r}" for r in d.reasons]
    fields = {
        "Score": f"{d.score:.4f}",
        "Sharpness": f"{d.scores['sharpness']:.4f}",
        "Exposure": f"{d.scores['exposure']:.4f}",
        "Composition": f"{d.scores['composition']:.4f}",
        "Color": f"{d.scores['color']:.4f}",
        "Reasons": ",".join(d.reasons),
        "Version": __version__,
    }
    return XmpUpdate(rating=d.rating, label=d.label, tags=tags, fields=fields)


def write_xmp_sidecars(
    result: CullResult,
    style: SidecarStyle = "darktable",
    dry_run: bool = False,
    backup: bool = True,
) -> list[SidecarResult]:
    if result.kind != "photo":
        raise ValueError("XMP sidecars are only written for photo culls")
    return [
        write_sidecar(f.record.source, xmp_update_for(f, result.clusters), style, dry_run, backup)
        for f in result.frames
    ]


def extract_still(video: Path, t: float, out: Path) -> Path:
    """Save one full-resolution frame at time t (seconds) as JPEG via ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise IngestError("ffmpeg not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
           "-q:v", "2", str(out)]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not out.exists():
        raise IngestError(f"could not extract still at {t:.2f}s: {proc.stderr.strip()[:200]}")
    return out


def export_stills(
    result: CullResult, out_dir: Path, which: Literal["portfolio", "picks"] = "portfolio"
) -> list[Path]:
    if result.kind != "video":
        raise ValueError("stills are exported from video culls")
    chosen = (
        result.portfolio
        if which == "portfolio"
        else [f for f in result.frames if f.decision.decision == "pick"]
    )
    paths = []
    for f in chosen:
        t = f.record.video_time or 0.0
        name = f"shot{(f.record.shot or 0) + 1:02d}_t{t:07.2f}.jpg"
        paths.append(extract_still(result.source, t, Path(out_dir) / name))
    return paths


def feature_names() -> tuple[str, ...]:
    return FEATURE_NAMES


def features_matrix(result: CullResult) -> FloatArray:
    return np.stack([features_to_vector(f.analysis.features) for f in result.frames])
