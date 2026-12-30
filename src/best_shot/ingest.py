"""Photo and video ingestion: discovery, EXIF, content hashing, decoding, shot detection.

Photos are decoded lazily (see :func:`load_image`) so a cache hit never pays for a decode.
Video frames are decoded once through an ffmpeg pipe (or OpenCV when requested), scaled
inside the decoder, and kept in memory as small RGB arrays.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from .imageops import ByteArray, fit_size

HEIF_EXTS = frozenset({".heic", ".heif"})  # iPhone and many Android cameras
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}) | HEIF_EXTS
HEIF_HINT = "HEIC photos need the pillow-heif package: pip install 'best-shot[heic]'"


def _enable_heif() -> bool:
    """Teach Pillow to open HEIC/HEIF when the optional pillow-heif package is installed."""
    try:
        module = importlib.import_module("pillow_heif")
    except ImportError:
        return False
    module.register_heif_opener()
    return True


HEIF_AVAILABLE = _enable_heif()


def require_decoder(path: Path) -> None:
    if path.suffix.lower() in HEIF_EXTS and not HEIF_AVAILABLE:
        raise IngestError(f"cannot read {path.name}: {HEIF_HINT}")


VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"})
HashMode = Literal["fast", "full"]
_CHUNK = 64 * 1024

# EXIF tag ids (TIFF/EXIF 2.32)
_MAKE, _MODEL, _ORIENTATION, _DATETIME = 271, 272, 274, 306
_EXIF_IFD = 0x8769
_EXPOSURE_TIME, _FNUMBER, _ISO = 33434, 33437, 34855
_DATETIME_ORIGINAL, _SUBSEC_ORIGINAL = 36867, 37521
_FOCAL_LENGTH, _LENS_MODEL = 37386, 42036


class IngestError(RuntimeError):
    """Raised when an input cannot be read at all."""


@dataclass(frozen=True)
class ExifInfo:
    timestamp: float | None = None
    camera: str | None = None
    lens: str | None = None
    focal_length: float | None = None
    aperture: float | None = None
    shutter: float | None = None
    iso: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

    @property
    def shutter_label(self) -> str | None:
        if self.shutter is None:
            return None
        if self.shutter >= 1:
            return f"{self.shutter:g}s"
        return f"1/{round(1 / self.shutter)}s"


@dataclass
class FrameRecord:
    """One analysable frame: a photo on disk or a decoded video frame."""

    id: str
    source: Path
    content_hash: str
    kind: Literal["photo", "video"]
    order: int
    exif: ExifInfo = field(default_factory=ExifInfo)
    width: int = 0
    height: int = 0
    video_time: float | None = None
    shot: int | None = None
    pixels: ByteArray | None = field(default=None, repr=False)

    @property
    def timestamp(self) -> float | None:
        if self.video_time is not None:
            return self.video_time
        return self.exif.timestamp


# --------------------------------------------------------------------------- photos


def scan_photos(root: Path, recursive: bool = True) -> list[Path]:
    """Return supported image files under root, sorted, skipping hidden entries."""
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTS else []
    if not root.is_dir():
        raise IngestError(f"no such directory: {root}")
    found: list[Path] = []
    walker = os.walk(root) if recursive else [(str(root), [], os.listdir(root))]
    for dirpath, dirnames, filenames in walker:
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in filenames:
            if name.startswith("."):
                continue
            p = Path(dirpath) / name
            if p.suffix.lower() in IMAGE_EXTS and p.is_file():
                found.append(p)
    return sorted(found)


def content_hash(path: Path, mode: HashMode = "fast") -> str:
    """SHA-256 content key. fast = size + first/last 64 KiB; full = every byte."""
    h = hashlib.sha256()
    size = path.stat().st_size
    h.update(f"{mode}:{size}:".encode())
    with path.open("rb") as fh:
        if mode == "full" or size <= 2 * _CHUNK:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        else:
            h.update(fh.read(_CHUNK))
            fh.seek(-_CHUNK, os.SEEK_END)
            h.update(fh.read(_CHUNK))
    return h.hexdigest()


def _ratio(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            return float(value[0]) / float(value[1]) if float(value[1]) else None
        out = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return out if np.isfinite(out) else None


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    if not isinstance(value, str):
        return None
    value = value.strip("\x00 ").strip()
    return value or None


def parse_exif_datetime(value: Any, subsec: Any = None) -> float | None:
    text = _text(value)
    if not text:
        return None
    try:
        ts = datetime.strptime(text[:19], "%Y:%m:%d %H:%M:%S").timestamp()
    except ValueError:
        return None
    sub = _text(subsec)
    if sub and sub.isdigit():
        ts += float(f"0.{sub}")
    return ts


def exif_from_image(img: Image.Image) -> ExifInfo:
    try:
        exif = img.getexif()
    except Exception:
        return ExifInfo()
    try:
        sub: Any = exif.get_ifd(_EXIF_IFD)
    except Exception:
        sub = {}
    make = _text(exif.get(_MAKE))
    model = _text(exif.get(_MODEL))
    camera = model if (not make or (model and model.startswith(make))) else f"{make} {model or ''}"
    ts = parse_exif_datetime(sub.get(_DATETIME_ORIGINAL), sub.get(_SUBSEC_ORIGINAL))
    if ts is None:
        ts = parse_exif_datetime(exif.get(_DATETIME))
    iso_raw = sub.get(_ISO)
    if isinstance(iso_raw, tuple | list):
        iso_raw = iso_raw[0] if iso_raw else None
    iso_val = _ratio(iso_raw)
    return ExifInfo(
        timestamp=ts,
        camera=camera.strip() if camera else None,
        lens=_text(sub.get(_LENS_MODEL)),
        focal_length=_ratio(sub.get(_FOCAL_LENGTH)),
        aperture=_ratio(sub.get(_FNUMBER)),
        shutter=_ratio(sub.get(_EXPOSURE_TIME)),
        iso=int(iso_val) if iso_val else None,
    )


def read_exif(path: Path) -> tuple[ExifInfo, int, int]:
    """Read EXIF and oriented pixel size without decoding pixel data."""
    require_decoder(path)
    try:
        with Image.open(path) as img:
            info = exif_from_image(img)
            w, h = img.size
            try:
                orientation = int(img.getexif().get(_ORIENTATION, 1))
            except Exception:
                orientation = 1
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise IngestError(f"cannot read {path}: {exc}") from exc
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    return info, w, h


def load_image(path: Path, max_side: int = 1024) -> ByteArray:
    """Decode to oriented RGB uint8 with the long side <= max_side (JPEG draft mode)."""
    require_decoder(path)
    try:
        with Image.open(path) as img:
            if img.format == "JPEG":
                img.draft("RGB", (max_side, max_side))
            oriented = ImageOps.exif_transpose(img) or img
            rgb = oriented.convert("RGB")
            size = fit_size(rgb.width, rgb.height, max_side)
            if size != rgb.size:
                rgb = rgb.resize(size, Image.Resampling.BILINEAR, reducing_gap=2.0)
            return np.asarray(rgb, dtype=np.uint8)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise IngestError(f"cannot decode {path}: {exc}") from exc


def ingest_photos(
    root: Path, recursive: bool = True, hash_mode: HashMode = "fast"
) -> tuple[list[FrameRecord], list[tuple[Path, str]]]:
    """Scan a folder into frame records. Returns (records, skipped[(path, reason)])."""
    root = Path(root)
    base = root if root.is_dir() else root.parent
    records: list[FrameRecord] = []
    skipped: list[tuple[Path, str]] = []
    for path in scan_photos(root, recursive):
        try:
            exif, w, h = read_exif(path)
            digest = content_hash(path, hash_mode)
        except (IngestError, OSError) as exc:
            skipped.append((path, str(exc)))
            continue
        records.append(
            FrameRecord(
                id=path.relative_to(base).as_posix(),
                source=path,
                content_hash=digest,
                kind="photo",
                order=0,
                exif=exif,
                width=w,
                height=h,
            )
        )
    # Order by capture time when known, then by path: burst windows rely on this.
    records.sort(key=lambda r: (r.exif.timestamp is None, r.exif.timestamp or 0.0, r.id))
    for i, rec in enumerate(records):
        rec.order = i
    return records, skipped


# --------------------------------------------------------------------------- video


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    codec: str = "unknown"
    rotation: int = 0

    @property
    def display_size(self) -> tuple[int, int]:
        if self.rotation % 180 == 90:
            return self.height, self.width
        return self.width, self.height


@dataclass
class VideoIngest:
    info: VideoInfo
    frames: list[FrameRecord]
    shots: list[tuple[float, float]]
    decoded: int
    sample_fps: float


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _fraction(text: str | None) -> float:
    if not text or text in ("0/0", "N/A"):
        return 0.0
    if "/" in text:
        num, den = text.split("/", 1)
        return float(num) / float(den) if float(den) else 0.0
    return float(text)


def probe_video(path: Path) -> VideoInfo:
    """Read stream geometry, frame rate, duration and rotation with ffprobe."""
    if not shutil.which("ffprobe"):
        raise IngestError("ffprobe not found on PATH; install ffmpeg")
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json",
        "-show_streams", "-show_format", str(path),
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise IngestError(f"ffprobe failed on {path}: {proc.stderr.strip()[:300]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise IngestError(f"no video stream in {path}")
    s = streams[0]
    rotation = 0
    for side in s.get("side_data_list", []) or []:
        if "rotation" in side:
            rotation = int(float(side["rotation"]))
    if not rotation and "rotate" in (s.get("tags") or {}):
        rotation = int(s["tags"]["rotate"])
    fps = _fraction(s.get("avg_frame_rate")) or _fraction(s.get("r_frame_rate")) or 30.0
    duration = float(s.get("duration") or data.get("format", {}).get("duration") or 0.0)
    return VideoInfo(
        width=int(s["width"]),
        height=int(s["height"]),
        fps=fps,
        duration=duration,
        codec=str(s.get("codec_name", "unknown")),
        rotation=abs(rotation) % 360,
    )


def iter_frames_ffmpeg(
    path: Path, info: VideoInfo, sample_fps: float, size: tuple[int, int]
) -> Iterator[tuple[float, ByteArray]]:
    """Yield (time_s, RGB frame) sampled at sample_fps and scaled inside ffmpeg."""
    w, h = size
    vf = f"fps={sample_fps:.6f},scale={w}:{h}:flags=area"
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]  # fmt: skip
    frame_bytes = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield i / sample_fps, np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
            i += 1
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", "ignore") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        code = proc.wait()
    if code != 0 and i == 0:
        raise IngestError(f"ffmpeg failed on {path}: {stderr.strip()[:300]}")


def iter_frames_opencv(
    path: Path, info: VideoInfo, sample_fps: float, size: tuple[int, int]
) -> Iterator[tuple[float, ByteArray]]:
    """OpenCV decoding path, used when opencv-python is installed and requested."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IngestError(f"OpenCV cannot open {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or info.fps or 30.0
    step = max(1.0, native / sample_fps)
    idx, next_keep = 0, 0.0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx + 1e-6 >= next_keep:
                ok, bgr = cap.retrieve()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                yield idx / native, np.ascontiguousarray(rgb, dtype=np.uint8)
                next_keep += step
            idx += 1
    finally:
        cap.release()


def frame_signature(rgb: ByteArray) -> tuple[NDArray[np.float32], float, NDArray[np.float32]]:
    """(48-bin per-channel histogram, mean luma, 32x18 gray thumbnail) for shot/motion cues."""
    sub = rgb[::2, ::2]
    hist = np.concatenate(
        [np.bincount(sub[..., c].ravel() >> 4, minlength=16) for c in range(3)]
    ).astype(np.float32)
    hist /= max(1.0, float(sub.shape[0] * sub.shape[1]))
    gray = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255.0
    thumb = np.asarray(Image.fromarray(gray).resize((32, 18), Image.Resampling.BILINEAR))
    return hist, float(gray.mean()), thumb.astype(np.float32)


def detect_shots(
    hist_dist: Sequence[float],
    fps: float,
    k: float = 3.0,
    min_abs: float = 0.30,
    window_s: float = 2.0,
    min_shot_s: float = 0.5,
) -> list[int]:
    """Indices where a new shot starts (always includes 0).

    hist_dist[i] is the distance between frame i and frame i - 1 (hist_dist[0] is ignored).
    A cut needs to clear an absolute floor and an adaptive mean + k * std threshold over a
    trailing window, so noisy handheld footage does not fragment into fake shots.
    """
    d = np.asarray(hist_dist, dtype=np.float64)
    starts = [0]
    if d.size < 2:
        return starts
    win = max(2, round(window_s * fps))
    min_gap = max(1, round(min_shot_s * fps))
    for i in range(1, d.size):
        lo = max(1, i - win)
        hist = d[lo:i]
        thresh = min_abs
        if hist.size >= 2:
            thresh = max(min_abs, float(hist.mean() + k * hist.std()))
        if d[i] > thresh and i - starts[-1] >= min_gap:
            starts.append(i)
    return starts


def adaptive_sample(
    motion: Sequence[float],
    times: Sequence[float],
    shot_starts: Sequence[int],
    change_threshold: float = 0.06,
    max_gap_s: float = 2.0,
    min_gap_s: float = 0.2,
) -> list[int]:
    """Choose candidate frames: dense where the picture changes, sparse where it is static."""
    keep: list[int] = []
    starts = set(shot_starts)
    acc = 0.0
    last_t = -1e9
    for i, t in enumerate(times):
        acc += float(motion[i]) if i else 0.0
        if i in starts or (
            t - last_t >= min_gap_s and (acc >= change_threshold or t - last_t >= max_gap_s)
        ):
            keep.append(i)
            acc = 0.0
            last_t = t
    return keep


def ingest_video(
    path: Path,
    sample_fps: float = 4.0,
    max_side: int = 640,
    backend: Literal["auto", "ffmpeg", "opencv"] = "auto",
    change_threshold: float = 0.06,
    max_gap_s: float = 2.0,
) -> VideoIngest:
    """Decode a video into shot-annotated candidate frames."""
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"no such file: {path}")
    info = probe_video(path)
    w, h = info.display_size
    size = fit_size(w, h, max_side)
    size = (size[0] - size[0] % 2 or 2, size[1] - size[1] % 2 or 2)
    sample_fps = min(sample_fps, info.fps) if info.fps > 0 else sample_fps
    if backend == "auto":
        backend = "ffmpeg" if shutil.which("ffmpeg") else "opencv"
    reader = iter_frames_ffmpeg if backend == "ffmpeg" else iter_frames_opencv
    video_hash = content_hash(path, "fast")

    times: list[float] = []
    pixels: list[ByteArray] = []
    hist_dist: list[float] = []
    motion: list[float] = []
    prev: tuple[NDArray[np.float32], float, NDArray[np.float32]] | None = None
    for t, frame in reader(path, info, sample_fps, size):
        sig = frame_signature(frame)
        if prev is None:
            hist_dist.append(0.0)
            motion.append(0.0)
        else:
            hd = float(np.abs(sig[0] - prev[0]).sum() / 3.0) + abs(sig[1] - prev[1])
            hist_dist.append(hd)
            motion.append(float(np.abs(sig[2] - prev[2]).mean()))
        prev = sig
        times.append(t)
        pixels.append(frame)
    if not pixels:
        raise IngestError(f"no frames decoded from {path}")

    starts = detect_shots(hist_dist, sample_fps)
    keep = adaptive_sample(motion, times, starts, change_threshold, max_gap_s)
    bounds = [*starts, len(times)]
    shot_of = np.zeros(len(times), dtype=np.int64)
    shots: list[tuple[float, float]] = []
    for s, (a, b) in enumerate(itertools.pairwise(bounds)):
        shot_of[a:b] = s
        end_t = times[b] if b < len(times) else max(info.duration, times[-1] + 1 / sample_fps)
        shots.append((times[a], end_t))

    frames: list[FrameRecord] = []
    for order, i in enumerate(keep):
        t = times[i]
        digest = hashlib.sha256(f"{video_hash}:{t:.4f}:{size}".encode()).hexdigest()
        frames.append(
            FrameRecord(
                id=f"{path.name}#t={t:.2f}",
                source=path,
                content_hash=digest,
                kind="video",
                order=order,
                width=size[0],
                height=size[1],
                video_time=t,
                shot=int(shot_of[i]),
                pixels=pixels[i],
            )
        )
    return VideoIngest(
        info=info, frames=frames, shots=shots, decoded=len(times), sample_fps=sample_fps
    )
