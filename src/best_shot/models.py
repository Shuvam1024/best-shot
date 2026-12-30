"""Model files for the trained detectors: a pinned registry and a verified, cached fetch.

The same files are loaded by the browser build (`@mediapipe/tasks-vision`), so Python
and web results come from identical weights. Nothing is downloaded at import time; a
model is fetched on first use (or ahead of time with `best-shot models fetch`) into
`$BEST_SHOT_MODELS` or the user cache, and every file is checked against its SHA-256.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

_MP = "https://storage.googleapis.com/mediapipe-models"


class ModelUnavailable(RuntimeError):
    """A model file is missing, could not be downloaded, or failed verification."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    filename: str
    url: str
    sha256: str
    bytes: int
    license: str
    source: str


MODELS: dict[str, ModelSpec] = {
    "face_landmarker": ModelSpec(
        name="face_landmarker",
        filename="face_landmarker.task",
        url=f"{_MP}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        bytes=3_758_596,
        license="Apache-2.0",
        source="MediaPipe Face Landmarker (478 landmarks, 52 blendshapes), float16 v1",
    ),
    "face_detector": ModelSpec(
        name="face_detector",
        filename="face_detection_yunet_2023mar.onnx",
        url="https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        bytes=232_589,
        license="MIT",
        source="YuNet face detector (OpenCV Zoo, 2023mar); finds small and turned faces",
    ),
    "object_detector": ModelSpec(
        name="object_detector",
        # float16, not int8: the int8 build gives different detections for the same image
        # from run to run on the XNNPACK CPU path (and phantom boxes now and then).
        filename="efficientdet_lite0_fp16.tflite",
        url=f"{_MP}/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
        sha256="4b59100025bea1235a84c1038879a6cccc9f6c49f5e41144e91e74d99e780993",
        bytes=7_254_339,
        license="Apache-2.0",
        source="MediaPipe Object Detector, EfficientDet-Lite0 (COCO), float16 v1",
    ),
}


def quiet_native_logs() -> None:
    """Silence MediaPipe, TFLite and OpenCV start-up chatter on stderr (set before import)."""
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def models_dir() -> Path:
    env = os.environ.get("BEST_SHOT_MODELS")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "best-shot" / "models"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(spec: ModelSpec, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".fetch-", dir=dest.parent)
    tmp = Path(tmp_name)
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out, urlopen(spec.url, timeout=60) as resp:
            for chunk in iter(lambda: resp.read(1 << 20), b""):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != spec.sha256:
            raise ModelUnavailable(
                f"{spec.name}: checksum mismatch for {spec.url} (expected {spec.sha256[:12]}...)"
            )
        os.replace(tmp, dest)
    except ModelUnavailable:
        raise
    except Exception as exc:  # network errors, cut-off transfers (IncompleteRead), disk full
        raise ModelUnavailable(f"{spec.name}: download failed ({exc!r})") from exc
    finally:
        tmp.unlink(missing_ok=True)


def model_path(name: str, *, fetch: bool = True) -> Path:
    """Local path of a verified model file, downloading it on first use."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    spec = MODELS[name]
    path = models_dir() / spec.filename
    if path.is_file():
        if path.stat().st_size == spec.bytes and _sha256(path) == spec.sha256:
            return path
        path.unlink()
    if not fetch:
        raise ModelUnavailable(
            f"{spec.name} is not downloaded yet; run: best-shot models fetch ({spec.bytes / 1e6:.1f} MB)"
        )
    _download(spec, path)
    return path
