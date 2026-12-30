"""People and animal boxes from a trained object detector (EfficientDet-Lite0, COCO).

Faces say *who* is in a frame; this detector says *what* the frame is about when no face
is visible: a dog mid-stride, a horse over a fence, a runner seen from behind. It ships
with the `detect` extra (MediaPipe Tasks) and loads the same `.tflite` file as the
browser build. Without the extra, `resolve_subject_detector()` returns None and frames
without faces are judged as scenes.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .imageops import ByteArray
from .taskpool import shared_pool

Box = tuple[float, float, float, float]  # normalised x, y, w, h

ANIMALS = frozenset(
    {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
)
SUBJECT_LABELS = ANIMALS | {"person"}
MIN_SCORE = 0.35
OBJECTS_VERSION = "o1"


@dataclass(frozen=True)
class Subject:
    label: str
    score: float
    box: Box

    @property
    def area(self) -> float:
        return self.box[2] * self.box[3]

    @property
    def is_animal(self) -> bool:
        return self.label in ANIMALS

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "score": round(self.score, 4),
                "box": [round(v, 5) for v in self.box]}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Subject:
        b = d["box"]
        return cls(str(d["label"]), float(d["score"]), (b[0], b[1], b[2], b[3]))


class SubjectDetector:
    name = "efficientdet-lite0"
    version = OBJECTS_VERSION

    def __init__(self, min_score: float = 0.3, max_results: int = 12) -> None:
        from .models import model_path, quiet_native_logs

        quiet_native_logs()
        self.mp = importlib.import_module("mediapipe")
        self.min_score = min_score
        self.max_results = max_results
        self._path = str(model_path("object_detector"))
        self._pool = shared_pool("objects:" + self._path, self._new_detector, lambda d: d.close())

    def _new_detector(self) -> Any:
        vision = self.mp.tasks.vision
        opts = vision.ObjectDetectorOptions(
            base_options=self.mp.tasks.BaseOptions(model_asset_path=self._path),
            running_mode=vision.RunningMode.IMAGE,
            max_results=self.max_results,
            score_threshold=self.min_score,
            category_allowlist=sorted(SUBJECT_LABELS),
        )
        return vision.ObjectDetector.create_from_options(opts)

    def detect(self, rgb: ByteArray) -> list[Subject]:
        rgb = np.ascontiguousarray(rgb[..., :3])
        h, w = rgb.shape[:2]
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        out = []
        with self._pool.borrow() as detector:
            found = detector.detect(img).detections
        for d in found:
            c = d.categories[0]
            b = d.bounding_box
            x0, y0 = max(0.0, b.origin_x / w), max(0.0, b.origin_y / h)
            x1 = min(1.0, (b.origin_x + b.width) / w)
            y1 = min(1.0, (b.origin_y + b.height) / h)
            out.append(Subject(str(c.category_name), float(c.score), (x0, y0, x1 - x0, y1 - y0)))
        return sorted(out, key=lambda s: -s.area)


def resolve_subject_detector() -> tuple[SubjectDetector | None, str | None]:
    """The trained detector, or None plus a reason when it cannot be used. A missing extra
    returns no hint of its own (the face backend already suggests installing it)."""
    from .models import ModelUnavailable

    try:
        return SubjectDetector(), None
    except ImportError:
        return None, None
    except ModelUnavailable as exc:
        return None, f"animal detection is off ({exc})"


def get_subject_detector() -> SubjectDetector | None:
    return resolve_subject_detector()[0]
