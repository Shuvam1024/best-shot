"""Self-contained darkroom contact sheet (one HTML file, no network access).

Thumbnails and focus heatmaps are embedded as data URIs. The page supports keyboard
culling and exports a picks.json that "best-shot train-prefs" consumes, which closes the
loop between the photographer's own choices and the preference model.
"""

from __future__ import annotations

import base64
import io
import json
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .imageops import FloatArray, resize, to_uint8
from .pipeline import CullResult, FrameResult
from .quality import FEATURE_NAMES, QualityReport, focus_heatmap_rgb


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def heatmap_png(focus_map: FloatArray, width: int = 120) -> bytes:
    """Small colourised focus map; the browser upsamples it smoothly."""
    gh, gw = focus_map.shape
    height = max(1, round(width * gh / gw))
    rep = QualityReport(features=dict.fromkeys(FEATURE_NAMES, 0.0), focus_map=focus_map.astype(np.float32),
                        saliency=np.zeros_like(focus_map, dtype=np.float32), scores={"technical": 0.0})  # fmt: skip
    rgb = focus_heatmap_rgb(rep, (width, height))
    alpha = np.clip(resize(focus_map.astype(np.float32), (width, height)), 0, 1) * 0.85 + 0.15
    rgba = np.dstack([to_uint8(rgb), to_uint8(alpha)])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _faces(f: FrameResult) -> list[dict[str, Any]]:
    """Compact per-face overlay data: normalised boxes, eye state and expression."""
    if f.analysis.people is None:
        return []

    def r4(v: Any) -> list[float]:
        return [round(float(a), 4) for a in v]

    out = []
    for fa in f.analysis.people.faces:
        det = fa.detection
        out.append(
            {
                "box": r4(det.box),
                "le": r4(det.left_eye.box) if det.left_eye.visible else None,
                "re": r4(det.right_eye.box) if det.right_eye.visible else None,
                "eye": None if fa.eye_open is None else round(fa.eye_open, 3),
                "blink": fa.blinking,
                "half": fa.half_open,
                "expr": round(fa.expression.score, 3),
                "smile": round(fa.expression.smile, 3),
                "speech": fa.expression.mid_speech,
                "sharp": round(fa.sharpness, 3),
            }
        )
    return out


def _thumb_size(jpeg: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(jpeg)) as im:
            return im.size
    except OSError:
        return (3, 2)


def _frame(f: FrameResult) -> dict[str, Any]:
    d, r = f.decision, f.record
    tw, th = _thumb_size(f.analysis.thumb_jpeg)
    return {
        "id": r.id,
        "name": r.id.rsplit("/", 1)[-1],
        "thumb": _data_uri(f.analysis.thumb_jpeg, "image/jpeg"),
        "tw": tw,
        "th": th,
        "faces": _faces(f),
        "eyesLabel": d.eyes_label,
        "peopleNotes": d.people_notes,
        "heat": _data_uri(heatmap_png(f.analysis.focus_map), "image/png"),
        "cluster": d.cluster,
        "crank": d.cluster_rank,
        "best": d.best,
        "decision": d.decision,
        "rating": d.rating,
        "label": d.label,
        "score": round(d.score, 4),
        "scores": {k: round(v, 4) for k, v in d.scores.items()},
        "pref": None if d.preference is None else round(d.preference, 4),
        "aes": None if d.aesthetic is None else round(d.aesthetic, 4),
        "relsharp": round(d.relative_sharpness, 4),
        "reasons": d.reasons,
        "reasonText": _reason_text(d.reasons),
        "portfolio": d.portfolio_rank,
        "exif": {**r.exif.to_dict(), "shutter_label": r.exif.shutter_label},
        "time": r.video_time,
        "features": {k: round(v, 5) for k, v in f.analysis.features.items()},
    }


def _reason_text(reasons: list[str]) -> list[str]:
    from .reasons import REASON_TEXT

    return [REASON_TEXT.get(x, x) for x in reasons]


def build_gallery(result: CullResult, title: str | None = None) -> str:
    report = result.to_report()
    data = {
        "kind": result.kind,
        "source": str(result.source),
        "created": report["created"],
        "embedding": result.embedding,
        "counts": report["counts"],
        "preference": result.preference_notes,
        "frames": [_frame(f) for f in result.frames],
        "clusters": [{"id": c.id, "kind": c.kind, "members": c.members} for c in result.clusters],
        "portfolio": [result.frames.index(f) for f in result.portfolio],
    }
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    template = (
        resources.files("best_shot").joinpath("assets/gallery.html").read_text(encoding="utf-8")
    )
    name = title or f"best-shot · {Path(result.source).name}"
    safe_title = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return template.replace("__TITLE__", safe_title).replace("__DATA__", payload)


def write_gallery(result: CullResult, path: Path, title: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_gallery(result, title), encoding="utf-8")
    return path
