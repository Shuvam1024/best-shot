"""Personal keep/reject preference model.

An L2-regularised logistic regression over standardised, interpretable quality
features, fitted with Newton-Raphson (IRLS). Training combines pointwise examples (this
frame was kept / rejected) with pairwise Bradley-Terry examples built inside each burst
(kept frame minus rejected frame), which carry most of the signal: two frames of the
same moment differ only in what the photographer cares about.

Raw embeddings are deliberately not used as inputs: their axes mean nothing to a person
and do not transfer between shoots, whereas "you favor creamy backgrounds" does.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .quality import FEATURE_NAMES

# Diagnostics that are either circular (an angle), redundant or only meaningful relative to
# a burst; they would add noise to a small personal model.
EXCLUDED = frozenset(
    {
        "motion_angle",
        "motion_blur",
        "spectral_anisotropy",
        "grad_e0",
        "grad_e45",
        "grad_e90",
        "grad_e135",
    }
)
BASE_FEATURES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n not in EXCLUDED)

MODEL_FORMAT = "best-shot-preference/1"
# Models saved before the package was renamed load unchanged.
LEGACY_MODEL_FORMATS = frozenset({"burstpick-preference/1"})
F64 = NDArray[np.float64]

# How each feature reads in a sentence: (high values, low values).
PHRASES: dict[str, tuple[str, str]] = {
    "subject_sharpness": ("sharper subjects", "softer, dreamier subjects"),
    "background_sharpness": ("detailed, in-focus backgrounds", "creamy, defocused backgrounds"),
    "focus_peak": ("crisp detail somewhere in frame", "gentle overall focus"),
    "subject_isolation": ("strong subject separation", "subjects that blend into the scene"),
    "bokeh_fraction": ("more bokeh", "deeper depth of field"),
    "motion_anisotropy": ("motion streaks", "steady, streak-free frames"),
    "naive_laplacian": ("busy, high-detail frames", "calm, low-detail frames"),
    "noise_sigma": ("grain", "clean, low-noise files"),
    "mean_luma": ("brighter, high-key exposures", "darker, low-key exposures"),
    "highlight_clip": ("blown highlights", "protected highlights"),
    "shadow_crush": ("deep, crushed blacks", "open shadows"),
    "dynamic_range": ("full tonal range", "compressed, matte tones"),
    "zone_entropy": ("tones spread across many zones", "concentrated tones"),
    "rms_contrast": ("higher contrast", "softer contrast"),
    "micro_contrast": ("punchy micro-contrast", "smooth micro-contrast"),
    "thirds_alignment": ("rule-of-thirds placement", "unconventional placement"),
    "visual_balance": ("balanced framing", "off-balance, dynamic framing"),
    "subject_area": ("larger subjects", "smaller subjects with more space"),
    "background_clutter": ("busy backgrounds", "clean backgrounds"),
    "colorfulness": ("vivid colour", "muted colour"),
    "color_harmony": ("harmonious palettes", "contrasting palettes"),
    "saturation": ("saturated colour", "desaturated colour"),
    "warmth": ("warmer tones", "cooler tones"),
    "aesthetic": ("frames CLIP calls beautiful", "frames CLIP finds plain"),
    "eyes_open_min": ("everyone's eyes wide open", "relaxed, narrower eyes"),
    "eyes_open_mean": ("open, bright eyes", "softer, narrower eyes"),
    "expression_mean": ("natural expressions", "candid, unposed expressions"),
    "expression_min": ("nobody caught mid-expression", "candid mid-expression moments"),
    "smile_mean": ("big smiles", "neutral faces"),
    "mouth_open_max": ("open-mouthed laughs", "closed-mouth expressions"),
    "yaw_max": ("faces in profile", "faces toward the camera"),
    "face_composition": ("faces on the thirds lines", "unconventional face placement"),
    "face_sharpness_mean": ("tack-sharp faces", "softer faces"),
}
PEOPLE_PREF_FEATURES = (
    "eyes_open_min", "eyes_open_mean", "expression_mean", "expression_min", "smile_mean",
    "mouth_open_max", "yaw_max", "face_composition", "face_sharpness_mean",
)  # fmt: skip


@dataclass
class LabeledFrame:
    id: str
    features: dict[str, float]
    keep: bool
    group: str | None = None


@dataclass
class PreferenceModel:
    feature_names: list[str]
    mean: list[float]
    scale: list[float]
    weights: list[float]
    bias: float
    l2: float
    metrics: dict[str, Any] = field(default_factory=dict)
    format: str = MODEL_FORMAT

    # ------------------------------------------------------------------ inference
    def _matrix(self, rows: Sequence[Mapping[str, float]]) -> F64:
        missing = [n for n in self.feature_names if any(n not in r for r in rows)]
        if missing:
            raise KeyError(f"frames are missing features the model needs: {sorted(set(missing))}")
        x = np.array([[r[n] for n in self.feature_names] for r in rows], dtype=np.float64)
        out: F64 = (x - np.asarray(self.mean)) / np.asarray(self.scale)
        return out

    def predict_proba(self, rows: Sequence[Mapping[str, float]]) -> F64:
        if not rows:
            return np.zeros(0)
        z = self._matrix(rows) @ np.asarray(self.weights) + self.bias
        return _sigmoid(z)

    def score(self, features: Mapping[str, float]) -> float:
        return float(self.predict_proba([features])[0])

    def contributions(self, features: Mapping[str, float]) -> dict[str, float]:
        """Per-feature contribution to the logit for one frame (for tooltips)."""
        z = self._matrix([features])[0] * np.asarray(self.weights)
        return {n: float(v) for n, v in zip(self.feature_names, z, strict=True)}

    def explain(self, top: int = 5, min_weight: float = 0.05) -> list[str]:
        order = np.argsort(-np.abs(np.asarray(self.weights)))
        out: list[str] = []
        for i in order[:top]:
            w = self.weights[i]
            if abs(w) < min_weight:
                break
            name = self.feature_names[i]
            hi, lo = PHRASES.get(name, (f"higher {name}", f"lower {name}"))
            out.append(f"You favor {hi if w > 0 else lo} (weight {w:+.2f})")
        return out

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreferenceModel:
        fmt = data.get("format")
        if fmt != MODEL_FORMAT and fmt not in LEGACY_MODEL_FORMATS:
            raise ValueError(f"not a best-shot preference model (format={fmt!r})")
        data = {**data, "format": MODEL_FORMAT}
        n = len(data["feature_names"])
        if not (len(data["mean"]) == len(data["scale"]) == len(data["weights"]) == n):
            raise ValueError("corrupt preference model: vector lengths differ")
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})

    @classmethod
    def load(cls, path: Path) -> PreferenceModel:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _sigmoid(z: F64) -> F64:
    out: F64 = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
    return out


def fit_logistic(
    x: F64, y: F64, sample_weight: F64 | None = None, l2: float = 1.0,
    intercept_mask: F64 | None = None, max_iter: int = 50, tol: float = 1e-8,
) -> tuple[F64, float]:  # fmt: skip
    """Weighted L2 logistic regression by Newton-Raphson. Returns (weights, bias).

    intercept_mask[i] = 0 removes the bias from row i (used for pairwise difference rows,
    where any bias cancels out).
    """
    n, d = x.shape
    sw = np.ones(n) if sample_weight is None else sample_weight
    im = np.ones(n) if intercept_mask is None else intercept_mask
    xa = np.hstack([x, im[:, None]])
    beta = np.zeros(d + 1)
    reg = np.full(d + 1, l2)
    reg[-1] = 1e-6  # (almost) unpenalised bias
    for _ in range(max_iter):
        p = _sigmoid(xa @ beta)
        grad = xa.T @ (sw * (p - y)) + reg * beta
        hess = (xa * (sw * p * (1 - p))[:, None]).T @ xa + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if float(np.abs(step).max()) < tol:
            break
    return beta[:-1], float(beta[-1])


def _design(
    frames: Sequence[LabeledFrame],
    names: Sequence[str],
    mean: F64,
    scale: F64,
    pairwise: bool,
    pair_weight: float,
) -> tuple[F64, F64, F64, F64]:
    x = (np.array([[f.features[n] for n in names] for f in frames]) - mean) / scale
    y = np.array([1.0 if f.keep else 0.0 for f in frames])
    n_keep = max(1.0, y.sum())
    n_rej = max(1.0, len(y) - y.sum())
    sw = np.where(y == 1, len(y) / (2 * n_keep), len(y) / (2 * n_rej))
    im = np.ones(len(y))
    rows, ys, ws = [x], [y], [sw]
    ims = [im]
    if pairwise:
        groups: dict[str, list[int]] = {}
        for i, f in enumerate(frames):
            if f.group is not None:
                groups.setdefault(f.group, []).append(i)
        diffs: list[F64] = []
        dws: list[float] = []
        for members in groups.values():
            keeps = [i for i in members if frames[i].keep]
            rejs = [i for i in members if not frames[i].keep]
            if not keeps or not rejs:
                continue
            w = pair_weight / (len(keeps) * len(rejs)) ** 0.5
            for k in keeps:
                for r in rejs:
                    diffs.append(x[k] - x[r])
                    dws.append(w)
        if diffs:
            dx = np.array(diffs)
            dw = np.array(dws)
            rows += [dx, -dx]
            ys += [np.ones(len(dx)), np.zeros(len(dx))]
            ws += [dw, dw]
            ims += [np.zeros(len(dx)), np.zeros(len(dx))]
    return np.vstack(rows), np.concatenate(ys), np.concatenate(ws), np.concatenate(ims)


def _fit(
    frames: Sequence[LabeledFrame],
    names: Sequence[str],
    l2: float,
    pairwise: bool,
    pair_weight: float,
) -> PreferenceModel:
    raw = np.array([[f.features[n] for n in names] for f in frames], dtype=np.float64)
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-9] = 1.0
    x, y, w, im = _design(frames, names, mean, scale, pairwise, pair_weight)
    weights, bias = fit_logistic(x, y, w, l2, im)
    return PreferenceModel(list(names), mean.tolist(), scale.tolist(), weights.tolist(), bias, l2)


def _folds(frames: Sequence[LabeledFrame], k: int, seed: int) -> list[list[int]]:
    """Stratified, group-aware folds: whole bursts stay together."""
    rng = np.random.default_rng(seed)
    units: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        units.setdefault(f.group if f.group is not None else f"_solo{i}", []).append(i)
    keys = list(units)
    rng.shuffle(keys)
    keys.sort(key=lambda u: sum(frames[i].keep for i in units[u]) / len(units[u]))
    folds: list[list[int]] = [[] for _ in range(k)]
    for j, u in enumerate(keys):
        folds[j % k] += units[u]
    return [f for f in folds if f]


def pairwise_accuracy(model: PreferenceModel, frames: Sequence[LabeledFrame]) -> float | None:
    """Share of within-burst (keep, reject) pairs the model orders correctly."""
    probs = model.predict_proba([f.features for f in frames])
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(frames):
        if f.group is not None:
            groups.setdefault(f.group, []).append(i)
    good = total = 0
    for members in groups.values():
        for k in (i for i in members if frames[i].keep):
            for r in (i for i in members if not frames[i].keep):
                total += 1
                good += int(probs[k] > probs[r])
    return good / total if total else None


def _count_pairs(frames: Sequence[LabeledFrame]) -> int:
    groups: dict[str, list[bool]] = {}
    for f in frames:
        if f.group is not None:
            groups.setdefault(f.group, []).append(f.keep)
    return sum(sum(g) * (len(g) - sum(g)) for g in groups.values())


def roc_auc(scores: Sequence[float], positive: Sequence[bool]) -> float | None:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula, ties averaged."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def train(
    frames: Sequence[LabeledFrame],
    l2: float = 1.0,
    pairwise: bool = True,
    pair_weight: float = 3.0,
    folds: int = 5,
    seed: int = 0,
    feature_names: Sequence[str] | None = None,
) -> PreferenceModel:
    """Fit on labelled frames and attach cross-validated metrics."""
    if len(frames) < 4:
        raise ValueError("need at least 4 labelled frames to learn a preference")
    keeps = sum(f.keep for f in frames)
    if keeps == 0 or keeps == len(frames):
        raise ValueError("need both kept and rejected frames to learn a preference")
    if feature_names is None:
        common = set.intersection(*(set(f.features) for f in frames))
        people = [n for n in PEOPLE_PREF_FEATURES if n in common]
        extra = sorted(common - set(FEATURE_NAMES) - set(PEOPLE_PREF_FEATURES))
        feature_names = [*BASE_FEATURES, *people, *[e for e in extra if e in PHRASES]]
    names = list(feature_names)

    k = max(2, min(folds, len(frames) // 2))
    correct = 0
    seen = 0
    held_probs: list[float] = []
    held_keep: list[bool] = []
    pair_good = pair_total = 0
    for test_idx in _folds(frames, k, seed):
        tset = set(test_idx)
        train_f = [f for i, f in enumerate(frames) if i not in tset]
        test_f = [frames[i] for i in test_idx]
        if not any(f.keep for f in train_f) or all(f.keep for f in train_f):
            continue
        m = _fit(train_f, names, l2, pairwise, pair_weight)
        probs = m.predict_proba([f.features for f in test_f])
        correct += int(sum((p >= 0.5) == f.keep for p, f in zip(probs, test_f, strict=True)))
        seen += len(test_f)
        held_probs += probs.tolist()
        held_keep += [f.keep for f in test_f]
        pa = pairwise_accuracy(m, test_f)
        if pa is not None:
            n_pairs = _count_pairs(test_f)
            pair_good += round(pa * n_pairs)
            pair_total += n_pairs

    model = _fit(frames, names, l2, pairwise, pair_weight)
    model.metrics = {
        "n_frames": len(frames),
        "n_keep": keeps,
        "n_reject": len(frames) - keeps,
        "cv_folds": k,
        "cv_accuracy": correct / seen if seen else None,
        "baseline_accuracy": max(keeps, len(frames) - keeps) / len(frames),
        "cv_auc": roc_auc(held_probs, held_keep),
        "cv_pairwise_accuracy": pair_good / pair_total if pair_total else None,
        "train_pairwise_accuracy": pairwise_accuracy(model, frames),
    }
    return model


def load_labels(
    data: Mapping[str, Any], report: Mapping[str, Any] | None = None
) -> list[LabeledFrame]:
    """Parse a picks export (from the gallery) into labelled frames.

    Accepted shape: {"picks": [{"id", "label": "pick"|"reject"|..., "features"?, "cluster"?}]}.
    Frames without inline features are joined to report["frames"] by id.
    """
    by_id: dict[str, Mapping[str, Any]] = {}
    if report is not None:
        by_id = {f["id"]: f for f in report.get("frames", [])}
    out: list[LabeledFrame] = []
    for item in data.get("picks", []):
        label = str(item.get("label", "")).lower()
        if label in ("pick", "keep", "green", "1", "true"):
            keep = True
        elif label in ("reject", "red", "0", "false", "x"):
            keep = False
        else:
            continue
        feats = item.get("features")
        group = item.get("cluster")
        if feats is None and item.get("id") in by_id:
            feats = by_id[item["id"]].get("features")
            group = group if group is not None else by_id[item["id"]].get("cluster")
        if feats is None:
            raise KeyError(
                f"no features for {item.get('id')!r}; pass the report.json from the same cull"
            )
        out.append(LabeledFrame(str(item.get("id")), {k: float(v) for k, v in feats.items()}, keep,
                                None if group is None else str(group)))  # fmt: skip
    return out
