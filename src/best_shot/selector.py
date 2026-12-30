"""Best-frame ranker: score fusion, people gates, group consensus, reasons, MMR highlights.

For every burst (cluster) the ranker combines:

* image quality (bokeh-aware sharpness, exposure, colour, saliency composition),
* **burst-relative motion blur** (directional gradient energy against the burst median),
* and, when people are present, the **group-consensus people score**: worst-person and
  mean eye openness, expression naturalness with burst-relative stability, relative face
  sharpness and face-anchored rule-of-thirds composition.

People defects (a blink, a half-blink, a mid-word mouth, a turned head) multiply the
score through *gates*, so one person's blink cannot be averaged away by four good faces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .cluster import Cluster
from .imageops import FloatArray
from .people import BurstPeople, FrameAdjust, PeopleReport, burst_relative
from .preference import PreferenceModel
from .quality import DEFAULT_WEIGHTS, burst_motion, score_features, single_frame_motion

Decision = Literal["pick", "maybe", "reject"]
LABELS: dict[str, str] = {"pick": "Green", "maybe": "Yellow", "reject": "Red"}
GRAD_KEYS = ("grad_e0", "grad_e45", "grad_e90", "grad_e135")
# Burst-relative motion needs a trustworthy reference: a median over at least this many
# frames (real bursts are 8-15 frames, most of them not blurred).
MIN_BURST_REFERENCE = 6

# Reasons that disqualify a frame from being a pick on their own.
HARD_DEFECTS = frozenset(
    {"soft_subject", "motion_blur", "misfocus", "clipped_highlights", "underexposed", "overexposed"}
)
POSITIVE = frozenset({"all_eyes_open", "natural_smile"})
PEOPLE_WEIGHTS: Mapping[str, float] = {
    "sharpness": 0.26,
    "eyes": 0.24,
    "expression": 0.18,
    "composition": 0.14,
    "exposure": 0.12,
    "color": 0.06,
}
GATES: Mapping[str, float] = {
    "blink_detected": 0.55,
    "half_blink": 0.8,
    "mid_speech_mouth": 0.8,
    "turned_away": 0.85,
    "face_motion_blur": 0.6,
    "soft_face": 0.75,
    "face_cropped": 0.85,
}
REASON_TEXT: dict[str, str] = {
    "soft_subject": "subject is not in sharp focus",
    "motion_blur": "directional motion blur (camera shake or subject movement)",
    "misfocus": "focus landed behind or in front of the subject",
    "clipped_highlights": "highlights are blown out",
    "crushed_shadows": "shadows are crushed to black",
    "underexposed": "frame is too dark",
    "overexposed": "frame is too bright",
    "flat_contrast": "low contrast / hazy tones",
    "near_duplicate": "near-identical to the chosen frame",
    "burst_runner_up": "a better frame of the same moment exists",
    "softer_than_burst": "noticeably softer than the sharpest frame in its burst",
    "low_score": "below the keep threshold",
    "all_eyes_open": "everyone's eyes are open",
    "natural_smile": "natural, symmetric expressions",
    "blink_detected": "someone is blinking",
    "half_blink": "someone's eyes are half closed",
    "mid_speech_mouth": "someone is caught mid-word",
    "turned_away": "someone is turned away from the camera",
    "face_motion_blur": "a face is motion-blurred",
    "soft_face": "a face is softer than in the rest of the burst",
    "face_cropped": "a face is cut off by the frame edge",
    "weak_composition": "framing misses the rule of thirds / headroom",
}


@dataclass(frozen=True)
class SelectConfig:
    picks_per_cluster: int = 1
    portfolio_k: int = 12
    mmr_lambda: float = 0.7
    min_pick_score: float = 0.45
    maybe_margin: float = 0.08
    duplicate_similarity: float = 0.97
    preference_alpha: float = 0.5
    aesthetic_alpha: float = 0.2
    use_people: bool = True
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    people_weights: Mapping[str, float] = field(default_factory=lambda: dict(PEOPLE_WEIGHTS))
    gates: Mapping[str, float] = field(default_factory=lambda: dict(GATES))


@dataclass
class FrameDecision:
    index: int
    cluster: int
    decision: Decision
    rating: int
    label: str
    score: float
    scores: dict[str, float]
    reasons: list[str]
    relative_sharpness: float
    preference: float | None = None
    aesthetic: float | None = None
    portfolio_rank: int | None = None
    cluster_rank: int = 0
    people_notes: list[str] = field(default_factory=list)
    eyes_label: str = ""


def defects(f: Mapping[str, float], s: Mapping[str, float], people: bool = False) -> list[str]:
    """Rule-based, documented image defect reasons for one frame.

    `s["motion"]` is the (burst-relative when available) motion-blur score.
    """
    out: list[str] = []
    subj, peak = f["subject_sharpness"], f["focus_peak"]
    motion = s.get("motion", single_frame_motion(f))
    if motion >= 0.5 and (people or s["sharpness"] < 0.6):
        out.append("motion_blur")
    elif subj < 0.5 and peak - subj >= 0.15 and f["background_sharpness"] >= 0.06 and not people:
        out.append("misfocus")
    elif (people and (s.get("face_focus_rel", 1.0) < 0.6 or subj < 0.3)) or (
        not people and s["sharpness"] < 0.35
    ):
        out.append("soft_subject")
    if f["highlight_clip"] > 0.03:
        out.append("clipped_highlights")
    if f["shadow_crush"] > 0.06:
        out.append("crushed_shadows")
    if f["mean_luma"] < 0.17:
        out.append("underexposed")
    elif f["mean_luma"] > 0.80:
        out.append("overexposed")
    if f["dynamic_range"] < 0.35 and "underexposed" not in out:
        out.append("flat_contrast")
    return out


def people_reasons(
    f: Mapping[str, float], adj: FrameAdjust, report: PeopleReport | None
) -> list[str]:
    """Frame-level people reasons from per-face analysis plus burst-relative adjustments."""
    if f.get("n_faces", 0.0) < 1:
        return []
    out: list[str] = []
    if f["blink_count"] > 0:
        out.append("blink_detected")
    if f["half_open_count"] > 0 or "half_blink" in adj.reasons:
        out.append("half_blink")
    if f["blink_count"] == 0 and "half_blink" not in out:
        out.append("all_eyes_open")
    if f["mid_speech_count"] > 0 or "mid_speech_mouth" in adj.reasons:
        out.append("mid_speech_mouth")
    if f["yaw_max"] > 0.45:
        out.append("turned_away")
    if adj.face_motion >= 0.5 and adj.face_focus_rel < 0.75:
        out.append("face_motion_blur")
    elif adj.face_focus_rel < 0.6:
        out.append("soft_face")
    if f["face_cropped"] > 0:
        out.append("face_cropped")
    if f["face_composition"] < 0.4:
        out.append("weak_composition")
    if (
        report is not None
        and report.faces
        and "mid_speech_mouth" not in out
        and all("natural_smile" in fa.expression.reasons for fa in report.faces)
    ):
        out.append("natural_smile")
    return out


def frame_scores(
    f: Mapping[str, float],
    motion: float,
    adj: FrameAdjust,
    cfg: SelectConfig,
) -> dict[str, float]:
    """Sub-scores and the fused technical score (before gates)."""
    img = score_features(f, cfg.weights, motion)
    img["motion"] = motion
    if not cfg.use_people or f.get("n_faces", 0.0) < 1:
        return img
    # People frames: absolute subject sharpness on a face-appropriate scale, blended
    # with face sharpness relative to the rest of the burst.
    absolute = float(1.0 / (1.0 + np.exp(-(f["subject_sharpness"] - 0.38) / 0.06)))
    rel = float(np.clip(adj.face_focus_rel, 0.0, 1.0)) ** 1.5
    sharp = (0.4 * absolute + 0.6 * rel) * (1.0 - 0.7 * motion)
    stab = 0.55 + 0.45 * adj.stability
    eyes = (0.65 * f["eyes_open_min"] + 0.35 * f["eyes_open_mean"]) * stab
    expr = (0.5 * f["expression_min"] + 0.5 * f["expression_mean"]) * stab
    comp = 0.75 * f["face_composition"] + 0.25 * img["composition"]
    s = {
        "sharpness": float(sharp),
        "eyes": float(eyes),
        "expression": float(expr),
        "composition": float(comp),
        "exposure": img["exposure"],
        "color": img["color"],
    }
    w = cfg.people_weights
    total = sum(w.values()) or 1.0
    s["technical"] = float(sum(s[k] * w.get(k, 0.0) for k in s) / total)
    s["motion"] = motion
    s["stability"] = float(adj.stability)
    s["face_focus_rel"] = float(adj.face_focus_rel)
    return s


def burst_motion_scores(
    features: Sequence[Mapping[str, float]], members: Sequence[int]
) -> dict[int, float]:
    """Motion blur per frame: burst-relative directional energy for bursts of 6+ frames."""
    if len(members) < MIN_BURST_REFERENCE:
        return {i: single_frame_motion(features[i]) for i in members}
    e = np.array([[features[i][k] for k in GRAD_KEYS] for i in members], dtype=np.float64)
    # Compare the *shape* of each frame's directional energy (normalised to sum 1):
    # defocus, exposure and contrast scale all four directions together and leave the
    # shape alone, while motion blur removes one direction. The burst median shape is the
    # reference, robust as long as fewer than half the frames share one blur direction.
    # A shape change only counts as motion blur when the frame really *lost* energy along
    # that direction against the burst median: when most of a burst is soft, the one
    # crisp frame also has an unusual shape, but it gained energy everywhere.
    total = np.maximum(e.sum(axis=1, keepdims=True), 1e-12)
    shape = e / total
    ref = np.median(shape, axis=0).astype(np.float32)
    ref_abs = np.maximum(np.median(e, axis=0), 1e-12)
    out = {}
    for row, raw, i in zip(shape, e, members, strict=True):
        rel, angle = burst_motion(row.astype(np.float32), ref)
        d = (0, 45, 90, 135).index(int(angle))
        loss = float(np.clip((1.0 - raw[d] / ref_abs[d]) / 0.4, 0.0, 1.0))
        out[i] = float(
            np.clip(0.85 * rel * loss + 0.15 * single_frame_motion(features[i]), 0.0, 1.0)
        )
    return out


def mmr_select(
    scores: Sequence[float] | FloatArray,
    embeddings: FloatArray,
    k: int,
    lam: float = 0.7,
    candidates: Sequence[int] | None = None,
) -> list[int]:
    """Maximal Marginal Relevance: greedily trade quality against redundancy.

    next = argmax_i  lam * score_i - (1 - lam) * max_{j in chosen} cos(e_i, e_j)
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    s = np.asarray(scores, dtype=np.float64)
    pool = list(range(len(s))) if candidates is None else list(candidates)
    k = min(k, len(pool))
    if k <= 0:
        return []
    chosen: list[int] = []
    max_sim = np.full(len(s), -np.inf)
    remaining = set(pool)
    while len(chosen) < k:
        best, best_val = -1, -np.inf
        for i in sorted(remaining):
            red = max_sim[i] if chosen else 0.0
            val = lam * s[i] - (1.0 - lam) * red
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
        remaining.discard(best)
        sims = embeddings @ embeddings[best]
        max_sim = np.maximum(max_sim, sims)
    return chosen


def fuse_scores(
    technical: float, preference: float | None, aesthetic: float | None, cfg: SelectConfig
) -> float:
    s = technical
    if aesthetic is not None:
        s = (1 - cfg.aesthetic_alpha) * s + cfg.aesthetic_alpha * aesthetic
    if preference is not None:
        s = (1 - cfg.preference_alpha) * s + cfg.preference_alpha * preference
    return float(s)


def select(
    features: Sequence[Mapping[str, float]],
    clusters: Sequence[Cluster],
    embeddings: FloatArray,
    config: SelectConfig | None = None,
    preference: PreferenceModel | None = None,
    aesthetic: Sequence[float] | None = None,
    people: Sequence[PeopleReport | None] | None = None,
) -> list[FrameDecision]:
    """Decide pick / maybe / reject, ratings, labels and highlight ranks for every frame."""
    cfg = config or SelectConfig()
    n = len(features)
    prefs = preference.predict_proba(list(features)).tolist() if preference and n else [None] * n
    aes = list(aesthetic) if aesthetic is not None else [None] * n
    reports: list[PeopleReport | None] = list(people) if people is not None else [None] * n
    sub: list[dict[str, float]] = [{} for _ in range(n)]
    final = [0.0] * n
    reasons_of: list[list[str]] = [[] for _ in range(n)]
    adjusts: list[FrameAdjust] = [FrameAdjust() for _ in range(n)]
    bursts: dict[int, BurstPeople] = {}
    for c in clusters:
        motion = burst_motion_scores(features, c.members)
        if cfg.use_people and people is not None:
            bp = burst_relative(c.members, {i: reports[i] for i in c.members})
            bursts[c.id] = bp
            for i in c.members:
                adjusts[i] = bp.adjust[i]
        for i in c.members:
            has_people = cfg.use_people and features[i].get("n_faces", 0.0) >= 1
            s = frame_scores(features[i], motion[i], adjusts[i], cfg)
            r = defects(features[i], s, has_people)
            if has_people:
                r += people_reasons(features[i], adjusts[i], reports[i])
            gate = float(np.prod([cfg.gates.get(x, 1.0) for x in r])) if has_people else 1.0
            s["gate"] = gate
            sub[i] = s
            reasons_of[i] = r
            final[i] = fuse_scores(s["technical"] * gate, prefs[i], aes[i], cfg)

    decisions: dict[int, FrameDecision] = {}
    for c in clusters:
        sharp = [features[i]["subject_sharpness"] for i in c.members]
        best_sharp = max(max(sharp), 1e-6)
        ranked = sorted(c.members, key=lambda i: -final[i])
        picks: list[int] = []
        for rank, i in enumerate(ranked):
            reasons = list(reasons_of[i])
            rel = features[i]["subject_sharpness"] / best_sharp
            hard = bool(HARD_DEFECTS.intersection(reasons))
            negatives = [x for x in reasons if x not in POSITIVE]
            decision: Decision
            if len(picks) < cfg.picks_per_cluster and not hard and final[i] >= cfg.min_pick_score:
                decision = "pick"
                picks.append(i)
            elif not hard and (not picks or final[i] >= final[picks[0]] - cfg.maybe_margin):
                decision = "maybe"
                if picks:
                    reasons.append("burst_runner_up")
                elif final[i] < cfg.min_pick_score:
                    reasons.append("low_score")
            else:
                decision = "reject"
                if picks and len(c.members) > 1:
                    reasons.append("burst_runner_up")
                if not negatives and not picks:
                    reasons.append("low_score")
            if picks and i not in picks:
                focus_flagged = {"soft_subject", "misfocus", "motion_blur", "soft_face"} & set(
                    reasons
                )
                if (
                    not hard
                    and float(embeddings[i] @ embeddings[picks[0]]) >= cfg.duplicate_similarity
                ):
                    reasons.append("near_duplicate")
                if rel < 0.8 and not focus_flagged and len(c.members) > 1:
                    reasons.append("softer_than_burst")
            rating = {"pick": 4, "maybe": 3, "reject": 1 if hard else 2}[decision]
            rep = reports[i]
            decisions[i] = FrameDecision(
                index=i, cluster=c.id, decision=decision, rating=rating, label=LABELS[decision],
                score=final[i], scores=sub[i], reasons=reasons, relative_sharpness=float(rel),
                preference=prefs[i], aesthetic=aes[i], cluster_rank=rank,
                people_notes=list(adjusts[i].person_notes),
                eyes_label=rep.eyes_label if rep is not None and rep.faces else "",
            )  # fmt: skip
        hint = bursts[c.id].composite_hint if c.id in bursts else None
        if hint and picks:
            decisions[picks[0]].people_notes.append("composite hint: " + hint)

    pool = sorted(i for i, d in decisions.items() if d.decision == "pick")
    if pool and cfg.portfolio_k > 0:
        portfolio = mmr_select(final, embeddings, cfg.portfolio_k, cfg.mmr_lambda, pool)
        for rank, i in enumerate(portfolio, start=1):
            decisions[i].portfolio_rank = rank
            decisions[i].rating = 5
    return [decisions[i] for i in range(n)]
