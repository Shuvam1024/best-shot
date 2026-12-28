"""Score fusion, explainable per-burst decisions and MMR portfolio selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .cluster import Cluster
from .imageops import FloatArray
from .preference import PreferenceModel
from .quality import DEFAULT_WEIGHTS, score_features

Decision = Literal["pick", "maybe", "reject"]
LABELS: dict[str, str] = {"pick": "Green", "maybe": "Yellow", "reject": "Red"}

# Reasons that disqualify a frame from being a pick on their own.
HARD_DEFECTS = frozenset(
    {"soft_subject", "motion_blur", "misfocus", "clipped_highlights", "underexposed", "overexposed"}
)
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
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))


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


def defects(f: Mapping[str, float], s: Mapping[str, float]) -> list[str]:
    """Rule-based, documented defect reasons for one frame."""
    out: list[str] = []
    subj, peak = f["subject_sharpness"], f["focus_peak"]
    if f["motion_anisotropy"] >= 0.45 and s["sharpness"] < 0.6:
        out.append("motion_blur")
    elif subj < 0.5 and peak - subj >= 0.15 and f["background_sharpness"] >= 0.06:
        out.append("misfocus")
    elif s["sharpness"] < 0.35:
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
) -> list[FrameDecision]:
    """Decide pick / maybe / reject, ratings, labels and portfolio ranks for every frame."""
    cfg = config or SelectConfig()
    n = len(features)
    sub = [score_features(f, cfg.weights) for f in features]
    prefs = preference.predict_proba(list(features)).tolist() if preference and n else [None] * n
    aes = list(aesthetic) if aesthetic is not None else [None] * n
    final = [fuse_scores(sub[i]["technical"], prefs[i], aes[i], cfg) for i in range(n)]

    decisions: dict[int, FrameDecision] = {}
    for c in clusters:
        sharp = [features[i]["subject_sharpness"] for i in c.members]
        best_sharp = max(max(sharp), 1e-6)
        ranked = sorted(c.members, key=lambda i: -final[i])
        picks: list[int] = []
        for rank, i in enumerate(ranked):
            reasons = defects(features[i], sub[i])
            rel = features[i]["subject_sharpness"] / best_sharp
            hard = bool(HARD_DEFECTS.intersection(reasons))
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
                if not reasons:
                    reasons.append("low_score")
            if picks and i not in picks:
                focus_flagged = {"soft_subject", "misfocus", "motion_blur"} & set(reasons)
                if (
                    not hard
                    and float(embeddings[i] @ embeddings[picks[0]]) >= cfg.duplicate_similarity
                ):
                    reasons.append("near_duplicate")
                if rel < 0.8 and not focus_flagged and len(c.members) > 1:
                    reasons.append("softer_than_burst")
            rating = {"pick": 4, "maybe": 3, "reject": 1 if hard else 2}[decision]
            decisions[i] = FrameDecision(
                index=i, cluster=c.id, decision=decision, rating=rating, label=LABELS[decision],
                score=final[i], scores=sub[i], reasons=reasons, relative_sharpness=float(rel),
                preference=prefs[i], aesthetic=aes[i], cluster_rank=rank,
            )  # fmt: skip

    pool = sorted(i for i, d in decisions.items() if d.decision == "pick")
    if pool and cfg.portfolio_k > 0:
        portfolio = mmr_select(final, embeddings, cfg.portfolio_k, cfg.mmr_lambda, pool)
        for rank, i in enumerate(portfolio, start=1):
            decisions[i].portfolio_rank = rank
            decisions[i].rating = 5
    return [decisions[i] for i in range(n)]
