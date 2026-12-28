from __future__ import annotations

import numpy as np
import pytest

from framecull import selector as S
from framecull.cluster import Cluster
from framecull.embeddings import l2_normalize
from framecull.preference import PreferenceModel
from framecull.quality import FEATURE_NAMES


def feat(**over: float) -> dict[str, float]:
    """A technically excellent frame; override fields to inject defects."""
    base = {name: 0.0 for name in FEATURE_NAMES}
    base.update(
        subject_sharpness=0.9, background_sharpness=0.02, focus_peak=0.9, subject_isolation=0.88,
        bokeh_fraction=0.7, motion_anisotropy=0.1, mean_luma=0.45, highlight_clip=0.0,
        shadow_crush=0.0, dynamic_range=0.7, zone_entropy=0.7, rms_contrast=0.2,
        micro_contrast=0.03, thirds_alignment=0.9, visual_balance=0.9, subject_area=0.25,
        background_clutter=0.1, colorfulness=0.25, color_harmony=0.8, saturation=0.4,
    )  # fmt: skip
    base.update(over)
    return base


SOFT = {"subject_sharpness": 0.35, "focus_peak": 0.36}
MOTION = {"subject_sharpness": 0.5, "motion_anisotropy": 0.7}
MISFOCUS = {"subject_sharpness": 0.3, "focus_peak": 0.6, "background_sharpness": 0.2}
BLOWN = {"highlight_clip": 0.2, "mean_luma": 0.85}


def emb(n: int, seed: int = 0) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).normal(size=(n, 16)))


@pytest.mark.parametrize(
    ("over", "reason"),
    [(SOFT, "soft_subject"), (MOTION, "motion_blur"), (MISFOCUS, "misfocus"), (BLOWN, "clipped_highlights"),
     ({"mean_luma": 0.1, "dynamic_range": 0.2}, "underexposed"), ({"dynamic_range": 0.2}, "flat_contrast"),
     ({"shadow_crush": 0.2}, "crushed_shadows")],
)  # fmt: skip
def test_defect_reasons(over: dict[str, float], reason: str) -> None:
    from framecull.quality import score_features

    f = feat(**over)
    assert reason in S.defects(f, score_features(f))


def test_clean_frame_has_no_defects() -> None:
    from framecull.quality import score_features

    f = feat()
    assert S.defects(f, score_features(f)) == []


def test_burst_hero_is_picked_and_flaws_rejected() -> None:
    feats = [feat(**SOFT), feat(), feat(**MOTION), feat(**BLOWN)]
    out = S.select(feats, [Cluster(0, [0, 1, 2, 3], "burst")], emb(4))
    assert [d.decision for d in out] == ["reject", "pick", "reject", "reject"]
    assert out[1].label == "Green" and out[0].label == "Red"
    assert "soft_subject" in out[0].reasons and "burst_runner_up" in out[0].reasons
    assert out[0].rating == 1


def test_close_runner_up_is_maybe() -> None:
    feats = [feat(), feat(thirds_alignment=0.8)]
    out = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), S.SelectConfig(portfolio_k=0))
    assert [d.decision for d in out] == ["pick", "maybe"]
    assert out[1].rating == 3 and "burst_runner_up" in out[1].reasons


def test_near_duplicate_reason() -> None:
    e = l2_normalize(np.array([[1.0, 0.0], [1.0, 0.01], [0.0, 1.0]], dtype=np.float32))
    feats = [feat(), feat(thirds_alignment=0.2), feat(thirds_alignment=0.2)]
    out = S.select(feats, [Cluster(0, [0, 1, 2], "burst")], e)
    assert "near_duplicate" in out[1].reasons
    assert "near_duplicate" not in out[2].reasons


def test_picks_per_cluster() -> None:
    feats = [feat(), feat(), feat()]
    out = S.select(
        feats, [Cluster(0, [0, 1, 2], "burst")], emb(3), S.SelectConfig(picks_per_cluster=2)
    )
    assert sum(d.decision == "pick" for d in out) == 2


def test_all_defective_cluster_has_no_pick() -> None:
    out = S.select([feat(**SOFT), feat(**MOTION)], [Cluster(0, [0, 1], "burst")], emb(2))
    assert all(d.decision == "reject" for d in out)


def test_portfolio_gets_five_stars_and_ranks() -> None:
    feats = [feat() for _ in range(5)]
    clusters = [Cluster(i, [i], "single") for i in range(5)]
    out = S.select(feats, clusters, emb(5), S.SelectConfig(portfolio_k=3))
    ranked = sorted((d.portfolio_rank, d.index) for d in out if d.portfolio_rank)
    assert [r for r, _ in ranked] == [1, 2, 3]
    assert all(d.rating == 5 for d in out if d.portfolio_rank)
    assert sum(d.rating == 4 for d in out) == 2


def test_mmr_prefers_diversity() -> None:
    e = l2_normalize(np.array([[1, 0], [0.99, 0.14], [0, 1]], dtype=np.float32))
    scores = [1.0, 0.98, 0.7]
    assert S.mmr_select(scores, e, 2, lam=1.0) == [0, 1]
    assert S.mmr_select(scores, e, 2, lam=0.5) == [0, 2]


def test_mmr_edge_cases() -> None:
    e = emb(3)
    assert S.mmr_select([0.1, 0.2, 0.3], e, 0) == []
    assert S.mmr_select([0.1, 0.2, 0.3], e, 10) == [2, *S.mmr_select([0.1, 0.2, 0.3], e, 10)[1:]]
    assert len(S.mmr_select([0.1, 0.2, 0.3], e, 10)) == 3
    assert S.mmr_select([0.1, 0.2, 0.3], e, 2, candidates=[0, 1])[0] == 1
    with pytest.raises(ValueError):
        S.mmr_select([0.1], e[:1], 1, lam=1.5)


def test_preference_and_aesthetic_shift_ranking() -> None:
    # Two technically equal frames; the photographer prefers warm ones.
    feats = [feat(warmth=-0.2), feat(warmth=0.2)]
    model = PreferenceModel(["warmth"], [0.0], [0.1], [3.0], 0.0, 1.0)
    out = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), preference=model)
    assert out[1].decision == "pick" and out[1].preference is not None and out[1].preference > 0.9
    out2 = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), aesthetic=[0.99, 0.0])
    assert out2[0].decision == "pick"


def test_fuse_scores() -> None:
    cfg = S.SelectConfig(preference_alpha=0.5, aesthetic_alpha=0.0)
    assert S.fuse_scores(0.8, None, None, cfg) == 0.8
    assert S.fuse_scores(0.8, 0.2, None, cfg) == pytest.approx(0.5)
