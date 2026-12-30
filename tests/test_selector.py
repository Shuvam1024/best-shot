from __future__ import annotations

import numpy as np
import pytest

from best_shot import reasons as R
from best_shot import selector as S
from best_shot.cluster import Cluster
from best_shot.embeddings import l2_normalize
from best_shot.preference import PreferenceModel
from best_shot.quality import FEATURE_NAMES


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
    from best_shot.quality import score_features

    f = feat(**over)
    assert reason in S.defects(f, score_features(f))


def test_clean_frame_has_no_defects() -> None:
    from best_shot.quality import score_features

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


def test_all_defective_cluster_still_names_its_best_frame() -> None:
    # Nothing clears the bar (e.g. a backlit set), but the user still gets one frame to keep.
    feats = [feat(**SOFT), feat(**MOTION), feat(**BLOWN)]
    out = S.select(feats, [Cluster(0, [0, 1, 2], "burst")], emb(3))
    assert not any(d.decision == "pick" for d in out)
    best = [d for d in out if d.best]
    assert len(best) == 1 and best[0].cluster_rank == 0
    assert best[0].decision == "maybe" and best[0].label == "Yellow"
    assert "best_available" in best[0].reasons
    assert S.HARD_DEFECTS & set(best[0].reasons), "the keeper still says what is wrong with it"
    assert all(d.decision == "reject" for d in out if not d.best)


def test_every_cluster_has_exactly_one_best_frame() -> None:
    feats = [feat(**SOFT), feat(), feat(**MOTION), feat(**BLOWN), feat(**SOFT)]
    clusters = [Cluster(0, [0, 1, 2], "burst"), Cluster(1, [3, 4], "burst")]
    out = S.select(feats, clusters, emb(5), S.SelectConfig(portfolio_k=0))
    for c in clusters:
        best = [i for i in c.members if out[i].best]
        assert len(best) == 1
    assert out[1].best and out[1].decision == "pick" and "best_available" not in out[1].reasons
    assert "best_available" not in R.REASON_TEXT or R.REASON_TEXT["best_available"]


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


def test_close_call_marks_keeper_and_runner_up() -> None:
    feats = [feat(), feat(saturation=0.41), feat(**SOFT)]
    out = S.select(feats, [Cluster(0, [0, 1, 2], "burst")], emb(3), S.SelectConfig(portfolio_k=0))
    best = next(d for d in out if d.best)
    other = out[best.close_to] if best.close_to is not None else None
    assert other is not None and other.index != best.index and other.close_to == best.index
    assert "close_call" in best.reasons and "close_call" in other.reasons
    assert out[2].close_to is None


def test_losers_say_what_the_keeper_did_better() -> None:
    feats = [feat(), feat(mean_luma=0.2, dynamic_range=0.45)]
    out = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), S.SelectConfig(portfolio_k=0))
    assert out[0].best
    assert "darker_than_keeper" in out[1].reasons or "underexposed" in out[1].reasons
    assert R.KEEPER_REASONS & set(out[0].reasons)


def _animal(**over: float) -> dict[str, float]:
    return feat(**{"category_code": 1.0, "region_sharpness": 0.8, "region_edge_cut": 0.0, **over})


def test_animal_softness_and_edge_cut_are_judged_in_the_set() -> None:
    feats = [_animal(), _animal(region_sharpness=0.3), _animal(region_edge_cut=1.0)]
    out = S.select(feats, [Cluster(0, [0, 1, 2], "burst")], emb(3), S.SelectConfig(portfolio_k=0))
    assert out[0].best
    assert "soft_animal" in out[1].reasons
    assert "subject_cut_by_edge" in out[2].reasons
    assert out[1].score < out[0].score and out[2].score < out[0].score


def test_tilted_horizon_loses_to_a_level_one() -> None:
    def scene(tilt: float) -> dict[str, float]:
        return feat(category_code=2.0, horizon_tilt=tilt, horizon_strength=0.5)

    out = S.select(
        [scene(2.5), scene(0.2), scene(-15.0)],
        [Cluster(0, [0, 1, 2], "burst")], emb(3), S.SelectConfig(portfolio_k=0),
    )  # fmt: skip
    assert out[1].best
    assert "tilted_horizon" in out[0].reasons
    assert "tilted_horizon" not in out[2].reasons  # a strong diagonal, not a slipped horizon


def test_every_reason_has_plain_text_and_every_keeper_says_why() -> None:
    rng = np.random.default_rng(3)
    knobs = [SOFT, MOTION, MISFOCUS, BLOWN, {"mean_luma": 0.1, "dynamic_range": 0.2}, {}]
    for trial in range(30):
        n = int(rng.integers(1, 7))
        feats = [
            feat(**knobs[int(rng.integers(len(knobs)))], thirds_alignment=float(rng.random()),
                 saturation=float(rng.random()))
            for _ in range(n)
        ]  # fmt: skip
        out = S.select(feats, [Cluster(0, list(range(n)), "burst")], emb(n, trial))
        assert sum(d.best for d in out) == 1
        for d in out:
            assert all(r in R.REASON_TEXT for r in d.reasons), d.reasons
        keeper = next(d for d in out if d.best)
        assert R.KEEPER_REASONS & set(keeper.reasons)
        assert ("only_frame" in keeper.reasons) == (
            n == 1 and "best_available" not in keeper.reasons
        )
        assert R.sentence(keeper.reasons, True).startswith("Kept")


def test_unknown_eyes_are_never_called_open() -> None:
    f = feat(n_faces=1.0, eyes_unknown_count=1.0, eyes_open_min=1.0, eyes_open_mean=1.0)
    for k in ("blink_count", "half_open_count", "mid_speech_count", "yaw_max", "face_cropped"):
        f.setdefault(k, 0.0)
    f["face_composition"] = 0.8
    reasons = S.people_reasons(f, S.FrameAdjust(), None)
    assert "eyes_unknown" in reasons and "all_eyes_open" not in reasons


def test_a_set_is_scored_one_way_even_when_a_face_is_missed() -> None:
    people = {"n_faces": 1.0, "eyes_open_mean": 0.95, "eyes_open_min": 0.95, "blink_count": 0.0,
              "half_open_count": 0.0, "expression_mean": 0.7, "expression_min": 0.7, "smile_mean": 0.3,
              "mouth_open_max": 0.1, "mid_speech_count": 0.0, "yaw_max": 0.1, "face_sharpness_min": 0.8,
              "face_sharpness_mean": 0.8, "face_composition": 0.8, "face_cropped": 0.0,
              "eyes_unknown_count": 0.0, "category_code": 0.0}  # fmt: skip
    missed = {**people, "n_faces": 0.0}
    f = S.scoring_features(missed, True)
    assert f["n_faces"] == 1.0 and f["eyes_unknown_count"] == 1.0 and f["eyes_open_min"] < 0.95
    assert S.scoring_features({**people, "category_code": 1.0}, True)["n_faces"] == 0.0
    assert S.scoring_features(people, False) is people
    assert S.scoring_features({**missed, "set_face_share": 0.25}, True)["n_faces"] == 0.0


def test_weak_set_prefers_a_keeper_without_a_hard_defect() -> None:
    # A clean but low-scoring frame beats a higher-scoring blown-out one.
    feats = [
        feat(**BLOWN, thirds_alignment=1.0),
        feat(thirds_alignment=0.0, visual_balance=0.0, saturation=0.0),
    ]
    cfg = S.SelectConfig(portfolio_k=0, min_pick_score=0.99)
    out = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), cfg)
    assert out[1].best and "best_available" in out[1].reasons


def test_weak_single_frame_is_not_also_called_the_only_frame() -> None:
    out = S.select([feat(**SOFT)], [Cluster(0, [0], "single")], emb(1))
    assert "best_available" in out[0].reasons and "only_frame" not in out[0].reasons


def test_the_keeper_leads_its_set_ranking() -> None:
    feats = [
        feat(**BLOWN, thirds_alignment=1.0),
        feat(thirds_alignment=0.0, visual_balance=0.0, saturation=0.0),
        feat(**SOFT),
    ]
    cfg = S.SelectConfig(portfolio_k=0, min_pick_score=0.99)
    out = S.select(feats, [Cluster(0, [0, 1, 2], "burst")], emb(3), cfg)
    assert out[1].best and out[1].cluster_rank == 0
    assert sorted(d.cluster_rank for d in out) == [0, 1, 2]


def test_jpeg_quality_is_compared_among_jpegs_only() -> None:
    feats = [feat(jpeg_quality=-1.0), feat(jpeg_quality=20.0)]
    out = S.objective_reasons(feats, [0, 1])
    assert out[1] == ["jpeg_artifacts"] and out[0] == []
    assert S.objective_reasons([feat(jpeg_quality=85.0), feat(jpeg_quality=70.0)], [0, 1]) == {
        0: [],
        1: [],
    }


def test_a_grainy_frame_is_flagged_against_the_rest_of_its_set() -> None:
    sigmas = [0.009, 0.017, 0.001, 0.006, 0.006]  # a blurred copy reads as almost noise-free
    out = S.objective_reasons([feat(noise_sigma=s) for s in sigmas], range(5))
    assert [i for i, r in out.items() if "noisy" in r] == [1]


def test_even_grain_across_a_burst_is_not_flagged() -> None:
    out = S.objective_reasons([feat(noise_sigma=s) for s in (0.03, 0.032, 0.029)], range(3))
    assert not any("noisy" in r for r in out.values())
    assert S.objective_reasons([feat(noise_sigma=0.05)], [0]) == {0: []}


def test_grain_costs_a_frame_its_place() -> None:
    feats = [feat(noise_sigma=0.04), feat(noise_sigma=0.01, thirds_alignment=0.6)]
    out = S.select(feats, [Cluster(0, [0, 1], "burst")], emb(2), S.SelectConfig(portfolio_k=0))
    assert out[1].best and "noisy" in out[0].reasons
    assert "grainier" in R.sentence(out[0].reasons, best=False, keeper="b.jpg")


def test_a_darker_frame_does_not_make_a_normal_one_look_grainy() -> None:
    """Darkening scales noise down with the signal, so grain is judged relative to brightness."""
    frames = [
        feat(noise_sigma=0.010, mean_luma=0.45),  # the original
        feat(noise_sigma=0.004, mean_luma=0.2),  # a darker frame of the same scene
        feat(noise_sigma=0.001, mean_luma=0.45),  # a blurred frame
        feat(noise_sigma=0.005, mean_luma=0.22),
    ]
    out = S.objective_reasons(frames, range(4))
    assert not any("noisy" in r for r in out.values())
