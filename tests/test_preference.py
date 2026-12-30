from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from best_shot import preference as P
from best_shot.preference import BASE_FEATURES as FEATURE_NAMES


def _frames(rng: np.random.Generator, n_bursts: int = 30, per: int = 4) -> list[P.LabeledFrame]:
    """A photographer who loves warm tones and bokeh, everything else is noise."""
    frames = []
    for b in range(n_bursts):
        base = {name: float(rng.normal()) for name in FEATURE_NAMES}
        utils = []
        rows = []
        for _ in range(per):
            f = {name: base[name] + float(rng.normal(scale=0.5)) for name in FEATURE_NAMES}
            rows.append(f)
            utils.append(
                1.5 * f["warmth"] + 1.0 * f["bokeh_fraction"] + float(rng.normal(scale=0.3))
            )
        best = int(np.argmax(utils))
        for k, f in enumerate(rows):
            frames.append(P.LabeledFrame(f"b{b}_{k}", f, keep=(k == best), group=f"b{b}"))
    return frames


def test_learns_the_right_feature_weights(rng: np.random.Generator) -> None:
    model = P.train(_frames(rng))
    w = dict(zip(model.feature_names, model.weights, strict=True))
    top = sorted(w, key=lambda n: -abs(w[n]))
    assert top[0] == "warmth" and "bokeh_fraction" in top[:3]
    assert w["warmth"] > 0 and w["bokeh_fraction"] > 0


def test_explanations_read_naturally(rng: np.random.Generator) -> None:
    lines = P.train(_frames(rng)).explain(top=3)
    assert "warmer tones" in lines[0]
    assert any("more bokeh" in s for s in lines)
    assert all(s.startswith("You favor") for s in lines)


def test_negative_weight_uses_low_phrase() -> None:
    m = P.PreferenceModel(["motion_anisotropy"], [0.0], [1.0], [-2.0], 0.0, 1.0)
    assert m.explain() == ["You favor steady, streak-free frames (weight -2.00)"]


def test_cross_validation_beats_baseline(rng: np.random.Generator) -> None:
    model = P.train(_frames(rng, n_bursts=40))
    assert model.metrics["cv_pairwise_accuracy"] > 0.8  # chance is 0.5
    assert model.metrics["cv_auc"] > 0.6
    assert model.metrics["train_pairwise_accuracy"] > 0.85
    assert model.metrics["n_keep"] == 40


def test_pairwise_examples_help_within_burst_ordering(rng: np.random.Generator) -> None:
    train_f = _frames(rng, n_bursts=12)
    test_f = _frames(np.random.default_rng(99), n_bursts=40)
    with_pairs = P.pairwise_accuracy(P.train(train_f, pairwise=True), test_f)
    without = P.pairwise_accuracy(P.train(train_f, pairwise=False), test_f)
    assert with_pairs is not None and without is not None
    assert with_pairs >= without - 0.02
    assert with_pairs > 0.8


def test_roc_auc() -> None:
    assert P.roc_auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == pytest.approx(0.75)
    assert P.roc_auc([0.5, 0.5], [True, False]) == pytest.approx(0.5)
    assert P.roc_auc([0.5], [True]) is None


def test_fit_logistic_separable_and_regularised() -> None:
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    w_strong, _ = P.fit_logistic(x, y, l2=0.1)
    w_weak, _ = P.fit_logistic(x, y, l2=10.0)
    assert w_strong[0] > w_weak[0] > 0


def test_save_load_roundtrip(tmp_path: Path, rng: np.random.Generator) -> None:
    frames = _frames(rng, n_bursts=10)
    model = P.train(frames)
    path = tmp_path / "prefs.json"
    model.save(path)
    loaded = P.PreferenceModel.load(path)
    probs = [f.features for f in frames[:5]]
    assert np.allclose(model.predict_proba(probs), loaded.predict_proba(probs))
    data = json.loads(path.read_text())
    data["format"] = "something-else"
    with pytest.raises(ValueError):
        P.PreferenceModel.from_dict(data)


def test_missing_features_fail_loudly(rng: np.random.Generator) -> None:
    model = P.train(_frames(rng, n_bursts=10))
    with pytest.raises(KeyError):
        model.score({"warmth": 1.0})


def test_contributions_sum_to_logit(rng: np.random.Generator) -> None:
    frames = _frames(rng, n_bursts=10)
    model = P.train(frames)
    contrib = model.contributions(frames[0].features)
    logit = sum(contrib.values()) + model.bias
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(model.score(frames[0].features), abs=1e-9)


def test_training_guards() -> None:
    f = {n: 0.0 for n in FEATURE_NAMES}
    with pytest.raises(ValueError, match="at least 4"):
        P.train([P.LabeledFrame("a", f, True)])
    with pytest.raises(ValueError, match="both"):
        P.train([P.LabeledFrame(str(i), f, True) for i in range(6)])


def test_load_labels_inline_and_joined() -> None:
    feats = {n: 0.5 for n in FEATURE_NAMES}
    report = {"frames": [{"id": "b.jpg", "features": feats, "cluster": 3}]}
    data = {
        "picks": [
            {"id": "a.jpg", "label": "pick", "features": feats, "cluster": 1},
            {"id": "b.jpg", "label": "reject"},
            {"id": "c.jpg", "label": "unflagged"},
        ]
    }
    frames = P.load_labels(data, report)
    assert [(f.id, f.keep, f.group) for f in frames] == [
        ("a.jpg", True, "1"),
        ("b.jpg", False, "3"),
    ]
    with pytest.raises(KeyError):
        P.load_labels({"picks": [{"id": "zzz", "label": "pick"}]})


def test_models_saved_by_the_burstpick_release_still_load(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    data = P.train(_frames(rng, n_bursts=10)).to_dict()
    data["format"] = "burstpick-preference/1"
    loaded = P.PreferenceModel.from_dict(data)
    assert loaded.format == P.MODEL_FORMAT
