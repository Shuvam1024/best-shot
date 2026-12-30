"""Focus physics, exposure and composition tests on images with known ground truth."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from best_shot import quality, synth
from best_shot.imageops import disk_kernel, fft_convolve, motion_kernel, to_float, to_uint8

PORTRAIT = synth.SceneSpec(seed=21, kind="portrait", width=576, height=384, subject_x=2 / 3)
FLOWER = synth.SceneSpec(seed=8, kind="flower", width=576, height=384, subject_x=1 / 3)


@pytest.fixture(scope="module")
def reports() -> dict[tuple[str, str], quality.QualityReport]:
    out = {}
    for name, spec in (("portrait", PORTRAIT), ("flower", FLOWER)):
        for v in synth.VARIANTS:
            out[(name, v)] = quality.analyze(synth.render(spec, v, seed=4))
    return out


@pytest.mark.parametrize("scene", ["portrait", "flower"])
@pytest.mark.parametrize("flaw", ["soft", "motion", "misfocus", "deep_soft"])
def test_sharp_subject_beats_every_focus_flaw(reports, scene: str, flaw: str) -> None:  # type: ignore[no-untyped-def]
    hero = reports[(scene, "hero")].scores["sharpness"]
    other = reports[(scene, flaw)].scores["sharpness"]
    assert hero > other + 0.4


@pytest.mark.parametrize("scene", ["portrait", "flower"])
def test_bokeh_portrait_beats_uniformly_soft_frame(reports, scene: str) -> None:  # type: ignore[no-untyped-def]
    """The headline property: shallow depth of field must not be mistaken for blur."""
    hero, soft = reports[(scene, "hero")], reports[(scene, "deep_soft")]
    assert hero.scores["sharpness"] > 0.8 > 0.5 > soft.scores["sharpness"]
    assert hero.features["bokeh_fraction"] > soft.features["bokeh_fraction"]
    assert hero.features["subject_isolation"] > soft.features["subject_isolation"]


@pytest.mark.parametrize("scene", ["portrait", "flower"])
def test_naive_laplacian_is_fooled_by_back_focus(reports, scene: str) -> None:  # type: ignore[no-untyped-def]
    hero, miss = reports[(scene, "hero")], reports[(scene, "misfocus")]
    assert miss.features["naive_laplacian"] > hero.features["naive_laplacian"]
    assert hero.features["subject_sharpness"] > miss.features["subject_sharpness"]


def test_misfocus_has_sharp_background(reports) -> None:  # type: ignore[no-untyped-def]
    miss = reports[("portrait", "misfocus")].features
    assert miss["background_sharpness"] > miss["subject_sharpness"] - 0.25
    assert miss["focus_peak"] > miss["subject_sharpness"]


def test_subject_sharpness_decreases_monotonically_with_defocus() -> None:
    layers = synth.build_layers(PORTRAIT)
    values = [
        quality.analyze(to_uint8(np.clip(synth.compose(layers, r, 11.0), 0, 1))).features[
            "subject_sharpness"
        ]
        for r in (0.0, 1.0, 2.0, 3.5, 6.0)
    ]
    assert all(a > b for a, b in itertools.pairwise(values))


def test_motion_blur_raises_anisotropy() -> None:
    img = to_float(synth.render(FLOWER, "hero", seed=1))
    moved = np.clip(fft_convolve(img, motion_kernel(18.0, 0.0)), 0, 1)
    a = quality.analyze(img).features["motion_anisotropy"]
    b = quality.analyze(moved).features["motion_anisotropy"]
    assert b > a + 0.2


def test_noise_is_not_detail(rng: np.random.Generator) -> None:
    flat = np.full((256, 384, 3), 0.5, dtype=np.float32)
    noisy = np.clip(flat + rng.normal(0, 0.03, flat.shape), 0, 1).astype(np.float32)
    rep = quality.analyze(noisy)
    assert rep.features["subject_sharpness"] < 0.25
    assert rep.features["noise_sigma"] == pytest.approx(0.03, rel=0.35)


def test_focus_map_localises_the_sharp_region(rng: np.random.Generator) -> None:
    tex = np.kron(rng.random((60, 90)), np.ones((4, 4))).astype(np.float32)
    blurred = fft_convolve(tex, disk_kernel(6))
    img = blurred.copy()
    img[:, 180:] = tex[:, 180:]
    fmap, _ = quality.focus_map(img, cells=12)
    left, right = fmap[:, : fmap.shape[1] // 2 - 1], fmap[:, fmap.shape[1] // 2 + 1 :]
    assert right.mean() > left.mean() + 0.3


def test_exposure_features_are_exact() -> None:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:10] = 255  # 10 % clipped
    img[10:30] = 2  # 20 % crushed
    img[30:] = 128
    f = quality.analyze(img).features
    assert f["highlight_clip"] == pytest.approx(0.10, abs=1e-6)
    assert f["shadow_crush"] == pytest.approx(0.20, abs=1e-6)


def test_exposure_score_penalises_clipping_and_darkness(reports) -> None:  # type: ignore[no-untyped-def]
    hero = reports[("portrait", "hero")].scores["exposure"]
    assert reports[("portrait", "overexposed")].scores["exposure"] < 0.2 < hero
    assert reports[("portrait", "underexposed")].scores["exposure"] < 0.3 < hero
    assert reports[("portrait", "flat")].scores["exposure"] < hero - 0.2
    assert reports[("portrait", "flat")].features["dynamic_range"] < 0.35


def test_hero_has_best_technical_score(reports) -> None:  # type: ignore[no-untyped-def]
    for scene in ("portrait", "flower"):
        best = max(synth.VARIANTS, key=lambda v: reports[(scene, v)].scores["technical"])
        assert best == "hero"


def test_subject_map_finds_offset_subject(reports) -> None:  # type: ignore[no-untyped-def]
    sal = reports[("portrait", "hero")].saliency
    _gh, gw = sal.shape
    cx = float(((np.arange(gw) + 0.5) / gw * sal.sum(axis=0)).sum())
    assert cx > 0.55  # subject placed at the right third
    assert sal.sum() == pytest.approx(1.0, abs=1e-4)


def test_feature_vector_roundtrip(reports) -> None:  # type: ignore[no-untyped-def]
    rep = reports[("flower", "hero")]
    vec = rep.vector()
    assert vec.shape == (len(quality.FEATURE_NAMES),)
    back = quality.vector_to_features(vec)
    assert quality.score_features(back)["technical"] == pytest.approx(
        rep.scores["technical"], abs=1e-5
    )
    with pytest.raises(ValueError):
        quality.vector_to_features(vec[:-1])


def test_custom_weights_change_technical(reports) -> None:  # type: ignore[no-untyped-def]
    f = reports[("portrait", "overexposed")].features
    sharp_only = quality.score_features(
        f, {"sharpness": 1.0, "exposure": 0, "composition": 0, "color": 0}
    )
    assert sharp_only["technical"] == pytest.approx(sharp_only["sharpness"])


def test_heatmap_and_small_input_guard(reports) -> None:  # type: ignore[no-untyped-def]
    heat = quality.focus_heatmap_rgb(reports[("portrait", "hero")], (120, 80))
    assert heat.shape == (80, 120, 3) and heat.min() >= 0.0 and heat.max() <= 1.0
    with pytest.raises(ValueError):
        quality.analyze(np.zeros((16, 16, 3), dtype=np.uint8))


def test_grayscale_input_supported() -> None:
    gray = synth.render(FLOWER, "hero", seed=2).mean(axis=-1).astype(np.uint8)
    rep = quality.analyze(gray)
    assert rep.features["colorfulness"] < 0.01
