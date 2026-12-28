from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from framecull import embeddings as E
from framecull import synth

A = synth.SceneSpec(seed=31, kind="portrait", width=320, height=224)
B = synth.SceneSpec(seed=77, kind="flower", width=320, height=224, hue=0.1)


@pytest.fixture(scope="module")
def frames() -> dict[str, np.ndarray]:
    return {
        "a": synth.render(A, "hero", seed=1),
        "a_jitter": synth.render(A, "hero", seed=2, jitter=(0.01, 0.0)),
        "a_dark": synth.render(A, "underexposed", seed=3),
        "a_motion": synth.render(A, "motion", seed=4),
        "b": synth.render(B, "hero", seed=5),
    }


def test_spectral_embeddings_are_normalised_and_deterministic(
    frames: dict[str, np.ndarray],
) -> None:
    be = E.SpectralSpatialBackend()
    e1 = be.embed(list(frames.values()))
    e2 = be.embed(list(frames.values()))
    assert e1.shape == (5, be.dim) and e1.dtype == np.float32
    assert np.allclose(np.linalg.norm(e1, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(e1, e2)
    assert be.embed([]).shape == (0, be.dim)


def test_same_scene_is_closer_than_different_scene(frames: dict[str, np.ndarray]) -> None:
    be = E.SpectralSpatialBackend()
    e = dict(zip(frames, be.embed(list(frames.values())), strict=True))
    other = float(e["a"] @ e["b"])
    for k in ("a_jitter", "a_dark", "a_motion"):
        assert float(e["a"] @ e[k]) > other


def test_exposure_change_keeps_similarity_high(frames: dict[str, np.ndarray]) -> None:
    be = E.SpectralSpatialBackend()
    e = be.embed([frames["a"], frames["a_dark"]])
    assert float(e[0] @ e[1]) > 0.9


def test_hashes_are_64_bit_and_robust(frames: dict[str, np.ndarray]) -> None:
    for fn in (E.phash, E.dhash):
        ha, hj, hb = fn(frames["a"]), fn(frames["a_jitter"]), fn(frames["b"])
        assert 0 <= ha < 2**64
        assert E.hamming(ha, hj) < E.hamming(ha, hb)
        assert E.hamming(ha, ha) == 0


def test_hash_survives_resize(frames: dict[str, np.ndarray]) -> None:
    from PIL import Image

    small = np.asarray(Image.fromarray(frames["a"]).resize((160, 112)))
    assert E.hamming(E.dhash(frames["a"]), E.dhash(small)) <= 6
    assert E.hamming(E.phash(frames["a"]), E.phash(small)) <= 6


def test_hash_to_signs() -> None:
    v = E.hash_to_signs(0b101, bits=3)
    assert v.tolist() == [1.0, -1.0, 1.0]


def test_backend_registry_and_protocol() -> None:
    be = E.get_backend("spectral")
    assert isinstance(be, E.EmbeddingBackend)
    assert E.available_backends()["spectral"] is True
    with pytest.raises(ValueError):
        E.get_backend("nope")


@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="torch is installed")
def test_optional_backends_fail_with_install_hint() -> None:
    with pytest.raises(E.BackendUnavailable, match="framecull\\[torch\\]"):
        E.get_backend("torchvision:resnet18")
    with pytest.raises(E.BackendUnavailable, match="framecull\\[clip\\]"):
        E.get_backend("clip")


def test_prompt_probability_prefers_closer_prompt() -> None:
    img = E.l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    pos = np.array([[1.0, 0.0]], dtype=np.float32)
    neg = np.array([[0.0, 1.0]], dtype=np.float32)
    p = E.prompt_probability(img, pos, neg)
    assert p[0] > 0.99 and p[1] < 0.01


@pytest.mark.skipif(importlib.util.find_spec("torchvision") is None, reason="torchvision missing")
def test_torchvision_backend_shapes(frames: dict[str, np.ndarray]) -> None:  # pragma: no cover
    be = E.get_backend("torchvision:resnet18", device="cpu")
    e = be.embed([frames["a"], frames["b"]])
    assert e.shape == (2, be.dim) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
