from __future__ import annotations

import numpy as np
import pytest

from best_shot import imageops as io


def test_box_blur_preserves_constant_and_mean(rng: np.random.Generator) -> None:
    const = np.full((40, 50), 0.3, dtype=np.float32)
    assert np.allclose(io.box_blur(const, 3), 0.3, atol=1e-6)
    noisy = rng.random((64, 64)).astype(np.float32)
    blurred = io.box_blur(noisy, 4)
    assert blurred.shape == noisy.shape
    assert blurred.std() < noisy.std() / 3


def test_gaussian_blur_reduces_laplacian_energy(rng: np.random.Generator) -> None:
    img = rng.random((80, 80)).astype(np.float32)
    before = np.abs(io.laplacian(img)).mean()
    after = np.abs(io.laplacian(io.gaussian_blur(img, 2.0))).mean()
    assert after < before * 0.25


def test_sobel_detects_vertical_edge() -> None:
    img = np.zeros((20, 20), dtype=np.float32)
    img[:, 10:] = 1.0
    gx, gy = io.sobel(img)
    assert gx[10, 9:11].max() > 0.4
    assert np.abs(gy).max() < 1e-6


def test_noise_sigma_estimates_gaussian_noise(rng: np.random.Generator) -> None:
    clean = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (200, 1))
    noisy = clean + rng.normal(0, 0.05, clean.shape).astype(np.float32)
    assert io.noise_sigma(noisy) == pytest.approx(0.05, rel=0.15)


def test_disk_and_motion_kernels_are_normalised() -> None:
    for k in (io.disk_kernel(4.5), io.motion_kernel(9, 30)):
        assert k.sum() == pytest.approx(1.0, abs=1e-5)
        assert (k >= 0).all()


def test_fft_convolve_matches_identity_and_blurs(rng: np.random.Generator) -> None:
    img = rng.random((50, 60)).astype(np.float32)
    ident = np.zeros((3, 3), dtype=np.float32)
    ident[1, 1] = 1
    assert np.allclose(io.fft_convolve(img, ident), img, atol=1e-5)
    blurred = io.fft_convolve(img, io.disk_kernel(3))
    assert blurred.shape == img.shape and blurred.std() < img.std()


def test_tile_mean_and_grid() -> None:
    img = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert io.tile_mean(img, (2, 2)).tolist() == [[2.5, 4.5], [10.5, 12.5]]
    assert io.grid_for(600, 900, 24) == (16, 24)
    assert io.grid_for(900, 600, 24) == (24, 16)
    with pytest.raises(ValueError):
        io.tile_view(np.zeros((3, 3), dtype=np.float32), (8, 8))


def test_fit_size_and_resize() -> None:
    assert io.fit_size(4000, 3000, 1000) == (1000, 750)
    assert io.fit_size(300, 200, 1000) == (300, 200)
    out = io.resize(np.ones((30, 40, 3), dtype=np.float32), (20, 15))
    assert out.shape == (15, 20, 3)
