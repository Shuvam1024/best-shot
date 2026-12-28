from __future__ import annotations

import numpy as np
import pytest

from burstpick import quality as Q
from burstpick import synth
from burstpick.imageops import disk_kernel, fft_convolve, luma, motion_kernel, to_float


@pytest.fixture(scope="module")
def frame() -> np.ndarray:  # type: ignore[type-arg]
    rgb = synth.people_burst(3, "moving", frames=2, size=(640, 427))[0][0]
    return luma(to_float(rgb))


def test_burst_motion_ignores_defocus_and_flags_directional_blur(frame: np.ndarray) -> None:  # type: ignore[type-arg]
    ref = Q.directional_energy(frame)
    ref = ref / ref.sum()

    def score(img: np.ndarray) -> float:  # type: ignore[type-arg]
        e = Q.directional_energy(img)
        return Q.burst_motion(e / e.sum(), ref)[0]

    assert score(frame) == pytest.approx(0.0, abs=1e-6)
    assert score(fft_convolve(frame, disk_kernel(3.0))) < 0.3
    for angle in (0.0, 45.0, 90.0, 135.0):
        assert score(fft_convolve(frame, motion_kernel(14.0, angle))) > 0.6


def test_burst_motion_direction(frame: np.ndarray) -> None:  # type: ignore[type-arg]
    ref = Q.directional_energy(frame)
    e = Q.directional_energy(fft_convolve(frame, motion_kernel(16.0, 90.0)))
    assert Q.burst_motion(e / e.sum(), ref / ref.sum())[1] == 90


def test_motion_score_grows_with_kernel_length(frame: np.ndarray) -> None:  # type: ignore[type-arg]
    ref = Q.directional_energy(frame)
    ref = ref / ref.sum()
    s = []
    for n in (2.0, 6.0, 12.0):
        e = Q.directional_energy(fft_convolve(frame, motion_kernel(n, 0.0)))
        s.append(Q.burst_motion(e / e.sum(), ref)[0])
    assert s == sorted(s) and s[-1] > s[0]


def test_spectral_anisotropy_reports_direction(frame: np.ndarray) -> None:  # type: ignore[type-arg]
    a0, _ = Q.motion_blur_estimate(frame)
    a1, ang = Q.motion_blur_estimate(fft_convolve(frame, motion_kernel(16.0, 0.0)))
    assert a1 > a0
    assert ang < 30 or ang > 150


def test_face_composition() -> None:
    good, cropped = Q.face_composition([((0.45, 0.25, 0.1, 0.15), 1 / 3)])
    assert good > 0.9 and not cropped
    low, _ = Q.face_composition([((0.45, 0.55, 0.1, 0.15), 0.6)])
    assert low < good
    cut, cropped = Q.face_composition([((0.0, 0.25, 0.1, 0.15), 1 / 3)])
    assert cropped and cut < good
    assert Q.face_composition([]) == (0.0, False)
