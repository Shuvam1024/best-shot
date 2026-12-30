from __future__ import annotations

import pytest

from best_shot import faces as F
from best_shot.pipeline import CullConfig


def test_auto_is_the_default() -> None:
    assert CullConfig().faces == "auto"


def test_auto_uses_the_trained_detector_when_the_extra_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Fake:
        name = "landmarker"
        version = "x"

        def detect(self, rgb: object) -> list[F.FaceDetection]:
            return []

    monkeypatch.setitem(F._BACKENDS, "landmarker", Fake)
    backend, hint = F.resolve_face_backend("auto")
    assert backend.name == "landmarker" and hint is None


def test_auto_falls_back_with_an_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*_: object, **__: object) -> None:
        raise F.FaceBackendUnavailable("mediapipe is not installed")

    monkeypatch.setitem(F._BACKENDS, "landmarker", missing)
    backend, hint = F.resolve_face_backend("auto")
    assert backend.name == "lightweight"
    assert hint is not None and "best-shot[detect]" in hint and "\n" not in hint


def test_an_explicit_backend_is_never_swapped(monkeypatch: pytest.MonkeyPatch) -> None:
    backend, hint = F.resolve_face_backend("lightweight")
    assert backend.name == "lightweight" and hint is None
