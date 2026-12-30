from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from best_shot import models as M


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[str, bytes]:
    payload = b"weights" * 100
    spec = M.ModelSpec(
        name="tiny",
        filename="tiny.task",
        url="https://example.invalid/tiny.task",
        sha256=hashlib.sha256(payload).hexdigest(),
        bytes=len(payload),
        license="Apache-2.0",
        source="test",
    )
    monkeypatch.setitem(M.MODELS, "tiny", spec)
    monkeypatch.setenv("BEST_SHOT_MODELS", str(tmp_path / "models"))
    return "tiny", payload


def test_fetch_downloads_verifies_and_caches(
    fake_model: tuple[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    name, payload = fake_model
    calls: list[str] = []

    def fake_urlopen(url: str, timeout: float = 0) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(M, "urlopen", fake_urlopen)
    path = M.model_path(name)
    assert path.read_bytes() == payload
    assert M.model_path(name) == path  # second call is served from the cache
    assert len(calls) == 1


def test_a_corrupt_download_is_rejected_and_removed(
    fake_model: tuple[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    name, _ = fake_model
    monkeypatch.setattr(M, "urlopen", lambda url, timeout=0: io.BytesIO(b"tampered"))
    with pytest.raises(M.ModelUnavailable, match="checksum"):
        M.model_path(name)
    assert not list(M.models_dir().glob("*"))


def test_offline_mode_names_the_fetch_command(fake_model: tuple[str, bytes]) -> None:
    name, _ = fake_model
    with pytest.raises(M.ModelUnavailable, match="best-shot models fetch"):
        M.model_path(name, fetch=False)


def test_registry_pins_the_detection_models() -> None:
    assert {"face_detector", "face_landmarker", "object_detector"} <= set(M.MODELS)
    for spec in M.MODELS.values():
        assert len(spec.sha256) == 64 and spec.bytes > 0 and spec.license in {"Apache-2.0", "MIT"}


def test_native_libraries_are_told_to_keep_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GLOG_minloglevel", "TF_CPP_MIN_LOG_LEVEL", "OPENCV_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    M.quiet_native_logs()
    import os

    assert os.environ["OPENCV_LOG_LEVEL"] == "ERROR"
