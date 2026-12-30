from __future__ import annotations

import http.client
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from best_shot import faces as F
from best_shot import models as M
from best_shot.taskpool import TaskPool


def test_task_objects_stay_bounded_across_many_thread_pools() -> None:
    made: list[object] = []
    pool: TaskPool[object] = TaskPool(lambda: made.append(object()) or made[-1])
    barrier = threading.Barrier(4)

    def use(_: int) -> None:
        with pool.borrow():
            barrier.wait(timeout=5)

    for _ in range(6):  # six analysis runs, each with a fresh 4-thread pool
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(use, range(4)))
    assert len(made) == 4


def test_a_borrowed_object_is_never_shared_between_threads() -> None:
    pool: TaskPool[list[int]] = TaskPool(list)
    seen: list[int] = []
    lock = threading.Lock()

    def use(i: int) -> None:
        with pool.borrow() as obj:
            obj.append(i)
            with lock:
                seen.append(id(obj))
            obj.clear()

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(use, range(200)))
    assert len(set(seen)) <= 8


def test_closing_the_pool_closes_idle_objects() -> None:
    closed: list[int] = []
    pool: TaskPool[int] = TaskPool(lambda: 7, close=closed.append)
    with pool.borrow():
        pass
    pool.close_all()
    assert closed == [7]


def test_a_cut_off_download_becomes_model_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = M.ModelSpec("tiny", "tiny.bin", "https://example.invalid/t", "0" * 64, 10, "MIT", "t")
    monkeypatch.setitem(M.MODELS, "tiny", spec)
    monkeypatch.setenv("BEST_SHOT_MODELS", str(tmp_path))

    class Dropped(io.BytesIO):
        def read(self, *_: object) -> bytes:
            raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(M, "urlopen", lambda url, timeout=0: Dropped())
    with pytest.raises(M.ModelUnavailable):
        M.model_path("tiny")
    assert not list(tmp_path.glob("*"))


def test_auto_falls_back_when_the_models_cannot_be_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(*_: object, **__: object) -> None:
        raise M.ModelUnavailable("face_landmarker: download failed")

    monkeypatch.setitem(F._BACKENDS, "landmarker", offline)
    backend, hint = F.resolve_face_backend("auto")
    assert backend.name == "lightweight" and hint is not None and "download failed" in hint


@pytest.mark.parametrize(
    ("box", "expect_none"),
    [
        ((100.0, 100.0, 40.0, 40.0), False),
        ((-2.0, 10.0, 40.0, 40.0), False),  # slightly past the left edge: padded
        ((700.0, 100.0, 40.0, 40.0), True),  # window entirely right of the image
        ((100.0, -300.0, 40.0, 40.0), True),  # window entirely above the image
    ],
)
def test_crop_windows_are_clamped_or_rejected(
    box: tuple[float, float, float, float], expect_none: bool
) -> None:
    win = F.crop_window(box, 640, 480)
    if expect_none:
        assert win is None
        return
    assert win is not None
    x0, y0, side = win
    assert side > 0 and x0 < 640 and y0 < 480 and x0 + side > 0 and y0 + side > 0
