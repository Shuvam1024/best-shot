"""A small, bounded pool of non-thread-safe objects (MediaPipe tasks, OpenCV detectors).

Analysis runs in a fresh thread pool on every run, so per-thread caches would build a
new model instance per thread per run and never free them. Instead, a thread borrows an
idle instance for one call and returns it; the pool only grows to the peak number of
threads that ever ran at once, and the instances are closed at interpreter exit.
"""

from __future__ import annotations

import atexit
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Generic, TypeVar, cast

T = TypeVar("T")


class TaskPool(Generic[T]):
    def __init__(self, factory: Callable[[], T], close: Callable[[T], None] | None = None) -> None:
        self._factory = factory
        self._close = close
        self._idle: list[T] = []
        self._lock = threading.Lock()
        atexit.register(self.close_all)

    @contextmanager
    def borrow(self) -> Iterator[T]:
        with self._lock:
            ready = bool(self._idle)
            obj = self._idle.pop() if ready else None
        if not ready:
            obj = self._factory()
        try:
            yield cast(T, obj)
        finally:
            with self._lock:
                self._idle.append(cast(T, obj))

    def close_all(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        if self._close is not None:
            for obj in idle:
                self._close(obj)


_POOLS: dict[str, TaskPool[Any]] = {}
_POOLS_LOCK = threading.Lock()


def shared_pool(
    key: str, factory: Callable[[], T], close: Callable[[T], None] | None = None
) -> TaskPool[T]:
    """One process-wide pool per model file, shared by every backend built for a run."""
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = TaskPool(factory, close)
            _POOLS[key] = pool
    return cast(TaskPool[T], pool)
