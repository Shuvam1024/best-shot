"""Content-addressed SQLite store for features, embeddings and hashes.

Rows are keyed by (content_hash, extractor, version). Arrays are stored as raw bytes plus
dtype and shape, never pickled, so a cache file shared between machines cannot execute
code. Bumping an extractor's version string invalidates its rows without a migration.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS features (
    content_hash TEXT NOT NULL,
    extractor    TEXT NOT NULL,
    version      TEXT NOT NULL,
    kind         TEXT NOT NULL,
    dtype        TEXT,
    shape        TEXT,
    payload      BLOB NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (content_hash, extractor, version)
);
CREATE INDEX IF NOT EXISTS features_extractor ON features (extractor, version);
"""

_ALLOWED_DTYPES = frozenset({"float32", "float64", "int64", "int32", "uint8", "uint64", "bool"})


def default_cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "best-shot" / "cache.sqlite"


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class FeatureCache:
    """Thread-safe feature store. Use as a context manager or call close()."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else default_cache_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._lock = threading.RLock()
        self._pending: list[tuple[Any, ...]] = []
        self.stats = CacheStats()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            if row is None:
                self._conn.execute("INSERT INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
            elif row[0] != SCHEMA_VERSION:
                raise RuntimeError(
                    f"cache schema {row[0]} != {SCHEMA_VERSION}; delete {self.path} to rebuild"
                )
            self._conn.commit()

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> FeatureCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.flush()
            self._conn.close()

    @contextmanager
    def batch(self) -> Iterator[FeatureCache]:
        """Group writes into one transaction (flushed on exit)."""
        try:
            yield self
        finally:
            self.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._pending:
                return
            self._conn.executemany(
                "INSERT OR REPLACE INTO features VALUES (?, ?, ?, ?, ?, ?, ?, ?)", self._pending
            )
            self._conn.commit()
            self.stats.writes += len(self._pending)
            self._pending.clear()

    # ------------------------------------------------------------------ raw access
    def _get(self, key: str, extractor: str, version: str) -> tuple[Any, ...] | None:
        with self._lock:
            for row in reversed(self._pending):
                if row[0] == key and row[1] == extractor and row[2] == version:
                    self.stats.hits += 1
                    return (row[3], row[4], row[5], row[6])
            got = self._conn.execute(
                "SELECT kind, dtype, shape, payload FROM features "
                "WHERE content_hash=? AND extractor=? AND version=?",
                (key, extractor, version),
            ).fetchone()
        if got is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return tuple(got)

    # ------------------------------------------------------------------ typed API
    def put_array(self, key: str, extractor: str, version: str, array: NDArray[Any]) -> None:
        arr = np.ascontiguousarray(array)
        dtype = arr.dtype.newbyteorder("<") if arr.dtype.byteorder == ">" else arr.dtype
        if dtype.name not in _ALLOWED_DTYPES:
            raise TypeError(f"unsupported dtype for cache: {arr.dtype}")
        row = (
            key, extractor, version, "array", dtype.name, json.dumps(list(arr.shape)),
            arr.astype(dtype.newbyteorder("<"), copy=False).tobytes(), time.time(),
        )  # fmt: skip
        with self._lock:
            self._pending.append(row)

    def get_array(self, key: str, extractor: str, version: str) -> NDArray[Any] | None:
        row = self._get(key, extractor, version)
        if row is None:
            return None
        kind, dtype, shape, payload = row
        if kind != "array" or dtype not in _ALLOWED_DTYPES:
            return None
        arr = np.frombuffer(payload, dtype=np.dtype(dtype).newbyteorder("<"))
        return arr.reshape(json.loads(shape)).astype(np.dtype(dtype), copy=True)

    def put_json(self, key: str, extractor: str, version: str, value: Any) -> None:
        payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
        with self._lock:
            self._pending.append(
                (key, extractor, version, "json", None, None, payload, time.time())
            )

    def get_json(self, key: str, extractor: str, version: str) -> Any | None:
        row = self._get(key, extractor, version)
        if row is None or row[0] != "json":
            return None
        return json.loads(bytes(row[3]).decode())

    # ------------------------------------------------------------------ maintenance
    def count(self, extractor: str | None = None) -> int:
        self.flush()
        with self._lock:
            if extractor is None:
                return int(self._conn.execute("SELECT COUNT(*) FROM features").fetchone()[0])
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM features WHERE extractor=?", (extractor,)
                ).fetchone()[0]
            )

    def info(self) -> dict[str, Any]:
        self.flush()
        with self._lock:
            rows = self._conn.execute(
                "SELECT extractor, version, COUNT(*), SUM(LENGTH(payload)) "
                "FROM features GROUP BY extractor, version ORDER BY extractor, version"
            ).fetchall()
        size = self.path.stat().st_size if self.path.exists() else 0
        return {
            "path": str(self.path),
            "file_bytes": size,
            "extractors": [
                {"extractor": e, "version": v, "rows": int(n), "payload_bytes": int(b or 0)}
                for e, v, n, b in rows
            ],
        }

    def prune(self, current: Iterable[tuple[str, str]]) -> int:
        """Delete rows whose (extractor, version) is not in current. Returns rows deleted."""
        self.flush()
        keep = set(current)
        with self._lock:
            rows = self._conn.execute("SELECT DISTINCT extractor, version FROM features").fetchall()
            deleted = 0
            for extractor, version in rows:
                if (extractor, version) not in keep:
                    cur = self._conn.execute(
                        "DELETE FROM features WHERE extractor=? AND version=?", (extractor, version)
                    )
                    deleted += cur.rowcount
            self._conn.commit()
            self._conn.execute("VACUUM")
        return deleted

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()
            self._conn.execute("DELETE FROM features")
            self._conn.commit()
            self._conn.execute("VACUUM")
