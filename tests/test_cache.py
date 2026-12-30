from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import numpy as np
import pytest

from best_shot.cache import FeatureCache, default_cache_path


def test_array_roundtrip_preserves_dtype_and_shape(tmp_path: Path) -> None:
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 7
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        cache.put_array("h1", "quality", "q1", arr)
        cache.flush()
        got = cache.get_array("h1", "quality", "q1")
    assert got is not None and got.dtype == np.float32 and got.shape == (2, 3, 4)
    assert np.array_equal(got, arr)


def test_cache_persists_across_connections(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    with FeatureCache(path) as cache:
        cache.put_json("h", "meta", "1", {"a": 1, "b": [1, 2]})
    with FeatureCache(path) as cache:
        assert cache.get_json("h", "meta", "1") == {"a": 1, "b": [1, 2]}


def test_version_and_extractor_isolate_rows(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        cache.put_array("h", "embed:spectral", "1", np.ones(3, dtype=np.float32))
        assert cache.get_array("h", "embed:spectral", "2") is None
        assert cache.get_array("h", "quality", "1") is None
        assert cache.get_array("h", "embed:spectral", "1") is not None


def test_pending_writes_are_readable_before_flush(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        cache.put_array("h", "x", "1", np.zeros(2, dtype=np.int64))
        assert cache.get_array("h", "x", "1") is not None
        assert cache.stats.hits == 1


def test_hit_miss_stats(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        cache.get_array("nope", "x", "1")
        cache.put_array("h", "x", "1", np.zeros(1, dtype=np.float32))
        cache.flush()
        cache.get_array("h", "x", "1")
        assert (cache.stats.hits, cache.stats.misses, cache.stats.writes) == (1, 1, 1)
        assert cache.stats.hit_rate == 0.5


def test_object_arrays_are_rejected(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache, pytest.raises(TypeError):
        cache.put_array("h", "x", "1", np.array([object()], dtype=object))


def test_prune_removes_stale_versions(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        for v in ("1", "2"):
            cache.put_array("h", "quality", v, np.zeros(1, dtype=np.float32))
        cache.put_array("h", "embed", "1", np.zeros(1, dtype=np.float32))
        deleted = cache.prune([("quality", "2"), ("embed", "1")])
        assert deleted == 1
        assert cache.count() == 2
        info = cache.info()
        assert {e["extractor"] for e in info["extractors"]} == {"quality", "embed"}


def test_clear(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:
        cache.put_json("h", "x", "1", 1)
        cache.flush()
        cache.clear()
        assert cache.count() == 0


def test_schema_mismatch_fails_loudly(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    FeatureCache(path).close()
    conn = sqlite3.connect(path)
    conn.execute("UPDATE meta SET value='999' WHERE key='schema'")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="schema"):
        FeatureCache(path)


def test_concurrent_writers_are_safe(tmp_path: Path) -> None:
    with FeatureCache(tmp_path / "c.sqlite") as cache:

        def work(start: int) -> None:
            for i in range(start, start + 50):
                cache.put_array(f"h{i}", "x", "1", np.full(4, i, dtype=np.float32))

        threads = [threading.Thread(target=work, args=(k * 50,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert cache.count("x") == 200


def test_default_path_respects_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_cache_path() == tmp_path / "best-shot" / "cache.sqlite"
