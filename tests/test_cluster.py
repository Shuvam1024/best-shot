from __future__ import annotations

import numpy as np
import pytest

from best_shot import cluster as C
from best_shot.embeddings import l2_normalize


def _emb(
    rng: np.random.Generator, centers: list[int], noise: float = 0.05, dim: int = 32
) -> np.ndarray:
    base = rng.normal(size=(max(centers) + 1, dim))
    return l2_normalize(base[centers] + rng.normal(scale=noise, size=(len(centers), dim)))


def test_time_window_groups_bursts(rng: np.random.Generator) -> None:
    ts = [0.0, 0.1, 0.2, 30.0, 30.1, 90.0]
    emb = _emb(rng, [0, 0, 0, 1, 1, 2])
    clusters = C.cluster_frames(ts, emb, [0] * 6)
    assert [c.members for c in clusters] == [[0, 1, 2], [3, 4], [5]]
    assert [c.kind for c in clusters] == ["burst", "burst", "single"]


def test_time_gap_splits_even_identical_frames_without_hash_match(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 0], noise=0.0)
    clusters = C.cluster_frames([0.0, 100.0], emb, [0, 2**64 - 1])
    assert len(clusters) == 2


def test_duplicates_link_across_time(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 1, 0], noise=0.01)
    clusters = C.cluster_frames([0.0, 50.0, 400.0], emb, [123, 999, 123])
    kinds = {tuple(c.members): c.kind for c in clusters}
    assert kinds[(0, 2)] == "duplicate"


def test_dissimilar_frames_in_window_stay_apart(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 1], noise=0.0)
    clusters = C.cluster_frames([0.0, 1.5], emb, [0, 1])
    assert len(clusters) == 2


def test_rapid_frames_need_less_agreement() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = l2_normalize(np.array([0.6, 0.8], dtype=np.float32))  # cosine 0.6 -> 0.6 vs 0.55 ok
    c = l2_normalize(np.array([0.4, 0.92], dtype=np.float32))  # cosine ~0.4
    emb = np.stack([a, c])
    assert len(C.cluster_frames([0.0, 0.2], emb, [0, 0])) == 1
    assert len(C.cluster_frames([0.0, 1.5], emb, [0, 0])) == 2
    assert len(C.cluster_frames([0.0, 1.5], np.stack([a, b]), [0, 0])) == 1


def test_frames_without_time_use_file_order(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 0, 1, 1], noise=0.01)
    clusters = C.cluster_frames([None] * 4, emb, [1, 2, 3, 4])
    assert [c.members for c in clusters] == [[0, 1], [2, 3]]


def test_chains_are_split_by_average_linkage() -> None:
    # 0~1 and 1~2 pass the rapid threshold but 0 and 2 are opposites.
    e = l2_normalize(np.array([[1, 0], [0.7, 0.7], [0, 1], [-0.1, 1]], dtype=np.float32))
    clusters = C.cluster_frames(
        [0.0, 0.1, 0.2, 0.3], e, [0, 0, 0, 0], C.ClusterConfig(split_similarity=0.6)
    )
    assert len(clusters) >= 2
    assert not any({0, 2} <= set(c.members) for c in clusters)


def test_groups_make_shot_clusters(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 0, 0, 1, 1], noise=0.02)
    clusters = C.cluster_frames([0.0, 0.5, 1.0, 2.0, 2.5], emb, [0] * 5, groups=[0, 0, 0, 1, 1])
    assert [c.members for c in clusters] == [[0, 1, 2], [3, 4]]
    assert all(c.kind == "shot" for c in clusters)


def test_long_shot_with_scene_change_is_resplit(rng: np.random.Generator) -> None:
    emb = _emb(rng, [0, 0, 0, 1, 1, 1], noise=0.02)
    clusters = C.cluster_frames([float(i) for i in range(6)], emb, [0] * 6, groups=[0] * 6)
    assert len(clusters) == 2


def test_cosine_pairs_blocking_matches_bruteforce(rng: np.random.Generator) -> None:
    emb = _emb(rng, list(range(10)) * 3, noise=0.05)
    got = {(i, j) for i, j, _ in C.cosine_pairs(emb, 0.8, block_rows=7)}
    sims = emb @ emb.T
    want = {(i, j) for i in range(30) for j in range(i + 1, 30) if sims[i, j] >= 0.8}
    assert got == want and len(want) == 30


def test_average_linkage_threshold() -> None:
    s = np.array([[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]], dtype=np.float32)
    assert C.average_linkage(s, 0.5) == [[0, 1], [2]]
    assert C.average_linkage(s, 0.05) == [[0, 1, 2]]


def test_input_validation_and_empty() -> None:
    assert C.cluster_frames([], np.zeros((0, 4), dtype=np.float32), []) == []
    with pytest.raises(ValueError):
        C.cluster_frames([0.0], np.zeros((2, 4), dtype=np.float32), [0])


def test_adjusted_rand_index() -> None:
    assert C.adjusted_rand_index([0, 0, 1, 1], [5, 5, 7, 7]) == pytest.approx(1.0)
    assert C.adjusted_rand_index([0, 0, 1, 1], [0, 1, 0, 1]) < 0.01
    labels = C.labels_from_clusters([C.Cluster(0, [1], "single"), C.Cluster(1, [0, 2], "burst")], 3)
    assert labels == [1, 0, 1]
