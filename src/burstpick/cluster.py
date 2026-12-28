"""Two-stage burst and near-duplicate clustering.

Stage 1 (time): frames captured within the burst window are linked when their embeddings
agree, which survives a subject moving across the frame. Stage 2 (content): a close dHash
plus a high cosine similarity links re-shoots taken minutes apart. Connected components
are then re-split with average-linkage agglomerative clustering so that A~B~C chains do
not merge unrelated A and C.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .embeddings import hamming
from .imageops import FloatArray

ClusterKind = Literal["burst", "duplicate", "shot", "single"]


@dataclass(frozen=True)
class ClusterConfig:
    burst_window_s: float = 2.0
    burst_similarity: float = 0.55
    rapid_window_s: float = 0.6
    rapid_similarity: float = 0.30
    duplicate_similarity: float = 0.88
    duplicate_hamming: int = 14
    split_similarity: float = 0.30
    shot_split_similarity: float = 0.50
    block_rows: int = 1024
    max_split_size: int = 400


@dataclass
class Cluster:
    id: int
    members: list[int]
    kind: ClusterKind
    edges: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.members)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def cosine_pairs(
    emb: FloatArray, threshold: float, block_rows: int = 1024
) -> Iterator[tuple[int, int, float]]:
    """Yield (i, j, sim) with i < j and cosine >= threshold, one row block at a time."""
    n = emb.shape[0]
    for start in range(0, n, block_rows):
        sims = emb[start : start + block_rows] @ emb.T
        rows, cols = np.nonzero(sims >= threshold)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r
            if c > i:
                yield i, c, float(sims[r, c])


def average_linkage(sim: FloatArray, threshold: float) -> list[list[int]]:
    """Agglomerative clustering on a similarity matrix; merge while average sim >= threshold."""
    m = sim.shape[0]
    groups: list[list[int]] = [[i] for i in range(m)]
    s = sim.astype(np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    alive = np.ones(m, dtype=bool)
    while alive.sum() > 1:
        masked = np.where(alive[:, None] & alive[None, :], s, -np.inf)
        flat = int(np.argmax(masked))
        a, b = divmod(flat, m)
        if masked[a, b] < threshold:
            break
        na, nb = len(groups[a]), len(groups[b])
        s[a, :] = (na * s[a, :] + nb * s[b, :]) / (na + nb)
        s[:, a] = s[a, :]
        s[a, a] = -np.inf
        groups[a] += groups[b]
        groups[b] = []
        alive[b] = False
    return [sorted(g) for g in groups if g]


def cluster_frames(
    timestamps: Sequence[float | None],
    embeddings: FloatArray,
    dhashes: Sequence[int],
    config: ClusterConfig | None = None,
    groups: Sequence[int | None] | None = None,
) -> list[Cluster]:
    """Group frames into bursts, duplicates, video shots and singles.

    Frames are referred to by their index in the input sequences. If groups is given
    (video shot ids), each group starts as one cluster and is re-split by content.
    """
    cfg = config or ClusterConfig()
    n = len(timestamps)
    if embeddings.shape[0] != n or len(dhashes) != n:
        raise ValueError("timestamps, embeddings and dhashes must have the same length")
    if n == 0:
        return []
    uf = _UnionFind(n)
    edge_kind: dict[tuple[int, int], str] = {}

    def link(i: int, j: int, kind: str) -> None:
        uf.union(i, j)
        edge_kind.setdefault((min(i, j), max(i, j)), kind)

    if groups is not None:
        first: dict[int, int] = {}
        for i, g in enumerate(groups):
            if g is None:
                continue
            if g in first:
                link(first[g], i, "shot")
            else:
                first[g] = i
    else:
        order = sorted(range(n), key=lambda i: (timestamps[i] is None, timestamps[i] or 0.0, i))
        for pos, i in enumerate(order):
            ti = timestamps[i]
            for j in order[pos + 1 :]:
                tj = timestamps[j]
                if ti is None or tj is None:
                    # No capture time: only the next frame in file order is a burst candidate,
                    # and it must look more alike to compensate.
                    if (
                        tj is None
                        and ti is None
                        and j == order[pos + 1]
                        and float(embeddings[i] @ embeddings[j]) >= cfg.burst_similarity + 0.15
                    ):
                        link(i, j, "burst")
                    break
                if tj - ti > cfg.burst_window_s:
                    break
                # Frames a few hundred ms apart are almost surely the same moment, so
                # they need far less visual agreement than frames seconds apart.
                need = (
                    cfg.rapid_similarity if tj - ti <= cfg.rapid_window_s else cfg.burst_similarity
                )
                if float(embeddings[i] @ embeddings[j]) >= need:
                    link(i, j, "burst")
        for i, j, _ in cosine_pairs(embeddings, cfg.duplicate_similarity, cfg.block_rows):
            if hamming(dhashes[i], dhashes[j]) <= cfg.duplicate_hamming:
                link(i, j, "duplicate")

    comps: dict[int, list[int]] = {}
    for i in range(n):
        comps.setdefault(uf.find(i), []).append(i)

    split_at = cfg.shot_split_similarity if groups is not None else cfg.split_similarity
    final: list[list[int]] = []
    for members in comps.values():
        if 2 < len(members) <= cfg.max_split_size:
            sub = embeddings[members] @ embeddings[members].T
            for part in average_linkage(sub, split_at):
                final.append([members[k] for k in part])
        else:
            final.append(sorted(members))

    final.sort(key=lambda ms: min(ms))
    clusters: list[Cluster] = []
    for cid, members in enumerate(final):
        mset = set(members)
        kinds: dict[str, int] = {}
        for (a, b), k in edge_kind.items():
            if a in mset and b in mset:
                kinds[k] = kinds.get(k, 0) + 1
        kind: ClusterKind
        if len(members) == 1:
            kind = "single"
        elif groups is not None:
            kind = "shot"
        elif kinds.get("burst", 0) == 0 and kinds.get("duplicate", 0) > 0:
            kind = "duplicate"
        else:
            kind = "burst"
        clusters.append(Cluster(id=cid, members=sorted(members), kind=kind, edges=kinds))
    return clusters


def labels_from_clusters(clusters: Sequence[Cluster], n: int) -> list[int]:
    labels = [-1] * n
    for c in clusters:
        for m in c.members:
            labels[m] = c.id
    return labels


def adjusted_rand_index(a: Sequence[int], b: Sequence[int]) -> float:
    """Adjusted Rand index between two labelings (1.0 = identical partitions)."""
    from math import comb

    if len(a) != len(b):
        raise ValueError("labelings differ in length")
    n = len(a)
    if n < 2:
        return 1.0
    pairs: dict[tuple[int, int], int] = {}
    ca: dict[int, int] = {}
    cb: dict[int, int] = {}
    for x, y in zip(a, b, strict=True):
        pairs[(x, y)] = pairs.get((x, y), 0) + 1
        ca[x] = ca.get(x, 0) + 1
        cb[y] = cb.get(y, 0) + 1
    index = sum(comb(v, 2) for v in pairs.values())
    sa = sum(comb(v, 2) for v in ca.values())
    sb = sum(comb(v, 2) for v in cb.values())
    expected = sa * sb / comb(n, 2)
    max_index = (sa + sb) / 2
    if max_index == expected:
        return 1.0
    return float((index - expected) / (max_index - expected))
