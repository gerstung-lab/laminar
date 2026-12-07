# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The molecular graph of the local encoder (Section 2.2, Appendix C.3): each transcript receives messages from at
most k neighbors drawn uniformly at random within radius r0.

Balls with at most ``ENUMERATE`` members are listed exactly with a KD-tree and k members are drawn without
replacement; denser balls are sampled by rejection on an r0 grid, which is exactly uniform and needs memory
linear in the number of points. Self-edges are excluded (the encoder adds one self-loop per node).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

ENUMERATE = 64      # balls up to this size are listed exactly
ROUNDS = 24         # rejection rounds for dense balls before the exact fallback
KD_LEAF = 16       # points per KD-tree leaf (speed only)
DENSE_FACTOR = 3    # a point whose 3x3 grid block holds more than DENSE_FACTOR * ENUMERATE points is dense


def local_graph(points: np.ndarray, k: int, r0: float, rng: np.random.Generator, threads: int = 1
                ) -> torch.Tensor:
    """Directed edges (2, E) as (source, target): for every point, up to ``k`` distinct sources within ``r0``.

    Example:
        >>> import numpy as np
        >>> from laminar.graph import local_graph
        >>> local_graph(np.random.rand(100, 2) * 50, 8, 15.0, np.random.default_rng(0)).shape[0]
        2
    """
    from scipy.spatial import cKDTree
    n = points.shape[0]
    if n < 2:
        return torch.empty(2, 0, dtype=torch.long)
    pts = np.asarray(points, dtype=np.float64)
    tree = cKDTree(pts, leafsize=KD_LEAF, balanced_tree=False, compact_nodes=False)
    workers = max(1, int(threads))
    kq = min(ENUMERATE, n - 1)
    cell = np.floor(pts / r0).astype(np.int64)
    span = cell.max(0) - cell.min(0) + 3
    key = (cell[:, 0] - cell.min(0)[0] + 1) * span[1] + (cell[:, 1] - cell.min(0)[1] + 1)
    order = np.argsort(key, kind="stable")
    uniq, start, count = np.unique(key[order], return_index=True, return_counts=True)
    offs = np.array([dx * span[1] + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    block = np.zeros(n, dtype=np.int64)
    for off in offs:
        pos = np.searchsorted(uniq, key + off)
        hit = (pos < uniq.size) & (uniq[np.minimum(pos, uniq.size - 1)] == key + off)
        block += np.where(hit, count[np.minimum(pos, uniq.size - 1)], 0)
    full = block > DENSE_FACTOR * kq
    src_l, dst_l = [], []
    maybe = np.flatnonzero(~full)
    if maybe.size:
        _, idx = tree.query(pts[maybe], k=kq + 1, distance_upper_bound=r0, workers=workers)
        idx = np.asarray(idx, dtype=np.int64).reshape(maybe.size, kq + 1)
        valid = (idx != n) & (idx != maybe[:, None])
        mfull = valid.sum(1) >= kq
        full[maybe[mfull]] = True
        keys = np.where(valid, rng.random(idx.shape), np.inf)
        take = np.argsort(keys, axis=1, kind="stable")[:, :k]
        chosen, ok = np.take_along_axis(idx, take, 1), np.take_along_axis(valid, take, 1)
        ok &= ~mfull[:, None]
        src_l.append(chosen[ok])
        dst_l.append(np.broadcast_to(maybe[:, None], chosen.shape)[ok])
    if not full.any():
        return torch.from_numpy(np.stack([src_l[0], dst_l[0]]).astype(np.int64))
    src, dst = _sample_dense(pts, np.flatnonzero(full), k, r0, kq, rng, tree, workers, key, uniq, start, count,
                             order, offs)
    src_l.append(src)
    dst_l.append(dst)
    return torch.from_numpy(np.stack([np.concatenate(src_l), np.concatenate(dst_l)]).astype(np.int64))


def _sample_dense(pts: np.ndarray, dense: np.ndarray, k: int, r0: float, kq: int, rng: np.random.Generator,
                  tree: Any, workers: int, key: np.ndarray, uniq: np.ndarray, start: np.ndarray, count: np.ndarray,
                  order: np.ndarray, offs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """k uniform draws within r0 for points in dense balls: rejection on the 3x3 grid block, exact fallback."""
    n = pts.shape[0]
    nk = key[dense][:, None] + offs[None, :]
    pos = np.searchsorted(uniq, nk)
    hit = (pos < uniq.size) & (uniq[np.minimum(pos, uniq.size - 1)] == nk)
    cnt = np.where(hit, count[np.minimum(pos, uniq.size - 1)], 0)
    st = np.where(hit, start[np.minimum(pos, uniq.size - 1)], 0)
    cum = np.cumsum(cnt, axis=1)
    tot = cum[:, -1]
    picks = np.full((dense.size, k), -1, dtype=np.int64)
    have = np.zeros(dense.size, dtype=np.int64)
    act = np.arange(dense.size)
    for _ in range(ROUNDS):
        act = act[have[act] < k]
        if act.size == 0:
            break
        da = dense[act]
        u = rng.random((act.size, k)) * tot[act, None]
        c = (u[:, :, None] >= cum[act][:, None, :]).sum(-1)
        within = (u - np.where(c > 0, np.take_along_axis(cum[act], np.maximum(c - 1, 0), 1) * (c > 0), 0)
                  ).astype(np.int64)
        j = order[np.take_along_axis(st[act], c, 1) + within]
        d2 = ((pts[j] - pts[da][:, None]) ** 2).sum(-1)
        okp = (d2 <= r0 * r0) & (j != da[:, None])
        for col in range(k):
            cand = np.where(okp[:, col], j[:, col], -1)
            dup = (picks[act] == cand[:, None]).any(1)
            take = (cand >= 0) & ~dup & (have[act] < k)
            rows = act[take]
            picks[rows, have[rows]] = cand[take]
            have[rows] += 1
    short = np.flatnonzero(have < k)
    if short.size:
        da = dense[short]
        _, idxf = tree.query(pts[da], k=kq + 1, distance_upper_bound=r0, workers=workers)
        idxf = np.asarray(idxf, dtype=np.int64).reshape(short.size, kq + 1)
        validf = (idxf != n) & (idxf != da[:, None])
        keysf = np.where(validf, rng.random(idxf.shape), np.inf)
        takef = np.argsort(keysf, axis=1, kind="stable")[:, :k]
        chosenf = np.take_along_axis(idxf, takef, 1)
        okf = np.take_along_axis(validf, takef, 1)
        picks[short, :chosenf.shape[1]] = np.where(okf, chosenf, -1)   # fewer than k columns in a window of <= k points
        have[short] = okf.sum(1)
    got = picks >= 0
    return picks[got], np.broadcast_to(dense[:, None], picks.shape)[got]

