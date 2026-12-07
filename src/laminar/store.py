# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""A section's transcripts bucketed on a 192 um grid, so any window is a few contiguous slices (data layout for
whole-section inference, Appendix C.10; not described in the paper).

Rows are sorted by grid cell (x-major, then y) with a stable sort, so rows within a grid cell keep their input
order. Every window is read from this layout, which is stored on disk as a folder of ``.npy`` arrays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GRID_UM = 192.0   # grid cell of the layout; any window touches only the grid cells it overlaps
SPAN_STEPS = 8    # float32 steps searched past a grid line for the extremes of a grid cell (grid_span)
_C1, _C2, _C3 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB   # splitmix64 constants


def hash_uniform(row: np.ndarray, col: np.ndarray | int, tag: int, seed: int = 0) -> np.ndarray:
    """Counter-based uniforms in [0, 1): a splitmix64 finalizer of (row, col, tag, seed)."""
    with np.errstate(over="ignore"):
        z = (np.asarray(row, np.uint64) * np.uint64(_C1)
             + np.asarray(col, np.uint64) * np.uint64(_C2)
             + np.uint64(((int(tag) + 1) * _C3 + int(seed) * _C1) & 0xFFFFFFFFFFFFFFFF))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(_C2)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(_C3)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def grid_index(v: np.ndarray, v0: float, w_cell: float) -> np.ndarray:
    """Return the grid column (or row) of coordinates ``v``: floor((v - v0) / w_cell), computed in float32 as a
    product with the reciprocal of ``w_cell``. This single computation buckets a store (including the pretraining
    sections), names each slot and bounds every window's lookup, so a transcript within rounding of a grid line
    falls in the same grid cell everywhere. It is monotone in ``v``: lo <= v <= hi gives
    grid_index(lo) <= grid_index(v) <= grid_index(hi)."""
    return np.floor((np.asarray(v, np.float32) - np.float32(v0)) * np.float32(1.0 / w_cell)).astype(np.int64)


def grid_span(index: np.ndarray, v0: float, w_cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the smallest and largest float32 coordinates that ``grid_index`` assigns to grid column (or row)
    ``index``: the cell's lines, shifted by the few rounding steps the computation takes past them."""
    index = np.asarray(index, np.int64)
    lo = np.float32(v0) + (index * w_cell).astype(np.float32)
    hi = np.float32(v0) + ((index + 1) * w_cell).astype(np.float32)
    down, up = np.float32(-np.inf), np.float32(np.inf)
    for _ in range(SPAN_STEPS):
        lo, hi = np.nextafter(lo, down, dtype=np.float32), np.nextafter(hi, up, dtype=np.float32)
    for _ in range(4 * SPAN_STEPS):
        low = grid_index(lo, v0, w_cell) < index
        high = grid_index(hi, v0, w_cell) > index
        if not (low.any() or high.any()):
            break
        lo = np.where(low, np.nextafter(lo, up, dtype=np.float32), lo)
        hi = np.where(high, np.nextafter(hi, down, dtype=np.float32), hi)
    else:
        raise RuntimeError("grid_span did not settle")
    return lo.astype(np.float64), hi.astype(np.float64)


class Store:
    """x, y (um), vocabulary rows ``g`` and optional cell ids ``cid``, bucketed by grid cell (CSR ``offsets``)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, g: np.ndarray, offsets: np.ndarray, x0: float, y0: float,
                 cid: np.ndarray | None = None, w_cell: float = GRID_UM, path: Path | None = None,
                 meta: dict | None = None) -> None:
        self.x, self.y, self.g, self.cid, self.offsets = x, y, g, cid, np.asarray(offsets, np.int64)
        self.x0, self.y0, self.w_cell, self.path = float(x0), float(y0), float(w_cell), path
        self.meta = dict(meta or {})
        self.num_cells = int(self.offsets.size - 1)
        first = self.offsets[:-1]
        xs = np.asarray(self.x[first]) if first.size else np.zeros(0, np.float32)
        ys = np.asarray(self.y[first]) if first.size else np.zeros(0, np.float32)
        self.cell_col, self.cell_row = grid_index(xs, self.x0, self.w_cell), grid_index(ys, self.y0, self.w_cell)

    @property
    def n(self) -> int:
        """Number of transcripts in the store."""
        return int(self.offsets[-1])

    @classmethod
    def from_arrays(cls, x: np.ndarray, y: np.ndarray, g: np.ndarray, cid: np.ndarray | None = None,
                    w_cell: float = GRID_UM) -> tuple[Store, np.ndarray]:
        """Bucket transcripts; return the store and ``order`` (store row r is input row ``order[r]``)."""
        x = np.asarray(x, np.float32)
        y = np.asarray(y, np.float32)
        if x.size == 0:
            raise ValueError("no transcripts to store")
        x0, y0 = float(x.min()), float(y.min())
        nrows = int(grid_index(y.max(), y0, w_cell)) + 1
        cell = grid_index(x, x0, w_cell) * nrows + grid_index(y, y0, w_cell)
        order = np.argsort(cell, kind="stable")
        cell = cell[order]
        first = np.concatenate(([0], np.flatnonzero(np.diff(cell)) + 1))
        offsets = np.append(first, cell.size).astype(np.int64)
        c = None if cid is None else np.asarray(cid)[order]
        return cls(x[order], y[order], np.asarray(g)[order], offsets, x0, y0, c, w_cell), order

    @classmethod
    def load(cls, path: str | Path) -> Store:
        """Open a store folder (arrays are memory-mapped)."""
        d = Path(path)
        meta = json.loads((d / "meta.json").read_text())
        cid = np.load(d / "cid.npy", mmap_mode="r") if (d / "cid.npy").exists() else None
        return cls(np.load(d / "x.npy", mmap_mode="r"), np.load(d / "y.npy", mmap_mode="r"),
                   np.load(d / "g.npy", mmap_mode="r"), np.load(d / "cell_offsets.npy"), meta["x0"], meta["y0"],
                   cid, float(meta["w_cell"]), d, meta)

    def save(self, path: str | Path, **meta: object) -> Path:
        """Write the store folder; ``meta`` is saved to ``meta.json`` alongside the layout fields."""
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        for name, arr in (("x", self.x), ("y", self.y), ("g", self.g), ("cell_offsets", self.offsets)):
            np.save(d / f"{name}.npy", np.asarray(arr))
        if self.cid is not None:
            np.save(d / "cid.npy", np.asarray(self.cid))
        info = {"n_transcripts": self.n, "num_cells": self.num_cells, "w_cell": self.w_cell, "x0": self.x0,
                "y0": self.y0, **self.meta, **meta}
        (d / "meta.json").write_text(json.dumps(info, indent=1))
        self.path, self.meta = d, info
        return d

    def __getstate__(self) -> dict:
        if self.path is None:
            return self.__dict__
        return {"path": self.path}

    def __setstate__(self, state: dict) -> None:
        if set(state) == {"path"}:
            self.__dict__.update(Store.load(state["path"]).__dict__)
        else:
            self.__dict__.update(state)
