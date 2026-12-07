# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The tissue embedding field of a section (Section 2.1).

For any region A, F(A) = (Phi(A), R(A), n(A)) is computed from additive sums S(A) = sum of z_i over A, so that
S(A u B) = S(A) + S(B) for disjoint A and B.

A ``Field`` stores the sums of every vendor cell and of fine bins (8 um for a section, 4 or 2 um for a small dense
window; see :func:`default_lattice`). Per-transcript vectors are stored only on request, in a separate file. Memory
is 4 d bytes per occupied bin and per cell (4 KB at d = 1,024), plus 21 bytes per transcript for its position, bin,
cell and gene, plus the sparse count matrices. Cells and multiples of the bin size are computed from the stored sums.
Polygons and discs are computed from the per-transcript vectors when the field has them, and otherwise at bin
resolution, with a one-time warning.

Numerical precision. Transcript counts are integers and add up exactly. Sums from the bins or the cells are float32,
so a union of regions equals the sum of its parts up to float32 rounding (2e-7 relative). Sums from the
per-transcript vectors are float16 values accumulated in float64 and agree with the float32 bin sums to about 2e-4
relative to ||S||.

Regions that tile an area add up without double counting because every membership test, for polygons, holes and
discs alike, uses the same half-open rule: a point on an edge belongs to the region on its right or upper side
(``[x0, x1) x [y0, y1)`` for a rectangle, the same rule as for the bins).
"""
from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

QUERY_KINDS = ("by", "polygons", "bins", "points")
VECTOR_CHUNK = 1 << 18   # per-transcript vectors (or lattice rows) summed at a time
TEST_CHUNK = 1 << 21     # points tested against a polygon at a time
TIE = (1e-6, 0.6180339887e-6)   # um: membership is decided for the point shifted by this (the half-open rule)
PAD = 4e-6               # um: margin added to a bounding box so that shifted points are still candidates
GRID_PER_CELL = 16       # points per cell of the spatial index, on average
BLOCK_NUMBERS = 1 << 22  # numbers (rows x d) handled at a time: float64 blocks stay near 32 MB
EDGE_BLOCK = 1 << 22     # points x edges tested at a time
COUNT_CHUNK = 1 << 24    # transcripts turned into sparse counts at a time
LATTICE_MIN_BINS = 100       # a window is kept on a finer lattice while its longer side holds fewer bins than this
LATTICE_MIN_TRANSCRIPTS = 8  # but a bin of the finer lattice must hold at least this many transcripts on average
FILE_FORMAT = 2          # version of the file Field.save writes (1: before the gene counts, no version written)
FLOAT64_NUMBERS = 1 << 27   # vector sums with more numbers than this are accumulated in float32 (see _from_vectors)


def block_rows(d: int) -> int:
    """Number of rows of d numbers processed at a time: at most VECTOR_CHUNK rows and BLOCK_NUMBERS numbers."""
    return max(1, min(VECTOR_CHUNK, BLOCK_NUMBERS // max(1, d)))


def _version() -> str:
    """Return the installed laminar version."""
    from . import __version__
    return __version__


def _add_rows(total: np.ndarray, index: np.ndarray, values: np.ndarray) -> None:
    """``total[index] += values`` row by row, with repeated indices accumulated."""
    import torch
    torch.from_numpy(total).index_add_(0, torch.from_numpy(np.asarray(index, np.int64)),
                                       torch.from_numpy(np.ascontiguousarray(values, total.dtype)))


def _centroid_sums(group: np.ndarray, x: np.ndarray, y: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Count members per group and sum their positions."""
    return (np.bincount(group, minlength=m).astype(np.int64),
            np.stack([np.bincount(group, x, m), np.bincount(group, y, m)], 1))


def _segment_blocks(gather: Callable[[np.ndarray], np.ndarray], flat: np.ndarray, sizes: np.ndarray, d: int
                    ) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield sums of consecutive segments of ``flat`` as blocks ``(r0, r1, sums)`` of float64 rows. Segment ``r``
    has ``sizes[r]`` members, and ``gather(ids)`` returns the rows to add. No block reads more than ``block_rows(d)``
    rows at a time (a larger segment is read in pieces)."""
    ends = np.cumsum(sizes)
    starts = ends - sizes
    r, m, rows = 0, sizes.size, block_rows(d)
    while r < m:
        r1 = max(int(np.searchsorted(ends, starts[r] + rows, side="right")), r + 1)
        acc = np.zeros((r1 - r, d), np.float64)
        stop = int(ends[r1 - 1])
        for a in range(int(starts[r]), stop, rows):
            b = min(stop, a + rows)
            group = np.searchsorted(ends, np.arange(a, b), side="right") - r
            _add_rows(acc, group, np.asarray(gather(flat[a:b]), np.float64))
        yield r, r1, acc
        r = r1


def _segment_sums(gather: Callable[[np.ndarray], np.ndarray], flat: np.ndarray, sizes: np.ndarray, d: int
                  ) -> np.ndarray:
    """Return float32 sums of the segments (accumulated in float64 per block; no float64 copy of the result)."""
    out = np.zeros((sizes.size, d), np.float32)
    for r0, r1, acc in _segment_blocks(gather, flat, sizes, d):
        out[r0:r1] = acc
    return out


def _segment_totals(values: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Sum of ``values`` (listed segment by segment) over each segment, in float64."""
    ends = np.cumsum(sizes)
    cs = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    return cs[ends] - cs[ends - sizes]


def default_lattice(x: np.ndarray, y: np.ndarray) -> float:
    """Return the bin size (um) of a Field for transcripts at positions ``x``, ``y``.

    The size is ``LATTICE_UM`` (8) for a section, 4 when the longer side of the bounding box spans fewer than
    ``LATTICE_MIN_BINS`` bins of 8 um, and 2 when it spans fewer than that many bins of 4 um. A finer size is
    chosen only while its bins contain at least ``LATTICE_MIN_TRANSCRIPTS`` transcripts on average over the
    bounding box.

    Example:
        >>> import numpy as np
        >>> from laminar.field import default_lattice
        >>> default_lattice(np.array([0.0, 1000.0]), np.array([0.0, 1000.0]))
        8.0
    """
    from .config import LATTICE_UM
    n = x.shape[0]
    if n == 0:
        return LATTICE_UM
    width, height = float(x.max() - x.min()), float(y.max() - y.min())
    density = n / max(width * height, 1e-9)
    lattice = LATTICE_UM
    while max(width, height) < LATTICE_MIN_BINS * lattice and lattice > LATTICE_UM / 4:
        if density * (lattice / 2) ** 2 < LATTICE_MIN_TRANSCRIPTS:
            break
        lattice /= 2
    return lattice


class _Grid:
    """Uniform grid over points (x, y) in CSR form (cell starts, point ids sorted by cell) for bounding-box
    candidate lookup. Built once per Field and kept until the field changes."""

    def __init__(self, x: np.ndarray, y: np.ndarray, ids: np.ndarray | None = None) -> None:
        xs, ys = (x, y) if ids is None else (x[ids], y[ids])
        n = int(xs.size)
        self.empty = n == 0
        if self.empty:
            return
        self.x0, self.y0 = float(xs.min()), float(ys.min())
        w, h = float(xs.max()) - self.x0, float(ys.max()) - self.y0
        g = max(float(np.sqrt(max(w * h, 1e-12) * GRID_PER_CELL / n)), 1e-3)
        while (int(w / g) + 1) * (int(h / g) + 1) > min(4 * n + 16, 2**31 - 1):
            g *= 2.0
        self.g, self.nx, self.ny = g, int(w / g) + 1, int(h / g) + 1
        code = np.empty(n, np.int32)
        counts = np.zeros(self.nx * self.ny, np.int64)
        step = 1 << 24
        for a in range(0, n, step):
            cx = np.floor((np.asarray(xs[a:a + step], np.float64) - self.x0) / g).astype(np.int64)
            cy = np.floor((np.asarray(ys[a:a + step], np.float64) - self.y0) / g).astype(np.int64)
            code[a:a + step] = cx * self.ny + cy
            counts += np.bincount(code[a:a + step], minlength=counts.size)
        self.starts = np.concatenate([[0], np.cumsum(counts)])
        order = np.argsort(code, kind="stable")
        del code
        if ids is not None:
            order = ids[order]
        self.order = order.astype(np.int32 if n < 2**31 else np.int64)

    def candidates(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        """Return ids of the points in grid cells that touch the box (a superset of the points inside it)."""
        if self.empty:
            return np.zeros(0, np.int64)
        cx0, cx1 = (int(np.clip(np.floor((v - self.x0) / self.g), -1, self.nx)) for v in (x0, x1))
        cy0, cy1 = (int(np.clip(np.floor((v - self.y0) / self.g), -1, self.ny)) for v in (y0, y1))
        cx0, cy0, cx1, cy1 = max(cx0, 0), max(cy0, 0), min(cx1, self.nx - 1), min(cy1, self.ny - 1)
        if cx0 > cx1 or cy0 > cy1:
            return np.zeros(0, np.int64)
        base = np.arange(cx0, cx1 + 1, dtype=np.int64) * self.ny
        lo, hi = self.starts[base + cy0], self.starts[base + cy1 + 1]
        size = hi - lo
        total = int(size.sum())
        if total == 0:
            return np.zeros(0, np.int64)
        within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(size) - size, size)
        return self.order[np.repeat(lo, size) + within]


def _shifted(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Return the points ``ids`` as float64 (k, 2), shifted by TIE, as used by every membership test."""
    return np.stack([np.asarray(x[ids], np.float64) + TIE[0], np.asarray(y[ids], np.float64) + TIE[1]], 1)


def _tester(ring: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Return a point-in-polygon test for ``ring``: matplotlib's if installed (about 4 times faster, in C), else
    :func:`_inside`. Both give the same answers (tested), so matplotlib is not required for region queries."""
    try:
        from matplotlib.path import Path as MplPath
    except ImportError:
        return lambda q: _inside(ring, q)
    return MplPath(ring).contains_points


def _inside(ring: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Test whether each point of ``q`` (k, 2) lies inside the closed polygon ``ring`` (e, 2) by the crossing-number
    rule, with a ray towards +x crossing the edges that straddle the point's y. For a point on an edge the result
    depends on floating-point rounding, so ``q`` is shifted by TIE first."""
    x1, y1 = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    dy = np.where(y2 == y1, 1.0, y2 - y1)
    slope = (x2 - x1) / dy
    out = np.zeros(q.shape[0], bool)
    step = max(1, EDGE_BLOCK // max(1, ring.shape[0]))
    for a in range(0, q.shape[0], step):
        px, py = q[a:a + step, 0:1], q[a:a + step, 1:2]
        crosses = ((y1 > py) != (y2 > py)) & (px < x1 + (py - y1) * slope)
        out[a:a + step] = crosses.sum(1) % 2 == 1
    return out


def _polygon_members(grid: _Grid, x: np.ndarray, y: np.ndarray, polygons: list) -> np.ndarray:
    """Return sorted ids of the points inside the union of ``polygons``, each ``(outer ring, [hole rings])``. Each
    polygon is applied with its own holes before the union is taken."""
    found = []
    for outer, holes in polygons:
        if outer.shape[0] < 3:
            continue
        lo, hi = outer.min(0) - PAD, outer.max(0) + PAD
        cand = grid.candidates(lo[0], lo[1], hi[0], hi[1])
        shape, cut = _tester(outer), [_tester(h) for h in holes if h.shape[0] >= 3]
        for a in range(0, cand.size, TEST_CHUNK):
            ids = cand[a:a + TEST_CHUNK]
            q = _shifted(x, y, ids)
            hit = shape(q)
            for hole in cut:
                inside = np.flatnonzero(hit)
                if inside.size:
                    hit[inside[hole(q[inside])]] = False
            found.append(ids[hit])
    return np.unique(np.concatenate(found)) if found else np.zeros(0, np.int64)


def _disc_members(grid: _Grid, x: np.ndarray, y: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    """Return sorted ids of the points whose shifted position lies within ``radius`` of ``center``."""
    cand = grid.candidates(center[0] - radius - PAD, center[1] - radius - PAD, center[0] + radius + PAD,
                           center[1] + radius + PAD)
    q = _shifted(x, y, cand) - center
    return np.sort(cand[(q * q).sum(1) < radius * radius])


class Field:
    """Tissue embedding field of one section: additive sums of unit transcript embeddings per cell and per bin.

    Example:
        >>> field = model.embed("transcripts.parquet")  # doctest: +SKIP
        >>> print(field)  # doctest: +SKIP
        >>> cells = field.query(by="cell_id")  # doctest: +SKIP
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, cell_index: np.ndarray | None, cell_ids: np.ndarray | None,
                 lattice_um: float, d: int, vectors: str | Path | None = None, meta: dict | None = None) -> None:
        self.x, self.y = np.asarray(x, np.float32), np.asarray(y, np.float32)
        self.lattice_um, self.d = float(lattice_um), int(d)
        self.meta = dict(meta or {})
        ix = np.floor(self.x / self.lattice_um).astype(np.int64)
        iy = np.floor(self.y / self.lattice_um).astype(np.int64)
        self._iy0 = int(iy.min()) if iy.size else 0
        codes, bin_of = np.unique((ix << 32) + (iy - self._iy0), return_inverse=True)
        self.bin_of = bin_of.astype(np.int32)
        self.bin_ix, self.bin_iy = codes >> 32, (codes & 0xFFFFFFFF) + self._iy0
        self.bin_sum = np.zeros((codes.size, self.d), np.float32)
        self.cell_ids = None if cell_ids is None else np.asarray(cell_ids).astype(str)
        self.cell_index = None if cell_ids is None else np.asarray(cell_index, np.int32)
        self.cell_sum = np.zeros((0 if cell_ids is None else len(cell_ids), self.d), np.float32)
        self.vectors_path = None if vectors is None else Path(vectors)
        self.encoded = np.zeros(self.x.shape[0], bool)
        self.color_map: dict[str, np.ndarray] | None = None
        self._vectors: np.ndarray | None = None
        self._said_lattice = False
        self._grids: dict[str, _Grid] = {}
        self.gene: np.ndarray | None = None          # vocabulary row of every transcript (see attach_counts)
        self.gene_names: list[str] = []
        self.unk = -1
        self.model_info: dict[str, Any] = {}
        self.bin_counts: Any = None                  # sparse (bins x genes present) counts of the embedded transcripts
        self.cell_counts: Any = None
        self.count_genes = np.zeros(0, np.int64)     # vocabulary row of every column of the count matrices
        self._count()

    @property
    def n_transcripts(self) -> int:
        """Number of transcripts read from the table."""
        return int(self.x.shape[0])

    @property
    def n_embedded(self) -> int:
        """Number of transcripts with a vector. With ``passes=1``, some transcripts of a dense window have none."""
        return int(self.encoded.sum())

    def _count(self) -> None:
        """Compute counts and position sums of the embedded transcripts per bin and per cell (of all transcripts
        while none is embedded yet)."""
        self._grids.clear()
        enc = self.encoded if self.encoded.any() else np.ones_like(self.encoded)
        self.bin_n, self.bin_xy = _centroid_sums(self.bin_of[enc], self.x[enc], self.y[enc], self.bin_sum.shape[0])
        if self.cell_index is None:
            self.cell_n, self.cell_xy = np.zeros(0, np.int64), np.zeros((0, 2))
            return
        ok = enc & (self.cell_index >= 0)
        self.cell_n, self.cell_xy = _centroid_sums(self.cell_index[ok], self.x[ok], self.y[ok],
                                                   self.cell_sum.shape[0])
        if self.gene is not None:
            self._build_counts()

    def attach_counts(self, gene: np.ndarray, names: list[str], unk: int, info: dict | None = None) -> None:
        """Record the gene of every transcript and build sparse count matrices for the bins and the cells.

        ``gene`` is the vocabulary row of each transcript in table order, ``names`` is the vocabulary, and ``unk``
        is the row assigned to genes outside it. The counts depend only on the table (no GPU is used), and ``embed``
        calls this method once. Queries return these counts as ``X``. ``info`` (model id, weights version) is
        stored in ``uns["laminar"]``.

        Example:
            >>> import numpy as np
            >>> from laminar import Field
            >>> field = Field(np.array([1.0, 2.0]), np.array([1.0, 2.0]), None, None, 8.0, 4)
            >>> field.attach_counts(np.array([3, 4]), ["<pad>", "<mask>", "<unk>", "CD3E", "CD8A"], 2)
            >>> int(field.bin_counts.sum())
            2
        """
        gene = np.asarray(gene)
        if gene.shape != self.x.shape:
            raise ValueError(f"gene has {gene.size} entries, the field {self.n_transcripts} transcripts")
        self.gene = gene.astype(np.int16 if len(names) < 2**15 else np.int32)
        self.gene_names, self.unk, self.model_info = [str(n) for n in names], int(unk), dict(info or {})
        self._build_counts()

    def _build_counts(self) -> None:
        """Build counts per bin and per cell of the embedded transcripts (of all of them while none is embedded)."""
        import scipy.sparse as sp
        enc = self.encoded if self.encoded.any() else np.ones_like(self.encoded)
        present = np.bincount(self.gene[enc].astype(np.int64), minlength=len(self.gene_names))
        self.count_genes = np.flatnonzero(present)
        col = np.full(len(self.gene_names), -1, np.int32)
        col[self.count_genes] = np.arange(self.count_genes.size, dtype=np.int32)

        def build(rows: np.ndarray, mask: np.ndarray, m: int) -> Any:
            out = sp.csr_matrix((m, self.count_genes.size), dtype=np.float32)
            for a in range(0, mask.size, COUNT_CHUNK):
                ok = np.flatnonzero(mask[a:a + COUNT_CHUNK]) + a
                part = sp.coo_matrix((np.ones(ok.size, np.float32), (rows[ok], col[self.gene[ok]])),
                                     shape=out.shape).tocsr()
                out = part if a == 0 else out + part
            return out

        self.bin_counts = build(self.bin_of, enc, self.bin_sum.shape[0])
        self.cell_counts = None
        if self.cell_index is not None:
            self.cell_counts = build(self.cell_index, enc & (self.cell_index >= 0), self.cell_sum.shape[0])

    def _var(self) -> Any:
        """Return the ``var`` table of query results: the gene of each count column and whether it is in the
        vocabulary."""
        import pandas as pd
        names = [self.gene_names[g] for g in self.count_genes]
        return pd.DataFrame({"in_vocabulary": (self.count_genes != self.unk) & (self.count_genes > 2)},
                            index=pd.Index(names, name="gene"))

    def _counts_of(self, members: Any, sizes: np.ndarray, kind: str) -> Any:
        """Return counts (regions x genes) of regions whose ``members`` are listed in consecutive segments of
        ``sizes``. Members are bins (``kind="bin"``) or transcripts (``kind="tx"``)."""
        import scipy.sparse as sp
        if self.gene is None:
            return sp.csr_matrix((sizes.size, 0), dtype=np.float32)
        group = np.repeat(np.arange(sizes.size, dtype=np.int32), sizes)
        if kind == "bin":
            sel = sp.coo_matrix((np.ones(group.size, np.float32), (group, members)),
                                shape=(sizes.size, self.bin_counts.shape[0])).tocsr()
            return sel @ self.bin_counts
        col = np.full(len(self.gene_names), -1, np.int32)
        col[self.count_genes] = np.arange(self.count_genes.size, dtype=np.int32)
        out = sp.csr_matrix((sizes.size, self.count_genes.size), dtype=np.float32)
        for a in range(0, group.size, COUNT_CHUNK):
            part = sp.coo_matrix((np.ones(min(COUNT_CHUNK, group.size - a), np.float32),
                                  (group[a:a + COUNT_CHUNK], col[self.gene[members[a:a + COUNT_CHUNK]]])),
                                 shape=out.shape).tocsr()
            out = out + part
        return out

    def _add(self, rows: np.ndarray, z: np.ndarray, share: np.ndarray | float | None = None) -> None:
        """Add the unit embeddings ``z`` of transcripts ``rows`` (input row numbers), each weighted by ``share``
        when the field is a mean over window-grid placements."""
        if share is not None:
            z = z * np.asarray(share, np.float32).reshape(-1, 1)
        _add_rows(self.bin_sum, self.bin_of[rows], z)
        if self.cell_index is not None:
            ci = self.cell_index[rows]
            _add_rows(self.cell_sum, ci[ci >= 0], z[ci >= 0])
        if self.vectors_path is not None:
            if not self.encoded.any():
                self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
                np.lib.format.open_memmap(self.vectors_path, mode="w+", dtype=np.float16,
                                          shape=(self.n_transcripts, self.d)).flush()
            out = np.load(self.vectors_path, mmap_mode="r+")   # mapped only for this write: memory stays bounded
            out[rows] = z if share is None else out[rows].astype(np.float32) + z
            out.flush()
        self.encoded[rows] = True
        self._grids.clear()

    @property
    def has_vectors(self) -> bool:
        """Whether per-transcript vectors are available (their file exists)."""
        return self._read_vectors() is not None

    def __repr__(self) -> str:
        mean = f", mean of {self.meta['offsets']} placements" if self.meta.get("offsets", 1) > 1 else ""
        lines = [f"Field of {self.n_transcripts:,} transcripts, {self.n_embedded:,} embedded (d = {self.d}{mean})",
                 f"  sums on a {self.lattice_um:g} um lattice: {int((self.bin_n > 0).sum()):,} bins"]
        if self.cell_index is not None:
            lines.append(f"  sums per cell: {int((self.cell_n > 0).sum()):,} cells")
        if self.vectors_path is not None:
            lines.append(f"  per-transcript vectors: {self.vectors_path}" if self.has_vectors else
                         f"  per-transcript vectors: file not found ({self.vectors_path}); polygons and discs are "
                         f"computed at bin resolution")
        else:
            lines.append("  per-transcript vectors: not stored (to store them, embed with vectors=... or --vectors)")
        return "\n".join(lines)

    def _read_vectors(self) -> np.ndarray | None:
        """Return the memory-mapped per-transcript vectors, or None when the field has none (or the file is
        missing)."""
        if self._vectors is None and self.vectors_path is not None and self.vectors_path.exists():
            self._vectors = np.load(self.vectors_path, mmap_mode="r")
        return self._vectors

    def _lattice_note(self) -> None:
        """Warn once that regions are computed at bin resolution."""
        if not self._said_lattice:
            warnings.warn(f"computed at {self.lattice_um:g} um bin resolution: a bin is included when its "
                          f"center lies inside the region (embed with vectors=... for exact regions)", stacklevel=4)
            self._said_lattice = True

    def _grid(self, kind: str) -> tuple[_Grid, np.ndarray, np.ndarray]:
        """Return the spatial index and its coordinates: the embedded transcripts (``"tx"``) or the bin centers
        (``"bin"``). Built on first use, once per field state."""
        if kind == "tx":
            if "tx" not in self._grids:
                self._grids["tx"] = _Grid(self.x, self.y, None if self.encoded.all() else np.flatnonzero(self.encoded))
            return self._grids["tx"], self.x, self.y
        cx, cy = (self.bin_ix + 0.5) * self.lattice_um, (self.bin_iy + 0.5) * self.lattice_um
        if "bin" not in self._grids:
            self._grids["bin"] = _Grid(cx, cy)
        return self._grids["bin"], cx, cy

    def query(self, by: str | None = None, polygons: Any = None, bins: float | None = None,
              points: np.ndarray | None = None, radius: float | None = None) -> Any:
        """Query regions of the field and return an AnnData with one row per region.

        Pass exactly one of ``by="cell_id"`` (every cell), ``bins`` (square bins of that width in um), ``polygons``
        (a GeoJSON path or dict, shapely geometries, a geopandas GeoDataFrame whose index provides the names, or
        (k, 2) arrays) or ``points`` with ``radius`` (discs, um).

        ``X`` contains the raw transcript counts per gene (sparse, genes in ``var_names`` under the model's
        vocabulary symbols). ``var["in_vocabulary"]`` indicates whether the model knows the gene, and transcripts of
        genes outside the vocabulary are summed in a single ``<unk>`` column. ``obsm["X_laminar"]`` contains the
        regional embeddings Phi(A) (unit vectors) and ``obsm["sum"]`` the regional states S(A), which add up when
        regions are merged. ``obs["n_transcripts"]`` counts the transcripts with a vector (for polygons and discs at
        bin resolution, those of the bins whose center lies inside), ``obs["coherence"]`` is the directional
        coherence R(A) = ||S(A)|| / n(A), and ``obsm["spatial"]`` contains the region centroids in um. For ``bins``,
        ``obsm["lattice"]`` contains the integer bin coordinates. ``uns["laminar"]`` records the query unit (cell,
        bin, region or niche), the model, the weights version and the ``embed`` settings. A field without counts
        (``attach_counts`` not called) returns an empty ``X``.

        Regions that tile an area add up. A point on an edge belongs to the region on its right or upper side, so
        S(A u B) = S(A) + S(B) and the counts add up, up to float32 rounding in the sums (float16 for sums from
        vectors; see the module docstring for the numbers). A region without transcripts has no direction and no
        position. It is dropped with a warning that reports how many were dropped, and ``uns["laminar"]["empty"]``
        lists their names (``polygon_i``, the GeoJSON ``name``, ``disc_i``) so that rows can still be matched to the
        requested regions. Polygons with holes and MultiPolygons are processed polygon by polygon, each with its own
        holes, and then merged.

        Args:
            by: ``"cell_id"`` returns every cell of the vendor segmentation that contains a transcript with a vector.
            polygons: GeoJSON path or dict, shapely geometries, a geopandas GeoDataFrame or (k, 2) arrays of
                vertices in um.
            bins: side length of square bins in um, a multiple of the field's bin size (``field.lattice_um``).
            points: (n, 2) disc centers in um; requires ``radius``.
            radius: disc radius in um.

        Example:
            >>> cells = field.query(by="cell_id")  # doctest: +SKIP
            >>> bins = field.query(bins=16)  # doctest: +SKIP
            >>> discs = field.query(points=[[100.0, 200.0]], radius=32)  # doctest: +SKIP
        """
        given = [k for k, v in zip(QUERY_KINDS, (by, polygons, bins, points)) if v is not None]
        if len(given) != 1:
            raise ValueError(f"give exactly one of by=, polygons=, bins=, points= (got {given or 'none'})")
        if by is not None:
            a = self._cells(by)
        elif bins is not None:
            a = self._bins(float(bins))
        elif points is not None:
            if radius is None:
                raise ValueError("points= needs radius= (um)")
            a = self._discs(np.asarray(points, np.float64).reshape(-1, 2), float(radius))
        else:
            a = self._polygons(polygons)
        if self.color_map is not None:
            a.uns["laminar"].update({f"color_{k}": np.asarray(v, np.float32) for k, v in self.color_map.items()})
        return a

    def _cells(self, by: str) -> Any:
        """Return every cell that contains a transcript with a vector."""
        if by != "cell_id":
            raise ValueError(f"by={by!r}: the field stores sums per 'cell_id' only")
        if self.cell_index is None:
            raise ValueError("this section has no cell ids; query bins=, polygons= or points= instead")
        keep = self.cell_n > 0
        counts = None if self.cell_counts is None else self.cell_counts[keep]
        return self._adata(self.cell_sum[keep], self.cell_n[keep], self.cell_xy[keep], self.cell_ids[keep],
                           {"kind": "cell", "unit": "cell", "exact": True}, counts)

    def _bin_table(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Coarsen the bins by the integer factor ``k``. Returns bin coordinates (m, 2), transcript counts (m,),
        position sums (m, 2) and, for k > 1, the member bins sorted by coarse bin and the members per coarse bin."""
        if k == 1:
            return np.stack([self.bin_ix, self.bin_iy], 1), self.bin_n, self.bin_xy, None, None
        ix, iy = self.bin_ix // k, self.bin_iy // k
        lo = int(iy.min())
        codes, group = np.unique((ix << 32) + (iy - lo), return_inverse=True)
        m = codes.size
        n = np.bincount(group, self.bin_n, m).astype(np.int64)
        xy = np.stack([np.bincount(group, self.bin_xy[:, 0], m), np.bincount(group, self.bin_xy[:, 1], m)], 1)
        order = np.argsort(group, kind="stable").astype(np.int32)
        return np.stack([codes >> 32, (codes & 0xFFFFFFFF) + lo], 1), n, xy, order, np.bincount(group, minlength=m)

    def _bin_blocks(self, k: int, table: tuple | None = None) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield the float32 sums of the bins coarsened by ``k`` as row blocks ``(r0, r1, sums)`` in the order of
        ``_bin_table``. At most one block is in memory at a time."""
        _, _, _, order, sizes = table or self._bin_table(k)
        if order is None:
            step = block_rows(self.d)
            for a in range(0, self.bin_sum.shape[0], step):
                yield a, min(a + step, self.bin_sum.shape[0]), self.bin_sum[a:a + step]
            return
        for r0, r1, acc in _segment_blocks(lambda ids: self.bin_sum[ids], order, sizes, self.d):
            yield r0, r1, acc.astype(np.float32)

    def _bins(self, b: float) -> Any:
        """Query bins of ``b`` um, summed from the field's bins when ``b`` is a multiple of their size, else from
        the per-transcript vectors."""
        k = b / self.lattice_um
        if abs(k - round(k)) < 1e-9 and round(k) >= 1:
            k = int(round(k))
            table = self._bin_table(k)
            ij, n, xy = table[:3]
            keep = n > 0
            counts = self._bin_counts(k, table, keep)
            if k == 1 and keep.all():
                s = self.bin_sum.view()        # the field's own sums, read-only: no second copy
                s.flags.writeable = False
            else:
                s = np.empty((int(keep.sum()), self.d), np.float32)
                slot = np.cumsum(keep) - 1
                for r0, r1, blk in self._bin_blocks(k, table):
                    sel = keep[r0:r1]
                    s[slot[r0:r1][sel]] = blk[sel]
        elif self._read_vectors() is not None:
            rows = np.flatnonzero(self.encoded)
            ix, iy = np.floor(self.x[rows] / b).astype(np.int64), np.floor(self.y[rows] / b).astype(np.int64)
            lo = int(iy.min()) if iy.size else 0
            codes, group = np.unique((ix << 32) + (iy - lo), return_inverse=True)
            s, n, xy = self._from_vectors(rows, group, codes.size)
            ij = np.stack([codes >> 32, (codes & 0xFFFFFFFF) + lo], 1)
            keep = n > 0
            s = s if keep.all() else s[keep]
            counts = self._counts_of(rows[np.argsort(group, kind="stable")], np.bincount(group, minlength=codes.size),
                                     "tx")[keep]
        else:
            raise ValueError(f"bins={b:g} is not a multiple of the field's {self.lattice_um:g} um bin size; embed with "
                             f"vectors=... or lattice_um=... to query it")
        names = np.array([f"bin_{i}_{j}" for i, j in ij[keep]])
        a = self._adata(s, n[keep], xy[keep], names, {"kind": "bins", "unit": "bin", "bin_um": b, "exact": True},
                        counts)
        a.obsm["lattice"] = ij[keep].astype(np.int32)
        return a

    def _bin_counts(self, k: int, table: tuple, keep: np.ndarray) -> Any:
        """Return counts of the bins coarsened by ``k`` (occupied bins ``keep``); the field's own matrix at k = 1."""
        import scipy.sparse as sp
        if self.bin_counts is None:
            return None
        if k == 1:
            return self.bin_counts if keep.all() else self.bin_counts[keep]
        order, sizes = table[3], table[4]
        group = np.repeat(np.arange(sizes.size, dtype=np.int32), sizes)
        sel = sp.coo_matrix((np.ones(group.size, np.float32), (group, order)),
                            shape=(sizes.size, self.bin_counts.shape[0])).tocsr()
        return (sel @ self.bin_counts)[keep]

    def _adata(self, s: np.ndarray, n: np.ndarray, xy: np.ndarray, names: np.ndarray, info: dict,
               counts: Any = None) -> Any:
        """Build a query result with this field's counts, ``var`` table and settings (see :func:`_adata`)."""
        embed = {k: ("all" if v is None else v) for k, v in self.meta.items()}
        info = {**info, "counts": counts is not None, "embed": embed, **self.model_info}
        return _adata(s, n, xy, names, info, counts, self._var() if counts is not None else None)

    def _from_vectors(self, rows: np.ndarray, group: np.ndarray, m: int
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sum vectors, counts and positions per group over transcripts ``rows`` (all with a vector), reading the
        vector file. Sums are float64, or float32 when float64 would take more than 1 GB."""
        v = self._read_vectors()
        s = np.zeros((m, self.d), np.float64 if m * self.d <= FLOAT64_NUMBERS else np.float32)
        step = block_rows(self.d)
        for a in range(0, rows.size, step):
            _add_rows(s, group[a:a + step], np.asarray(v[rows[a:a + step]], s.dtype))
        n, xy = _centroid_sums(group, self.x[rows], self.y[rows], m)
        return s, n, xy

    def _discs(self, pts: np.ndarray, radius: float) -> Any:
        """Query discs of ``radius`` um around ``pts`` from the transcripts inside, or from the bins whose center
        lies inside."""
        names = np.array([f"disc_{i}" for i in range(pts.shape[0])])
        exact = self._read_vectors() is not None
        if not exact:
            self._lattice_note()
        grid, x, y = self._grid("tx" if exact else "bin")
        members = [_disc_members(grid, x, y, c, radius) for c in pts]
        return self._regions(members, exact, names, {"kind": "discs", "radius_um": radius})

    def _polygons(self, polygons: Any) -> Any:
        """Query polygons with holes from the transcripts inside, or from the bins whose center lies inside."""
        shapes, names = _read_polygons(polygons)
        exact = self._read_vectors() is not None
        if not exact:
            self._lattice_note()
        grid, x, y = self._grid("tx" if exact else "bin")
        members = [_polygon_members(grid, x, y, polys) for polys in shapes]
        return self._regions(members, exact, names, {"kind": "polygons"})

    def _regions(self, members: list, exact: bool, names: np.ndarray, info: dict) -> Any:
        """Build regions from their members (sorted ids), transcripts (exact) or bins. Regions without transcripts
        are dropped and named in ``uns["laminar"]["empty"]``."""
        sizes = np.array([len(mem) for mem in members], np.int64)
        flat = np.concatenate([np.asarray(mem, np.int64) for mem in members]) if len(members) else np.zeros(0, np.int64)
        counts = self._counts_of(flat, sizes, "tx" if exact else "bin") if self.gene is not None else None
        if exact:
            v = self._read_vectors()
            s = _segment_sums(lambda ids: v[ids], flat, sizes, self.d)
            n = sizes
            xy = np.stack([_segment_totals(self.x[flat], sizes), _segment_totals(self.y[flat], sizes)], 1)
        else:
            s = _segment_sums(lambda ids: self.bin_sum[ids], flat, sizes, self.d)
            n = np.rint(_segment_totals(self.bin_n[flat], sizes)).astype(np.int64)
            xy = np.stack([_segment_totals(self.bin_xy[flat, 0], sizes),
                           _segment_totals(self.bin_xy[flat, 1], sizes)], 1)
        keep = n > 0
        empty = [str(name) for name in names[~keep]]
        if empty:
            warnings.warn(f"{len(empty)} of {len(names)} regions contain no transcripts and were dropped (their names "
                          f"are in uns['laminar']['empty'])", stacklevel=4)
            s, n, xy, names = s[keep], n[keep], xy[keep], names[keep]
            counts = None if counts is None else counts[keep]
        unit = "niche" if info["kind"] == "discs" else "region"
        return self._adata(s, n, xy, names, {**info, "unit": unit, "exact": exact, "empty": empty,
                                             "n_requested": len(keep)}, counts)

    def save(self, path: str | Path) -> Path:
        """Save the field (sums, counts, positions) to an ``.npz`` file and return the written path.

        The ``.npz`` suffix is added when missing. The per-transcript vectors are not copied. The field file stores
        only the name of the vector file, not its folder, and :meth:`load` looks for it next to the field file and
        then in the working directory, so keep the two files together.

        Args:
            path: output file.

        Example:
            >>> from laminar import Field
            >>> written = field.save("section_field")  # doctest: +SKIP
            >>> Field.load(written).query(bins=16)  # doctest: +SKIP
        """
        p = Path(path)
        if p.suffix != ".npz":
            p = p.with_name(p.name + ".npz")
        none = np.zeros(0, np.float32)
        colors = {f"color_{k}": v for k, v in (self.color_map or {}).items()}
        np.savez(p, x=self.x, y=self.y, cell_index=none if self.cell_index is None else self.cell_index,
                 cell_ids=np.zeros(0, str) if self.cell_ids is None else self.cell_ids,
                 bin_sum=self.bin_sum, cell_sum=self.cell_sum, encoded=self.encoded, **colors,
                 gene=np.zeros(0, np.int16) if self.gene is None else self.gene,
                 info=json.dumps({"format": FILE_FORMAT, "laminar": _version(), "lattice_um": self.lattice_um,
                                  "d": self.d, "meta": self.meta,
                                  "cells": self.cell_index is not None,
                                  "vectors_name": self.vectors_path.name if self.vectors_path else None,
                                  "gene_names": self.gene_names, "unk": self.unk, "model_info": self.model_info}))
        return p

    @classmethod
    def load(cls, path: str | Path) -> Field:
        """Load a field saved with :meth:`save`.

        Args:
            path: ``.npz`` file written by :meth:`save`.

        Example:
            >>> from laminar import Field
            >>> field = Field.load("section_field.npz")  # doctest: +SKIP
            >>> field.query(bins=32)  # doctest: +SKIP
        """
        z = np.load(path, allow_pickle=False)
        info = json.loads(str(z["info"]))
        made = info.get("format", 1)
        if made != FILE_FORMAT:
            who = f"laminar {info['laminar']}" if "laminar" in info else "an older laminar"
            age = "older" if made < FILE_FORMAT else "newer"
            raise ValueError(f"{path} was written by {who} in a format {age} than this laminar ({_version()}) can "
                             f"read: embed the section again with this version, or install the laminar that wrote "
                             f"the file")
        vectors, name = None, info.get("vectors_name")
        if name:                                    # beside the field file, else in the working folder
            beside = Path(path).parent / name
            vectors = beside if beside.exists() or not Path(name).exists() else Path(name)
        f = cls(z["x"], z["y"], z["cell_index"] if info["cells"] else None, z["cell_ids"] if info["cells"] else None,
                info["lattice_um"], info["d"], vectors, info["meta"])
        f.bin_sum[:], f.cell_sum[:], f.encoded[:] = z["bin_sum"], z["cell_sum"], z["encoded"]
        if "color_basis" in z:
            f.color_map = {k: z[f"color_{k}"] for k in ("basis", "center", "scale")}
        f._count()
        if z["gene"].size:
            f.attach_counts(z["gene"], info["gene_names"], info["unk"], info["model_info"])
        return f


def _adata(s: np.ndarray, n: np.ndarray, xy: np.ndarray, names: np.ndarray, info: dict, counts: Any = None,
           var: Any = None) -> Any:
    """Build the query result for regions with regional states ``s`` (float32, stored without a copy).

    ``X`` contains the sparse gene counts, ``obsm["X_laminar"]`` the regional embeddings, ``obsm["sum"]`` the states,
    ``obs`` the transcript counts and directional coherence, and ``obsm["spatial"]`` the centroids. Directions and
    norms are computed in blocks."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    s = np.asarray(s, np.float32)
    phi = np.zeros(s.shape, np.float32)
    norm = np.zeros(s.shape[0], np.float64)
    step = block_rows(s.shape[1])
    for a in range(0, s.shape[0], step):
        block = s[a:a + step].astype(np.float64)
        norm[a:a + step] = np.linalg.norm(block, axis=1)
        top = norm[a:a + step, None]
        phi[a:a + step] = np.where(top > 0, block / np.maximum(top, 1e-12), 0.0)
    coherence = np.where(n > 0, norm / np.maximum(n, 1), 0.0).astype(np.float32)
    obs = pd.DataFrame({"n_transcripts": n.astype(np.int64), "coherence": coherence},
                       index=pd.Index(names.astype(str), name="region"))
    if counts is None:
        counts, var = sp.csr_matrix((s.shape[0], 0), dtype=np.float32), pd.DataFrame(index=pd.Index([], name="gene"))
    a = ad.AnnData(X=counts, obs=obs, var=var)
    a.obsm["X_laminar"] = phi
    a.obsm["sum"] = s
    a.obsm["spatial"] = (xy / np.maximum(n, 1)[:, None]).astype(np.float32)
    a.uns["laminar"] = info
    return a


def _polygons_of(geom: Any) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Return the polygons ``(outer ring, [hole rings])`` of a shapely Polygon, MultiPolygon or collection."""
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons_of(g)]
    if hasattr(geom, "exterior"):
        return [(np.asarray(geom.exterior.coords, float)[:, :2],
                 [np.asarray(h.coords, float)[:, :2] for h in geom.interiors])]
    raise ValueError(f"expected a Polygon or MultiPolygon, got {type(geom).__name__}")


def _read_polygons(polygons: Any) -> tuple[list[list[tuple[np.ndarray, list[np.ndarray]]]], np.ndarray]:
    """Parse a GeoJSON file, a GeoJSON dict, shapely geometries or (k, 2) coordinate arrays. Returns one list of
    polygons ``(outer ring, [hole rings])`` per feature (several for a MultiPolygon) and the feature names."""
    if isinstance(polygons, (str, Path)):
        polygons = json.loads(Path(polygons).read_text())
    if hasattr(polygons, "geometry") and hasattr(polygons, "index"):     # a GeoDataFrame or GeoSeries (geopandas is
        geoms = list(polygons.geometry)                                  # not imported: the object brings its own)
        return [_polygons_of(g) for g in geoms], np.asarray([str(i) for i in polygons.index])
    if isinstance(polygons, (list, tuple)) and polygons and all(isinstance(g, dict) for g in polygons):
        polygons = {"features": list(polygons)}      # a list of GeoJSON features or geometries
    if isinstance(polygons, dict):
        feats = polygons.get("features", [polygons])
        shapes, names = [], []
        for i, f in enumerate(feats):
            geom = f.get("geometry", f)
            props = f.get("properties") or {}
            if geom.get("type") not in ("Polygon", "MultiPolygon"):
                raise ValueError(f"GeoJSON feature {i} is a {geom.get('type')}; expected Polygon or MultiPolygon")
            parts = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
            shapes.append([(np.asarray(p[0], float)[:, :2], [np.asarray(h, float)[:, :2] for h in p[1:]])
                           for p in parts])
            names.append(str(props.get("name", props.get("id", f.get("id", f"polygon_{i}")))))
        return shapes, np.asarray(names)
    if hasattr(polygons, "exterior") or hasattr(polygons, "geoms") or (
            isinstance(polygons, np.ndarray) and polygons.ndim == 2):
        polygons = [polygons]
    shapes, names = [], []
    for i, g in enumerate(polygons):
        if hasattr(g, "exterior") or hasattr(g, "geoms"):
            shapes.append(_polygons_of(g))
        else:
            shapes.append([(np.asarray(g, float).reshape(-1, 2), [])])
        names.append(f"polygon_{i}")
    return shapes, np.asarray(names)
