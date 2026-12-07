# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Whole-section inference (Appendix C.10): overlapping windows of width W with step W - 2m. Each transcript is owned
by exactly one window, the one whose interior contains it.

A window with more than ``data.inference_cap`` transcripts (400,000) is encoded on random subsets.
``passes=1`` encodes a section as the paper does (Appendix C.10): one random subset of 400,000 per window.
``passes=None`` splits one random permutation of the window into as many equal subsets as
its density requires, so every transcript is encoded exactly once. The subsets come from a generator seeded by the
window origin, and the molecular graph of every pass from a generator seeded with 0, so the output is deterministic.

``placements(k)`` lists k shifted origins of the window grid; averaging a transcript's unit vectors over them
smooths the field across tile borders.
"""
from __future__ import annotations

import contextlib
import queue
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from .config import PLACEMENTS, Config
from .encoder import Encoder
from .graph import local_graph
from .store import Store, grid_index, grid_span

SEED_X, SEED_Y = 7919, 104729   # primes that turn a window origin (um) into the seed of its subsets
GRAPH_SEED = 0                  # seed of the molecular graph of every pass
MAX_KD_THREADS = 8              # threads of the neighbor search
PREP_WORKERS = 1                # threads that build the graphs and quadtrees of the next passes (measured best)
PLACEMENT_UM = 8.0              # step between placements of the window grid: half the finest tile
PLACEMENT_STEPS = 16            # steps per period: 16 x 8 um = 128 um, the largest tile the readout attends
PLACEMENT_SLOPE = 3             # placement i sits at (i, 3 i mod 16) steps: a rank-1 lattice, even in x and in y


@dataclass
class Pass:
    """One pass over one window, prepared for the encoder."""

    rows: np.ndarray       # store rows of the transcripts that get their vector from this pass
    take: torch.Tensor     # their positions among the transcripts the pass encodes
    gene: torch.Tensor     # vocabulary rows of the encoded transcripts
    u: torch.Tensor        # their window coordinates in [0, 1)
    edges: torch.Tensor    # their molecular graph
    struct: tuple          # their quadtree
    status: str            # "window 3 of 45, pass 2 of 4"
    done: float            # share of the windows done when this pass is


def placements(k: int) -> list[tuple[float, float]]:
    """Return the ``k`` window-grid origins (um, relative to the section origin) that a field is averaged over:
    every (16 / k)-th point of the rank-1 lattice (8 i, 8 (3 i mod 16)), i = 0..15.

    Example:
        >>> from laminar.inference import placements
        >>> placements(4)
        [(0.0, 0.0), (32.0, 96.0), (64.0, 64.0), (96.0, 32.0)]
    """
    if k not in PLACEMENTS:
        raise ValueError(f"offsets must be one of {PLACEMENTS}, not {k!r}")
    every = PLACEMENT_STEPS // k
    return [(PLACEMENT_UM * i * every, PLACEMENT_UM * ((PLACEMENT_SLOPE * i * every) % PLACEMENT_STEPS))
            for i in range(k)]


def window_keys(store: Store, stride: float, x0: float, y0: float) -> list[tuple[int, int]]:
    """Return the sorted indices (kx, ky) of every window, in the grid with origin (x0, y0), that owns a coordinate
    an occupied store grid cell can contain (``grid_span``: its lines, up to the rounding step)."""
    w, keys = store.w_cell, set()
    x_lo, x_hi = grid_span(store.cell_col, store.x0, w)
    y_lo, y_hi = grid_span(store.cell_row, store.y0, w)
    for a0, a1, b0, b1 in zip(x_lo, x_hi, y_lo, y_hi):
        for kx in range(int(np.floor((a0 - x0) / stride)), int(np.floor((a1 - x0) / stride)) + 1):
            for ky in range(int(np.floor((b0 - y0) / stride)), int(np.floor((b1 - y0) / stride)) + 1):
                keys.add((kx, ky))
    return sorted(keys)


def subsets(n: int, cap: int, passes: int | None, seed: list[int]) -> list[np.ndarray | None]:
    """Return, for each pass, the sorted positions of the transcripts it encodes in an ``n``-transcript window
    (None: all).

    ``passes=1`` draws the paper's subset of ``cap``. Otherwise one permutation is split into equal shares: as many
    as the window needs (``passes=None``), or the first ``passes`` shares of ``cap``.

    Example:
        >>> from laminar.inference import subsets
        >>> [len(part) for part in subsets(250, 100, None, [1, 2])]
        [83, 83, 84]
    """
    if n <= cap:
        return [None]
    rng = np.random.default_rng(seed)
    if passes == 1:
        return [np.sort(rng.choice(n, cap, replace=False))]
    needed = -(-n // cap)
    order = rng.permutation(n)
    if passes is None or passes >= needed:
        cuts = [i * n // needed for i in range(needed + 1)]
    else:
        cuts = [i * cap for i in range(passes + 1)]
    return [np.sort(order[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


class SectionEncoder:
    """Encode a store window by window; iterate ``run()`` for (store rows, unit embeddings). ``origin`` shifts the
    window grid, and with it every tile, relative to the section origin."""

    def __init__(self, encoder: Encoder, store: Store, cfg: Config, device: torch.device, autocast: bool,
                 passes: int | None, origin: tuple[float, float] = (0.0, 0.0)) -> None:
        self.encoder, self.store, self.device = encoder, store, device
        self.x0, self.y0 = store.x0 + origin[0], store.y0 + origin[1]
        self.W, self.m, self.stride = cfg.data.window_um, cfg.data.margin_um, cfg.stride_um
        self.k, self.r0, self.cap = cfg.model.k_nn, cfg.model.graph_radius_um, cfg.data.inference_cap
        self.passes = passes
        self.autocast = autocast and device.type == "cuda"
        self.threads = max(1, min(MAX_KD_THREADS, torch.get_num_threads()))
        self.slot_key = store.cell_col * (1 << 32) + store.cell_row
        self.keys = window_keys(store, self.stride, self.x0, self.y0)
        self.status, self.done = "", 0.0

    def gather(self, kx: int, ky: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]] | None:
        """Return, for window (kx, ky), the store rows of its transcripts, which of them it owns, their genes,
        their positions relative to the window origin (um) and the seed of its subsets; None if it owns nothing."""
        st, W, w_cell = self.store, self.W, self.store.w_cell
        ox, oy = self.x0 + kx * self.stride - self.m, self.y0 + ky * self.stride - self.m
        # the store's own arithmetic on the window's bounds: every transcript with ox <= x < ox + W lies in a grid
        # cell from grid_index(ox) to grid_index(ox + W) (monotone); the mask below keeps exactly the window
        gx0, gx1 = (int(grid_index(v, st.x0, w_cell)) for v in (ox, ox + W))
        gy0, gy1 = (int(grid_index(v, st.y0, w_cell)) for v in (oy, oy + W))
        cand = [gx * (1 << 32) + gy for gx in range(gx0, gx1 + 1) for gy in range(gy0, gy1 + 1)]
        rows_l = []
        for slot in np.flatnonzero(np.isin(self.slot_key, np.asarray(cand, np.int64))):
            s, e = int(st.offsets[slot]), int(st.offsets[slot + 1])
            xa, ya = np.asarray(st.x[s:e]), np.asarray(st.y[s:e])
            mask = (xa >= ox) & (xa < ox + W) & (ya >= oy) & (ya < oy + W)
            if mask.any():
                rows_l.append(np.arange(s, e)[mask])
        if not rows_l:
            return None
        rows = np.concatenate(rows_l)
        xs, ys = np.asarray(st.x[rows]), np.asarray(st.y[rows])
        own = ((np.floor((xs - self.x0) / self.stride).astype(np.int64) == kx)
               & (np.floor((ys - self.y0) / self.stride).astype(np.int64) == ky))
        if not own.any():
            return None
        gene = np.asarray(st.g[rows]).astype(np.int64)
        crop = np.stack([xs, ys], 1).astype(np.float32) - np.array([ox, oy], np.float32)
        return rows, own, gene, crop, [int(ox * SEED_X) & 0x7FFFFFFF, int(oy * SEED_Y) & 0x7FFFFFFF]

    def plan(self) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float]]:
        """Yield every pass of every window in order, before its graph is built: the store rows that receive a
        vector from the pass, their positions among the encoded transcripts, the genes and window positions (um) of
        those transcripts, the pass name and the fraction of windows done after it."""
        for i, (kx, ky) in enumerate(self.keys):
            window = self.gather(kx, ky)
            if window is None:
                continue
            rows, own, gene, crop, seed = window
            parts = subsets(rows.size, self.cap, self.passes, seed)
            for p, keep in enumerate(parts):
                sel = slice(None) if keep is None else keep
                take = np.flatnonzero(own[sel])
                if take.size == 0:
                    continue
                status = f"window {i + 1} of {len(self.keys)}"
                if len(parts) > 1:
                    status += f", pass {p + 1} of {len(parts)}"
                yield rows[sel][take], take, gene[sel], crop[sel], status, (i + (p + 1) / len(parts)) / len(self.keys)

    def prepare(self) -> Iterator[Pass]:
        """Yield the passes of :meth:`plan` one by one, each with its window coordinates, graph and quadtree
        (``run`` builds them on worker threads)."""
        for item in self.plan():
            yield self.build(item)

    def build(self, item: tuple) -> Pass:
        """Prepare one pass of :meth:`plan` for the encoder. On a GPU its arrays are in pinned host memory, so
        copies to the device do not block the host."""
        rows, take, gene, crop, status, done = item
        u = (crop / self.W).clip(0.0, 1.0 - 1e-7).astype(np.float32)
        edges = local_graph(crop, self.k, self.r0, np.random.default_rng(GRAPH_SEED), self.threads)
        with torch.inference_mode():
            struct = self.encoder.structure(torch.from_numpy(u))
        tensors = [torch.from_numpy(take), torch.from_numpy(gene), torch.from_numpy(u), edges]
        if self.device.type == "cuda":
            tensors = [t.pin_memory() for t in tensors]
            struct = tuple(t.pin_memory() if isinstance(t, torch.Tensor) else t for t in struct)
        return Pass(rows, *tensors, struct, status, done)

    def launch(self, p: Pass) -> tuple[np.ndarray, torch.Tensor, torch.cuda.Event | None]:
        """Queue the encoding of a pass and the copy of its unit embeddings to the host. Returns the store rows,
        the host tensor that receives the embeddings (float32) and the event that marks the copy as complete."""
        dev = self.device
        gene, u, edges, take = (t.to(dev, non_blocking=True) for t in (p.gene, p.u, p.edges, p.take))
        amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if self.autocast else contextlib.nullcontext()
        with torch.inference_mode(), amp:   # bfloat16 autocast on CUDA only: a CPU or an Apple GPU runs float32
            z = self.encoder.window(gene, u, edges, p.struct, take)
            if dev.type != "cuda":
                return p.rows, z.float().cpu(), None
            host = torch.empty(z.shape, dtype=torch.float32, pin_memory=True)
            host.copy_(z, non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        return p.rows, host, done

    @staticmethod
    def collect(launched: tuple[np.ndarray, torch.Tensor, torch.cuda.Event | None]) -> tuple[np.ndarray, np.ndarray]:
        """Wait for a launched pass: (store rows, unit embeddings float32)."""
        rows, z, done = launched
        if done is not None:
            done.synchronize()
        return rows, z.numpy()

    def forward(self, p: Pass) -> tuple[np.ndarray, np.ndarray]:
        """Return the store rows that a pass gives a vector, and their unit embeddings (float32)."""
        return self.collect(self.launch(p))

    def run(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield the passes in order.

        On a GPU, a planning thread hands each pass to ``PREP_WORKERS`` threads that build its graph and quadtree
        ahead of the encoder. On a CUDA GPU the next pass is queued before the current one is returned, so the
        device keeps working while the caller accumulates the current one. On a CPU the passes run sequentially,
        because worker threads would only compete for the cores (20 % slower on 4 cores). ``status`` names the pass
        just returned and ``done`` is the fraction of windows done."""
        if self.device.type == "cpu":
            for p in self.prepare():
                yield self._deliver((self.launch(p), p.status, p.done))
            return
        ready: queue.Queue = queue.Queue(maxsize=PREP_WORKERS)
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=PREP_WORKERS + 1) as pool:

            def plan_ahead() -> None:
                try:
                    for item in self.plan():
                        future = pool.submit(self.build, item)
                        while not stop.is_set():
                            try:
                                ready.put(future, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                        if stop.is_set():
                            return
                finally:
                    ready.put(None)

            planner = pool.submit(plan_ahead)
            current = None
            try:
                while (future := ready.get()) is not None:
                    p = future.result()
                    launched = self.launch(p), p.status, p.done
                    if current is not None:
                        yield self._deliver(current)
                    current = launched
                planner.result()
                if current is not None:
                    yield self._deliver(current)
            finally:
                stop.set()
                while not planner.done():
                    try:
                        ready.get(timeout=0.1)
                    except queue.Empty:
                        continue

    def _deliver(self, item: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Collect a launched pass and update ``status`` and ``done``."""
        launched, self.status, self.done = item
        return self.collect(launched)
