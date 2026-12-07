# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The bottom-up multi-scale hierarchy (Laminar encoder, Section 2.2): per quadtree level, PMA_K pools each tile's
children into K tokens, count and level embeddings are added, and Neighborhood Attention exchanges tokens across
the 3x3 tile neighborhood. One set of weights serves every level.
"""
from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import Block, rescale_init, rope2d
from .config import ModelConfig
from .quadtree import group_counts, neighbor_offsets, pad_groups, to_device

ROPE_F_MAX = 4.0             # highest rotary frequency, cycles per tile width
NEIGHBORHOOD_CHUNK = 16384            # tiles per neighborhood-attention gather
INIT_STD = 0.02             # standard deviation of the initial summary queries and level embeddings
POOL_CHUNK_TOKENS = 1 << 17  # padded child tokens per pooling chunk (about 0.5 GB per float32 tensor of the chunk)


def rope_band(base_bits: int) -> tuple[float, float]:
    """The single rotary band in tile units: the lowest frequency is half a cycle across a window."""
    return 0.5 / float(1 << base_bits), ROPE_F_MAX


def _level_groups(inv_all: torch.Tensor, metas: list, lev: int) -> tuple[torch.Tensor, list[int], int]:
    """All windows' level-``lev`` group ids as one batch of groups (windows are disjoint)."""
    gid, offs, n_groups = [], [], 0
    for meta in metas:
        off, n, ng, _ = meta[lev]
        gid.append(inv_all[off:off + n] + n_groups)
        offs.append(n_groups)
        n_groups += ng
    return torch.cat(gid), offs, n_groups


def _level_positions(pos_all: torch.Tensor, metas: list, lev: int) -> torch.Tensor:
    """All windows' level-``lev`` child positions as one batch."""
    return torch.cat([pos_all[m[lev][0]: m[lev][0] + m[lev][1]] for m in metas])


def _window_slices(x_all: torch.Tensor, metas: list, lev: int) -> list[torch.Tensor]:
    """Return per-window slices of a per-tile buffer laid out as levels within windows."""
    parts, base = [], 0
    for meta in metas:
        off = base + sum(m[2] for m in meta[:lev])
        parts.append(x_all[off: off + meta[lev][2]])
        base += sum(m[2] for m in meta)
    return parts


class Hierarchy(nn.Module):
    """``forward(u, struct)`` -> per-window token sets (all levels concatenated) and per-level offsets."""

    def __init__(self, cfg: ModelConfig, rope: tuple[float, float]) -> None:
        super().__init__()
        self.L, self.K, self.dt = cfg.levels, cfg.tokens_per_tile, cfg.d_tile
        self.pma_l0 = cfg.pma_blocks_level0
        self.rope = rope
        self.pma_queries = nn.Parameter(torch.randn(self.K, self.dt) * INIT_STD)
        self.level_embedding = nn.Embedding(self.L, self.dt)
        nn.init.normal_(self.level_embedding.weight, std=INIT_STD)
        self.pma = nn.ModuleList([Block(self.dt, cfg.heads, cfg.mlp_ratio, layerscale=1.0, d_kv=self.dt)
                                  for _ in range(cfg.pma_blocks)])
        self.neighborhood = nn.ModuleList([Block(self.dt, cfg.heads, cfg.mlp_ratio, layerscale=0.1)
                                           for _ in range(cfg.neighborhood_blocks)])
        self.count_embedding = nn.Sequential(nn.Linear(1, self.dt), nn.SiLU(), nn.Linear(self.dt, self.dt))
        nn.init.zeros_(self.count_embedding[-1].weight)
        nn.init.zeros_(self.count_embedding[-1].bias)
        offsets = torch.tensor(neighbor_offsets(cfg.neighborhood_radius), dtype=torch.float32)
        self.register_buffer("neighborhood_offsets", offsets,
                             persistent=False)
        rescale_init(list(self.pma))
        rescale_init(list(self.neighborhood))

    def _blk(self, blk: Block, *args: Any, **kw: Any) -> torch.Tensor:
        """Run a block, with gradient checkpointing while gradients are on."""
        if not torch.is_grad_enabled():
            return blk(*args, **kw)
        return checkpoint(blk, *args, use_reentrant=False, **kw)

    def _pool_chunk(self, blocks: nn.ModuleList, q: torch.Tensor, toks: torch.Tensor, rel: torch.Tensor,
                    rows: torch.Tensor, lg: torch.Tensor, ng: int, w: int, dev: torch.device,
                    dt: torch.dtype) -> torch.Tensor:
        """PMA over one chunk of groups padded to width ``w``: children gathered, positions relative to the
        tile center, queries at the center."""
        toks_c = toks[rows].to(device=dev, dtype=dt)
        rel_c = rel[rows.to(rel.device)].to(dev)
        padded, valid = pad_groups(toks_c, lg, ng, w)
        pk, _ = pad_groups(rel_c, lg, ng, w)
        pq = pk.new_zeros(ng, q.shape[1], 2)
        for blk in blocks:
            q = self._blk(blk, q, padded, valid, pos_q=pq, pos_kv=pk, rope=self.rope)
        return q

    def _pool(self, blocks: nn.ModuleList, q_all: torch.Tensor, toks: torch.Tensor, rel: torch.Tensor,
              gid: torch.Tensor, n_groups: int, gid_host: torch.Tensor | None = None) -> torch.Tensor:
        """PMA per tile, groups padded per power-of-two size bucket (identical to one width: padding is masked).

        The bucketing is integer bookkeeping on the group ids. With ``gid_host`` (the same ids on the host) it runs
        on the host, so the GPU never waits for the host inside the encoder."""
        ids = gid if gid_host is None else gid_host
        counts = group_counts(ids, n_groups)
        widths = (2 ** torch.ceil(torch.log2(counts.clamp_min(1).double()))).long().clamp_min(1)
        g_order = torch.argsort(widths, stable=True)
        g_rank = torch.empty_like(g_order)
        g_rank[g_order] = torch.arange(n_groups, device=ids.device)
        c_order = torch.argsort(g_rank[ids], stable=True)
        gid_s = g_rank[ids[c_order]]
        w_sorted, g_per = torch.unique_consecutive(widths[g_order], return_counts=True)
        table = torch.stack([w_sorted, g_per.cumsum(0)], 1).tolist()
        chunks, g_lo = [], 0
        for w, g_hi in ((int(a), int(b)) for a, b in table):
            per = max(1, POOL_CHUNK_TOKENS // w)
            chunks += [(w, g_a, min(g_a + per, g_hi)) for g_a in range(g_lo, g_hi, per)]
            g_lo = g_hi
        c_cum = counts[g_order].cumsum(0)
        c_bs = c_cum[torch.tensor([g_b for _, _, g_b in chunks], device=ids.device) - 1].tolist()
        dev, dt = gid.device, q_all.dtype
        g_order, gid_s = to_device(g_order, dev), to_device(gid_s, dev)
        c_order_src = to_device(c_order, toks.device)
        out = None
        c_a = 0
        for (w, g_a, g_b), c_b in zip(chunks, (int(c) for c in c_bs)):
            ng = g_b - g_a
            g_sel = g_order[g_a:g_b]
            q = self._pool_chunk(blocks, q_all[g_sel], toks, rel, c_order_src[c_a:c_b], gid_s[c_a:c_b] - g_a,
                                 ng, w, dev, dt)
            if out is None:
                out = q.new_zeros(n_groups, q.shape[1], q.shape[2])
            out[g_sel] = q
            c_a = c_b
        return out

    def _neighborhood(self, lev: int, flat: torch.Tensor, metas: list, nbr_all: torch.Tensor) -> torch.Tensor:
        """D_N blocks: each tile's K tokens attend the K tokens of every tile in its (2r+1)^2 neighborhood."""
        K, dt = self.K, self.dt
        shifted, goff = [], 0
        for c, nb in enumerate(_window_slices(nbr_all, metas, lev)):
            shifted.append(torch.where(nb >= 0, nb + goff, nb))
            goff += metas[c][lev][2]
        nbr = torch.cat(shifted)
        G, S = nbr.shape
        valid = (nbr >= 0).unsqueeze(-1).expand(G, S, K).reshape(G, S * K)
        rows = (nbr.clamp_min(0).unsqueeze(-1) * K + torch.arange(K, device=flat.device)).reshape(G, S * K)
        pos_kv = self.neighborhood_offsets.unsqueeze(1).expand(S, K, 2).reshape(1, S * K, 2).expand(G, S * K, 2)
        x = flat.view(G, K, dt)
        for blk in self.neighborhood:
            if torch.is_grad_enabled():
                x = checkpoint(self._neighborhood_block, blk, x, rows, valid, pos_kv, use_reentrant=False)
            else:
                x = self._neighborhood_block(blk, x, rows, valid, pos_kv)
        return x.reshape(G * K, dt)

    def _neighborhood_block(self, blk: Block, x: torch.Tensor, rows: torch.Tensor, valid: torch.Tensor,
                   pos_kv: torch.Tensor) -> torch.Tensor:
        """One neighborhood-attention block over all tiles, in chunks of ``NEIGHBORHOOD_CHUNK``."""
        G, K, dt = x.shape
        kf, vf = blk.project_kv(x.reshape(G * K, dt))
        out = torch.empty_like(x)
        for a in range(0, G, NEIGHBORHOOD_CHUNK):
            sl = slice(a, min(a + NEIGHBORHOOD_CHUNK, G))
            r = rows[sl]
            kg = rope2d(kf[r].transpose(1, 2), pos_kv[:1], *self.rope)
            vg = vf[r].transpose(1, 2)
            out[sl] = blk.forward_kv(x[sl], kg, vg, valid[sl])
        return out

    def forward(self, u: torch.Tensor, struct: tuple, host: tuple | None = None
                ) -> tuple[list[torch.Tensor], list[list[int]]]:
        """Local features ``u`` (N, d_t) and the quadtree -> the tokens of every window (levels concatenated) and
        the offset of each level. ``host`` is the same quadtree on the host, where the pooling bookkeeping then
        runs."""
        inv_all, metas, rel_all, _, _, n_all, nbr_all = struct
        b = len(metas)
        toks = u
        out: list[list[torch.Tensor]] = [[] for _ in range(b)]
        for lev in range(self.L):
            gid, offs, n_groups = _level_groups(inv_all, metas, lev)
            dt_run = toks.dtype
            e_l = self.level_embedding.weight[lev].to(dt_run)
            rel = _level_positions(rel_all, metas, lev)
            q = self.pma_queries.to(dt_run).unsqueeze(0).expand(n_groups, -1, -1)
            blocks = self.pma[: self.pma_l0] if lev == 0 else self.pma
            gid_host = None if host is None else _level_groups(host[0], metas, lev)[0]
            h = self._pool(blocks, q, toks, rel, gid, n_groups, gid_host)
            n_level = torch.cat(_window_slices(n_all if host is None else host[5], metas, lev))
            uniq_n, inv_n = torch.unique(n_level, return_inverse=True)
            uniq_n, inv_n = to_device(uniq_n, h.device), to_device(inv_n, h.device)
            with (torch.autocast(device_type=h.device.type, enabled=False)
                  if torch.is_autocast_enabled(h.device.type) else contextlib.nullcontext()):
                cnt = self.count_embedding(torch.log1p(uniq_n.float()).unsqueeze(-1))[inv_n]
            h = h + cnt.to(h.dtype).unsqueeze(1)
            flat = self._neighborhood(lev, h.reshape(-1, self.dt) + e_l, metas, nbr_all)
            for c in range(b):
                out[c].append(flat[self.K * offs[c]: self.K * (offs[c] + metas[c][lev][2])])
            toks = flat
        lvl_off = [[sum(mm[j][2] * self.K for j in range(lv)) for lv in range(self.L)] for mm in metas]
        return [torch.cat(o, dim=0) for o in out], lvl_off
