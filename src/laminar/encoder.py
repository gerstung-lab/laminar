# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The Laminar encoder E_theta (Section 2.2): the local encoder, the multi-scale hierarchy and the transcript
readout, which map each transcript of a window to a unit vector.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .config import Config
from .hierarchy import Hierarchy, rope_band
from .local import LocalEncoder
from .quadtree import level_tables, structure
from .readout import Readout, build_row_pack, finalize, stencil_rows

READ_CHUNK = 4096   # transcripts per readout chunk: the gathered keys (chunk, heads, 64 tokens, d_t / heads) take
                    # about 1 GB in float32; transcripts are independent, so the split is exact


class Encoder(nn.Module):
    """The Laminar encoder. ``window(gene, u, edges)`` embeds one window; ``encode`` and ``read_all`` process a
    batch of windows. With gradients enabled, each part is recomputed when its gradient is needed."""

    def __init__(self, n_genes: int, cfg: Config) -> None:
        super().__init__()
        m = cfg.model
        self.k_tokens, self.n_levels, self.base_bits = m.tokens_per_tile, m.levels, cfg.base_bits
        self.neighborhood_radius = m.neighborhood_radius
        self.rope = rope_band(cfg.base_bits)
        self.local = LocalEncoder(n_genes, m)
        self.hierarchy = Hierarchy(m, self.rope)
        self.readout = Readout(m, self.rope, cfg.base_bits)

    def structure(self, u: torch.Tensor) -> tuple:
        """Build the quadtree of one window from window coordinates ``u`` (N, 2) in [0, 1)."""
        return structure(u, self.base_bits, self.n_levels, self.k_tokens, self.neighborhood_radius)

    def encode(self, gene: torch.Tensor, edge_index: torch.Tensor, struct: tuple,
               edge_counts: tuple[int, ...] | None = None, host: tuple | None = None
               ) -> tuple[torch.Tensor, list[torch.Tensor], list[list[int]]]:
        """Local encoder and hierarchy over a batch of windows -> (u (N, d_t), per-window tokens, level offsets).

        With several windows the local encoder runs per window (its graph is block-diagonal), so memory
        scales with one window; ``edge_counts`` gives each window's number of edges.
        """
        edge_index = edge_index.long()
        sizes = [m[0][1] for m in struct[1]]
        if len(sizes) > 1:
            parts, cs, es = [], 0, 0
            for c, n in enumerate(sizes):
                e_c = edge_index[:, es: es + edge_counts[c]] - cs
                es += edge_counts[c]
                if torch.is_grad_enabled():
                    parts.append(checkpoint(self.local, gene[cs:cs + n], e_c, use_reentrant=False))
                else:
                    parts.append(self.local(gene[cs:cs + n], e_c))
                cs += n
            u = torch.cat(parts)
        else:
            u = self.local(gene, edge_index)
        keys, lvl_off = self.hierarchy(u, struct, host)
        return u, keys, lvl_off

    def read_all(self, u: torch.Tensor, keys: torch.Tensor, inv_all: torch.Tensor, meta: list, lvl_off: list[int],
                 pos_u: torch.Tensor, keypos: torch.Tensor, nbr: list[torch.Tensor],
                 rows: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the readout v (n, d) of one window's transcripts ``rows`` (default: all), in chunks of
        ``READ_CHUNK``."""
        kv = self.readout.project(keys)
        n_out = u.shape[0] if rows is None else rows.shape[0]
        out = torch.empty(n_out, self.readout.d, device=u.device, dtype=torch.float32)
        pack = build_row_pack(inv_all, meta, lvl_off, self.readout.levels, self.k_tokens, nbr, self.base_bits)

        def chunk_fn(u_s: torch.Tensor, pos_s: torch.Tensor, k_even: torch.Tensor, k_odd: torch.Tensor,
                     v: torch.Tensor, sel: slice | torch.Tensor) -> torch.Tensor:
            """Compute the readout of one chunk of transcripts."""
            stencil, logw = stencil_rows(pack, sel, self.k_tokens, keypos, pos_s)
            return self.readout(u_s, (k_even, k_odd, v), stencil, pos_s, keypos, logw)

        ratio = 0.0
        for s in range(0, n_out, READ_CHUNK):
            e = min(s + READ_CHUNK, n_out)
            sel = slice(s, e) if rows is None else rows[s:e]
            if torch.is_grad_enabled():
                v = checkpoint(chunk_fn, u[sel], pos_u[sel], *kv, sel, use_reentrant=False)
            else:
                v = chunk_fn(u[sel], pos_u[sel], *kv, sel)
            out[s:e] = v.float()
            ratio = ratio + self.readout.last_branch_ratio * (e - s)
        self.readout.last_branch_ratio = ratio / max(1, n_out)
        return out

    @torch.no_grad()
    def window(self, gene: torch.Tensor, u: torch.Tensor, edge_index: torch.Tensor, struct: tuple | None = None,
               rows: torch.Tensor | None = None, tokens: bool = False
               ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Compute the unit embeddings z of one window.

        ``gene`` (N,) are vocabulary rows, ``u`` (N, 2) window coordinates in [0, 1), and ``edge_index`` (2, E) the
        molecular graph. ``struct`` is the window's quadtree (built from ``u`` on the CPU when omitted). All N
        transcripts are encoded, and ``rows`` selects those to read out (default: all), which skips the readout for
        transcripts that only provide context. With ``tokens`` it also returns the tile tokens of every hierarchy
        level, level 0 first, each (tiles x K, d_tile).

        Example:
            >>> z = encoder.window(gene, u, edges)  # doctest: +SKIP
            >>> z, levels = encoder.window(gene, u, edges, tokens=True)  # doctest: +SKIP
            >>> [t.shape for t in levels]  # doctest: +SKIP
        """
        dev = u.device
        st = self.structure(u.cpu()) if struct is None else struct
        dv = [t.to(dev, non_blocking=True) for t in (st[0], st[2], st[3], st[5], st[6])]
        sd = (dv[0], [st[1]], dv[1], [dv[2]], [st[4]], dv[3], dv[4])
        host = (st[0], [st[1]], st[2], st[3], [st[4]], st[5], st[6])
        feat, keys, lvl_off = self.encode(gene, edge_index, sd, host=host)
        raw = self.read_all(feat, keys[0], sd[0], st[1], lvl_off[0], u, sd[3][0], level_tables(sd[6], [st[1]], 0),
                            rows)
        z = finalize(raw)
        if not tokens:
            return z
        bounds = [*lvl_off[0], keys[0].shape[0]]
        return z, [keys[0][a:b] for a, b in zip(bounds[:-1], bounds[1:])]
