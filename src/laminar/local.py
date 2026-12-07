# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The local encoder (Section 2.2, Appendix C.3, eqs. 15 to 18): x_i = M g_i, L_loc pre-norm residual GATv2 layers on
the molecular graph, and u_i = [W_h h_i || W_x x_i]. No positional input enters; geometry reaches the local encoder
only through the graph.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig

HOP_ROWS = 16_384   # transcripts per chunk of one GATv2 hop: bounds the (rows, k + 1, heads, hidden) message
                    # tensor to about 0.6 GB in float32; rows are independent, so the split is exact


class GATv2Layer(nn.Module):
    """One GATv2 attention hop (Brody et al. 2022) over a degree-capped in-edge table.

    ``e_ij = a . LeakyReLU(W_r h_i + W_l h_j)``, softmax over the in-edges of i, output
    ``sum_j alpha_ij W_l h_j + b``. Parameter names follow PyTorch Geometric's ``GATv2Conv`` so released
    weights load unchanged. Under autocast the two projections are bfloat16 and the messages, the attention and
    the aggregation are computed from them in float32, as in the pretraining of the released weights.
    """

    def __init__(self, width: int, out_channels: int, heads: int, negative_slope: float = 0.2) -> None:
        super().__init__()
        self.heads, self.out_channels, self.negative_slope = heads, out_channels, negative_slope
        self.lin_l = nn.Linear(width, heads * out_channels)
        self.lin_r = nn.Linear(width, heads * out_channels)
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))
        self.bias = nn.Parameter(torch.zeros(heads * out_channels))
        for w in (self.lin_l.weight, self.lin_r.weight, self.att):
            fan = w.shape[-2] + w.shape[-1]
            nn.init.uniform_(w, -math.sqrt(6.0 / fan), math.sqrt(6.0 / fan))
        nn.init.zeros_(self.lin_l.bias)
        nn.init.zeros_(self.lin_r.bias)

    def forward(self, h: torch.Tensor, nbr: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``h`` (n, width), ``nbr``/``valid`` (n, F) in-edge sources -> (n, heads * out_channels)."""
        hh, c = self.heads, self.out_channels
        xl = self.lin_l(h).view(-1, hh, c)
        xr = self.lin_r(h).view(-1, hh, c)
        # without gradients the float32 copy is made once per hop, not once per chunk (the same values); with
        # gradients the cast stays after the gather
        src = xl if torch.is_grad_enabled() else xl.float()
        parts = []
        for lo in range(0, int(nbr.shape[0]), HOP_ROWS):
            rows = slice(lo, lo + HOP_ROWS)
            g = src[nbr[rows]].float()
            a = (F.leaky_relu(xr[rows].float().unsqueeze(1) + g, self.negative_slope) * self.att).sum(-1)
            a = a.masked_fill(~valid[rows].unsqueeze(-1), float("-inf")).softmax(dim=1)
            parts.append((a.unsqueeze(-1) * g).sum(1).reshape(-1, hh * c))
        out = parts[0] if len(parts) == 1 else torch.cat(parts)
        return out + self.bias


def fanin_table(edge_index: torch.Tensor, n: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Destination-major in-edge table of a degree-capped graph: ``(nbr (n, width), valid (n, width))``."""
    dst, src = edge_index[1], edge_index[0]
    order = torch.argsort(dst, stable=True)
    d_s, s_s = dst[order], src[order]
    dev, e = d_s.device, d_s.numel()
    counts = torch.zeros(n, dtype=torch.int32, device=dev).index_add_(0, d_s, torch.ones_like(d_s, dtype=torch.int32))
    counts = counts.long()   # counted in int32: Apple GPUs add no int64, and every in-degree fits
    start = counts.cumsum(0) - counts
    rank = torch.arange(e, device=dev, dtype=torch.int64) - start[d_s]
    nbr = torch.zeros(n, width, dtype=torch.int64, device=dev)
    valid = torch.zeros(n, width, dtype=torch.bool, device=dev)
    nbr[d_s, rank] = s_s
    valid[d_s, rank] = torch.ones_like(d_s, dtype=torch.bool)   # a device tensor: no host sync
    return nbr, valid


class LocalEncoder(nn.Module):
    """gene ids (N,) and the molecular graph -> u (N, d_t)."""

    def __init__(self, n_genes: int, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.fanin = int(cfg.k_nn) + 1
        width = cfg.gat_hidden * cfg.gat_heads
        self.gene_embedding = nn.Embedding(n_genes, cfg.gene_dim)
        self.in_proj = nn.Linear(cfg.gene_dim, width)
        self.gat = nn.ModuleList([GATv2Layer(width, cfg.gat_hidden, cfg.gat_heads)
                                     for _ in range(cfg.local_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(cfg.local_layers)])
        self.w_h = nn.Linear(width, cfg.d_tile - cfg.d_gene)
        self.w_x = nn.Linear(cfg.gene_dim, cfg.d_gene)
        nn.init.zeros_(self.w_h.bias)
        nn.init.zeros_(self.w_x.bias)

    def forward(self, gene: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Vocabulary rows ``gene`` (N,) and the molecular graph ``edge_index`` (2, E) -> u (N, d_t)."""
        x0 = self.gene_embedding(gene)
        x = self.in_proj(x0)
        n = int(gene.shape[0])
        loop = torch.arange(n, device=edge_index.device).view(1, -1).expand(2, -1)
        nbr, valid = fanin_table(torch.cat([edge_index, loop], dim=1), n, self.fanin)
        for layer, norm in zip(self.gat, self.norms):
            if torch.is_grad_enabled():
                x = checkpoint(self._hop, layer, norm, x, nbr, valid, use_reentrant=False)
            else:
                x = self._hop(layer, norm, x, nbr, valid)
        return torch.cat([self.w_h(x), self.w_x(x0)], dim=-1)

    @staticmethod
    def _hop(layer: GATv2Layer, norm: nn.LayerNorm, x: torch.Tensor, nbr: torch.Tensor,
             valid: torch.Tensor) -> torch.Tensor:
        """One pre-norm residual hop: x + GELU(GATv2(LayerNorm(x)))."""
        return x + F.gelu(layer(norm(x).to(x.dtype), nbr, valid))
