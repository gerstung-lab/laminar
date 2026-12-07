# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Attention blocks of the hierarchy and the transcript readout (Section 2.2, Appendix C.4): pre-norm Transformer
blocks with query-key normalization and 2-D rotary positions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def split_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """(B, N, d) -> (B, heads, N, d / heads)."""
    b, n, d = x.shape
    return x.reshape(b, n, heads, d // heads).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(B, heads, N, d / heads) -> (B, N, d)."""
    b, h, n, dh = x.shape
    return x.transpose(1, 2).reshape(b, n, h * dh)


def rope_angles(pos: torch.Tensor, dh: int, f_min: float, f_max: float, device: torch.device
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosines and sines (..., dh / 2) of the rotation angles at ``pos`` (..., 2): dh/4 frequencies per axis,
    geometric in [f_min, f_max] cycles per unit of ``pos``, x first."""
    dh4 = dh // 4
    f = f_min * (f_max / f_min) ** (torch.arange(dh4, device=device, dtype=torch.float32) / max(1, dh4 - 1))
    pos = pos.float()
    ang = torch.cat([pos[..., 0:1] * f, pos[..., 1:2] * f], dim=-1) * (2.0 * torch.pi)
    return ang.cos(), ang.sin()


def rope2d(x: torch.Tensor, pos: torch.Tensor, f_min: float, f_max: float) -> torch.Tensor:
    """2-D rotary position on ``x`` (B, H, L, dh) at ``pos`` (B, L, 2): dh/4 rotation pairs per axis with
    frequencies geometric in [f_min, f_max] cycles per unit of ``pos``."""
    cos, sin = rope_angles(pos, x.shape[-1], f_min, f_max, x.device)
    cos, sin = cos.unsqueeze(1).to(x.dtype), sin.unsqueeze(1).to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Block(nn.Module):
    """``x += ls1 * o(attn(N(x), N(kv)))`` then ``x += ls2 * ffn(N(x))``; the queries attend to ``kv``.

    Queries and keys are L2-normalized per head and scaled by learned gains (QK-norm). ``d_kv`` marks a
    cross-attention block whose keys and values have their own width and LayerNorm.
    """

    def __init__(self, dim: int, heads: int, mlp_ratio: int, *, d_kv: int | None = None,
                 layerscale: float = 1e-4) -> None:
        super().__init__()
        self.heads = heads
        self.n_q = nn.LayerNorm(dim)
        self.n_kv = nn.LayerNorm(d_kv) if d_kv is not None else None
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(d_kv or dim, dim)
        self.v_proj = nn.Linear(d_kv or dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        dh = dim // heads
        self.g_q = nn.Parameter(torch.full((dh,), dh ** 0.5))
        self.g_k = nn.Parameter(torch.full((dh,), dh ** 0.5))
        self.n_f = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, dim * mlp_ratio)
        self.last = nn.Linear(dim * mlp_ratio, dim)
        self.ls1 = nn.Parameter(torch.full((dim,), layerscale))
        self.ls2 = nn.Parameter(torch.full((dim,), layerscale))

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None, key_valid: torch.Tensor | None = None,
                pos_q: torch.Tensor | None = None, pos_kv: torch.Tensor | None = None,
                rope: tuple[float, float] | None = None) -> torch.Tensor:
        """One block on queries ``x`` (B, Lq, dim). Keys and values come from ``kv`` (B, Lk, d_kv), or from
        ``x`` when ``kv`` is None; ``key_valid`` (B, Lk) masks padded keys; with ``rope``, queries and keys are
        rotated by their positions ``pos_q`` and ``pos_kv``."""
        hq = self.n_q(x)
        src = hq if kv is None else (self.n_kv or self.n_q)(kv)
        q = F.normalize(split_heads(self.q_proj(hq), self.heads), dim=-1) * self.g_q
        k = F.normalize(split_heads(self.k_proj(src), self.heads), dim=-1) * self.g_k
        v = split_heads(self.v_proj(src), self.heads)
        if rope is not None and pos_q is not None and pos_kv is not None:
            q = rope2d(q, pos_q, *rope)
            k = rope2d(k, pos_kv, *rope)
        return self._attend(x, q, k, v, key_valid)

    def project_kv(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute keys and values (N, H, dh) once per token, for callers that gather them per query."""
        src = (self.n_kv or self.n_q)(kv)
        k = F.normalize(self.k_proj(src).view(src.shape[0], self.heads, -1), dim=-1) * self.g_k
        v = self.v_proj(src).view(src.shape[0], self.heads, -1)
        return k, v

    def forward_kv(self, x: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   key_valid: torch.Tensor | None = None) -> torch.Tensor:
        """:meth:`forward` with keys and values (B, H, Lk, dh) from :meth:`project_kv`, already gathered."""
        q = F.normalize(split_heads(self.q_proj(self.n_q(x)), self.heads), dim=-1) * self.g_q
        return self._attend(x, q, k, v, key_valid)

    def _attend(self, x: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                key_valid: torch.Tensor | None) -> torch.Tensor:
        """Attend with prepared queries, keys and values, then apply the block's two residual updates."""
        mask = None if key_valid is None else key_valid[:, None, None, :]
        a = self.o_proj(merge_heads(F.scaled_dot_product_attention(q, k, v, attn_mask=mask)))
        x = x + self.ls1 * a
        f = self.last(F.gelu(self.up(self.n_f(x))))
        return x + self.ls2 * f


def rescale_init(blocks: list[Block]) -> None:
    """Divide block i's output projections by sqrt(2i), so the residual stream starts at a fixed scale."""
    with torch.no_grad():
        for i, b in enumerate(blocks, start=1):
            b.o_proj.weight.div_((2.0 * i) ** 0.5)
            b.last.weight.div_((2.0 * i) ** 0.5)
