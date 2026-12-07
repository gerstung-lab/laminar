# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The top-down transcript readout (Laminar encoder, Section 2.2): c_i = Attn(W_q u_i, H_i^ctx; w_i),
v_i = W_r u_i + W_o c_i, z_i = v_i / ||v_i||.

H_i^ctx contains the K tokens of the four tiles around p_i (its own tile and the nearest neighbors along x, y and
the diagonal) at every readout level, and w_i are their bilinear (hat) weights, added to the attention logits as
log w. A single attention over all levels mixes the scales.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import rope_angles
from .config import ModelConfig
from .quadtree import l2norm, neighbor_offsets, to_device

STENCIL = 4            # tiles per level in H_i^ctx
ABSENT_LOGIT = -1e4    # logit of a stencil tile that does not exist (outside the window or empty)
MIN_WEIGHT = 1e-6      # floor of a bilinear weight before its logarithm
_SLOT = {dxy: i for i, dxy in enumerate(neighbor_offsets(1))}
_SLOT_X = (_SLOT[(1, 0)], _SLOT[(-1, 0)])
_SLOT_Y = (_SLOT[(0, 1)], _SLOT[(0, -1)])
_SLOT_XY = (_SLOT[(1, 1)], _SLOT[(1, -1)], _SLOT[(-1, 1)], _SLOT[(-1, -1)])


def hat_weights(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bilinear weights of the 2x2 stencil from the offset ``d`` (..., 2) to the own tile center in tile units,
    and the signs that pick the x, y and diagonal neighbors."""
    sx = torch.where(d[..., 0] >= 0, 1, -1)
    sy = torch.where(d[..., 1] >= 0, 1, -1)
    ax, ay = d[..., 0].abs().clamp(max=1.0), d[..., 1].abs().clamp(max=1.0)
    w = torch.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay], dim=-1)
    return w, sx, sy


class RowPack(NamedTuple):
    """One window's readout tables, built once: each leaf tile's ancestors at the readout levels and the
    neighbor tables of those levels."""

    inv0: torch.Tensor
    anc: torch.Tensor
    lvl_off: torch.Tensor
    ks: torch.Tensor
    nbr: torch.Tensor
    nbr_off: torch.Tensor
    scale: torch.Tensor


def build_row_pack(inv_all: torch.Tensor, meta: list, lvl_off: list[int], levels: tuple[int, ...],
                   k_tokens: int, nbr: list[torch.Tensor], base_bits: int) -> RowPack:
    """The readout tables of one window (see :class:`RowPack`)."""
    dev = inv_all.device
    want = set(int(lv) for lv in levels)
    used = [lev for lev in range(max(want) + 1) if lev in want]
    o0, n0, g0, _ = meta[0]
    cur = torch.arange(g0, device=dev)
    cols = [cur] if 0 in want else []
    for lev in range(1, max(want) + 1):
        ol, nl, _, _ = meta[lev]
        cur = inv_all[ol: ol + nl][cur * k_tokens]
        if lev in want:
            cols.append(cur)
    tabs, starts, s = [], [], 0
    for lev in used:
        tabs.append(nbr[lev])
        starts.append(s)
        s += int(nbr[lev].shape[0])
    return RowPack(inv_all[o0: o0 + n0], torch.stack(cols, dim=1),
                   to_device(torch.tensor([lvl_off[lev] for lev in used], dtype=torch.long), dev),
                   torch.arange(k_tokens, device=dev), torch.cat(tabs).to(dev),
                   to_device(torch.tensor(starts, dtype=torch.long), dev),
                   to_device(torch.tensor([float(1 << (base_bits - lev)) for lev in used], dtype=torch.float32), dev))


def stencil_rows(pack: RowPack, sel: slice | torch.Tensor, k_tokens: int, keypos: torch.Tensor,
                 pos_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the token rows of H_i^ctx (n, levels * 4 * K) for the selected transcripts and their log hat
    weights."""
    p = pos_u.float()
    n, L = p.shape[0], pack.anc.shape[1]
    with torch.no_grad():
        anc = pack.anc[pack.inv0[sel]]
        cen = keypos[pack.lvl_off[None, :] + anc * k_tokens].float()
        d = (p[:, None, :] - cen) * pack.scale[None, :, None]
        w, sx, sy = hat_weights(d)
        s_x = torch.where(sx > 0, _SLOT_X[0], _SLOT_X[1])
        s_y = torch.where(sy > 0, _SLOT_Y[0], _SLOT_Y[1])
        s_xy = torch.where(sx > 0, torch.where(sy > 0, _SLOT_XY[0], _SLOT_XY[1]),
                           torch.where(sy > 0, _SLOT_XY[2], _SLOT_XY[3]))
        nb = pack.nbr[(pack.nbr_off[None, :] + anc)[:, :, None], torch.stack([s_x, s_y, s_xy], dim=-1)]
        groups = torch.cat([anc[:, :, None], nb], dim=-1)
        present = groups >= 0
        groups = torch.where(present, groups, anc[:, :, None])
        logw = torch.where(present, w.clamp_min(MIN_WEIGHT).log(), torch.full_like(w, ABSENT_LOGIT))
    rows = pack.lvl_off[None, :, None, None] + groups[:, :, :, None] * k_tokens + pack.ks
    rows = rows.reshape(n, L * STENCIL * k_tokens)
    if keypos.shape[0] < 2 ** 31:
        rows = rows.to(torch.int32)
    return rows, logw[:, :, :, None].expand(n, L, STENCIL, k_tokens).reshape(n, L * STENCIL * k_tokens).detach()


def rotate_pairs(a: torch.Tensor, b: torch.Tensor, pos: torch.Tensor, f_min: float, f_max: float) -> torch.Tensor:
    """The 2-D rotary position of :func:`laminar.attention.rope2d` on gathered keys: ``a``, ``b`` (n, M, H, dh / 2)
    are the two members of every rotation pair, ``pos`` (n, M, 2) their offsets -> (n, M, H, dh). The same products
    as ``rope2d``, on keys laid out by token so that every operation reads contiguous memory."""
    cos, sin = rope_angles(pos, a.shape[-1] * 2, f_min, f_max, a.device)
    cos, sin = cos.unsqueeze(2).to(a.dtype), sin.unsqueeze(2).to(a.dtype)
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


class Readout(nn.Module):
    """Eq. 6 (Appendix C.6, eq. 28): one cross-attention from each transcript to the tokens of its 2 x 2 tile stencil
    at every readout level, added to a direct projection of its local feature."""

    def __init__(self, cfg: ModelConfig, rope: tuple[float, float], base_bits: int) -> None:
        super().__init__()
        dt = cfg.d_tile
        self.heads, self.rope, self.K, self.levels = cfg.heads, rope, cfg.tokens_per_tile, tuple(cfg.readout_levels)
        self.n_q, self.n_kv = nn.LayerNorm(dt), nn.LayerNorm(dt)
        self.w_q, self.k_proj, self.v_proj = nn.Linear(dt, dt), nn.Linear(dt, dt), nn.Linear(dt, dt)
        dh = dt // self.heads
        self.g_q, self.g_k = nn.Parameter(torch.full((dh,), dh ** 0.5)), nn.Parameter(torch.full((dh,), dh ** 0.5))
        self.w_o = nn.Linear(dt, cfg.d)
        self.w_r = nn.Linear(dt, cfg.d)
        self.d = int(cfg.d)
        self.n_cols = STENCIL * self.K * len(self.levels)
        scale = torch.tensor([2.0 ** (base_bits - int(lv)) for lv in self.levels]).repeat_interleave(STENCIL * self.K)
        self.register_buffer("col_scale", scale, persistent=False)
        self.last_branch_ratio: torch.Tensor | float = 0.0

    def project(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Keys and values of one window's tokens, once per token: (G*K, d_t) -> the even and the odd channels of
        the keys, each (G*K, H, dh / 2) (the two members of every rotation pair), and the values (G*K, H, dh)."""
        src = self.n_kv(keys)
        k = F.normalize(self.k_proj(src).view(src.shape[0], self.heads, -1), dim=-1) * self.g_k
        return k[..., 0::2].contiguous(), k[..., 1::2].contiguous(), self.v_proj(src).view(src.shape[0], self.heads, -1)

    def forward(self, u: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor], rows: torch.Tensor,
                pos_u: torch.Tensor, keypos: torch.Tensor, logw: torch.Tensor) -> torch.Tensor:
        """``u`` (n, d_t) local features, ``rows``/``logw`` (n, M) their stencil tokens -> v (n, d)."""
        n, dt = u.shape
        k_even, k_odd, v = kv
        q = F.normalize(self.w_q(self.n_q(u)).view(n, 1, self.heads, -1).transpose(1, 2), dim=-1) * self.g_q
        amp = torch.get_autocast_dtype(u.device.type) if torch.is_autocast_enabled(u.device.type) else None
        rows = rows.long()
        delta = (keypos[rows] - pos_u.unsqueeze(1)).float() * self.col_scale[None, :, None]
        kg = rotate_pairs(k_even[rows], k_odd[rows], delta, *self.rope).transpose(1, 2)
        if amp is not None and not torch.is_grad_enabled():
            vg = v.to(amp)[rows].transpose(1, 2)   # rounding before the gather: the same values, half the traffic
        else:
            vg = v[rows].transpose(1, 2)
        if amp is not None:
            kg, q, vg, logw = kg.to(amp), q.to(amp), vg.to(amp), logw.to(amp)
        a = F.scaled_dot_product_attention(q, kg, vg, attn_mask=logw.view(n, 1, 1, -1).to(q.dtype))
        a = a.transpose(1, 2).reshape(n, dt)
        direct = self.w_r(u)
        ctx = self.w_o(a)
        with torch.no_grad():
            self.last_branch_ratio = (ctx.norm(dim=-1) / direct.norm(dim=-1).clamp_min(1e-6)).mean()
        return direct + ctx


def finalize(v: torch.Tensor) -> torch.Tensor:
    """z_i = v_i / ||v_i||, the unit transcript embeddings of the field."""
    return l2norm(v)
