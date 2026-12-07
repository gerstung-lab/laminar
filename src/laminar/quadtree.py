# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The quadtree over one window (Appendix C.1, eqs. 10 and 11; Appendix C.5): Morton tile codes, the tile pyramid and
its neighbor tables.

Coordinates are window-normalized, u in [0, 1)^2. Level 0 has 2**base_bits tiles of width s0 per side, and every
level above halves the number of tiles per side. Each tile has K summary tokens: a level-0 tile pools its
transcripts, and a tile above pools the tokens of its occupied children (at most four).
"""
from __future__ import annotations

import torch


def morton_codes(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Z-order tile code (N,) of points ``u`` (N, 2) on a ``2**bits`` grid per axis."""
    n_side = 1 << bits
    ix = (u[:, 0] * n_side).floor().clamp_(0, n_side - 1).to(torch.int64)
    iy = (u[:, 1] * n_side).floor().clamp_(0, n_side - 1).to(torch.int64)
    return interleave(ix, iy, bits)


def interleave(ix: torch.Tensor, iy: torch.Tensor, bits: int) -> torch.Tensor:
    """Morton code of integer grid coordinates (x bits on the odd positions)."""
    b = torch.arange(bits, device=ix.device)
    return ((((ix[:, None] >> b) & 1) << (2 * b + 1)).sum(1)
            | (((iy[:, None] >> b) & 1) << (2 * b)).sum(1))


def tile_coords(code: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer grid coordinates (ix, iy) of Morton ``code`` on the ``2**bits`` grid."""
    b = torch.arange(bits, device=code.device)
    ix = (((code[:, None] >> (2 * b + 1)) & 1) << b).sum(1)
    iy = (((code[:, None] >> (2 * b)) & 1) << b).sum(1)
    return ix, iy


def tile_centers(code: torch.Tensor, bits: int) -> torch.Tensor:
    """Tile centers (n, 2) in window coordinates."""
    ix, iy = tile_coords(code, bits)
    return (torch.stack([ix, iy], 1).float() + 0.5) / float(1 << bits)


def neighbor_offsets(radius: int) -> list[tuple[int, int]]:
    """The (2r+1)^2 neighborhood displacements in a fixed row-major order; the own tile is the center."""
    return [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1)]


def group_counts(group_id: torch.Tensor, n_groups: int) -> torch.Tensor:
    """Members per group, without the host synchronisation of ``bincount``. Counted in int32 (Apple GPUs add no
    int64; every count fits) and returned as int64."""
    out = torch.zeros(n_groups, dtype=torch.int32, device=group_id.device)
    return out.index_add_(0, group_id, torch.ones_like(group_id, dtype=torch.int32)).long()


def to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move ``t`` to ``device``; a host tensor goes through pinned memory, so the copy does not wait for the GPU."""
    if t.device == device:
        return t
    return (t.pin_memory() if device.type == "cuda" else t).to(device, non_blocking=True)


def pad_groups(tokens: torch.Tensor, group_id: torch.Tensor, n_groups: int, width: int
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter ragged ``tokens`` (M, d) into ``(n_groups, width, d)`` plus a validity mask, members in order."""
    m, d = tokens.shape
    counts = group_counts(group_id, n_groups)
    order = torch.argsort(group_id, stable=True)
    g_sorted = group_id[order]
    within = torch.arange(m, device=tokens.device) - (counts.cumsum(0) - counts)[g_sorted]
    padded = tokens.new_zeros(n_groups, width, d)
    valid = torch.zeros(n_groups, width, dtype=torch.bool, device=tokens.device)
    g_sorted = g_sorted.clamp(0, n_groups - 1)
    within = within.clamp(0, width - 1)
    padded[g_sorted, within] = tokens[order]
    valid[g_sorted, within] = torch.ones_like(g_sorted, dtype=torch.bool)   # a device tensor: no host sync
    return padded, valid


def l2norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rows projected onto the unit sphere; ``eps`` guards a zero row."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def structure(u: torch.Tensor, base_bits: int, n_levels: int, k_tokens: int, neighborhood_radius: int = 1) -> tuple:
    """The pyramid of one window: ``(inv_all, meta, rel_all, keypos, key_off, n_all, nbr_all)``.

    Per level l: ``inv`` maps each child (a transcript at l = 0, a token below otherwise) to its tile;
    ``meta[l] = (offset into inv_all, children, tiles, largest tile)``; ``rel`` is the child position relative
    to its tile center in tile units; ``keypos`` the token positions (tile centers, K per tile); ``n_all`` the
    transcript count of each tile; ``nbr_all`` the (tiles, (2r+1)^2) neighbor table (-1 where absent).
    """
    offsets = neighbor_offsets(neighborhood_radius)
    child_codes = morton_codes(u, base_bits)
    child_pos = u
    parts, meta, rel, key, key_off, n_parts, nbr_parts = [], [], [], [], [], [], []
    tile_n: torch.Tensor | None = None
    off = ko = 0
    for lev in range(n_levels):
        bits = base_bits - lev
        uniq, inv = torch.unique(child_codes, sorted=True, return_inverse=True)
        counts = torch.bincount(inv, minlength=uniq.numel())
        if lev == 0:
            tile_n = counts.clone()
        else:
            nl = torch.zeros(uniq.numel(), dtype=tile_n.dtype)
            nl.index_add_(0, inv[::k_tokens], tile_n)
            tile_n = nl
        n_parts.append(tile_n)
        parts.append(inv)
        meta.append((off, int(inv.numel()), int(uniq.numel()), int(counts.max()) if inv.numel() else 1))
        off += int(inv.numel())
        key_off.append(ko)
        ko += int(uniq.numel()) * k_tokens
        cen = tile_centers(uniq, bits)
        rel.append((child_pos - cen[inv]) * float(1 << bits))
        key.append(cen.repeat_interleave(k_tokens, 0))
        ix, iy = tile_coords(uniq, bits)
        side = 1 << bits
        cols = []
        for dx, dy in offsets:
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < side) & (jy >= 0) & (jy < side)
            code_n = interleave(jx.clamp(0, side - 1), jy.clamp(0, side - 1), bits)
            pos = torch.searchsorted(uniq, code_n).clamp(max=max(0, uniq.numel() - 1))
            hit = ok & (uniq[pos] == code_n)
            cols.append(torch.where(hit, pos, torch.full_like(pos, -1)))
        nbr_parts.append(torch.stack(cols, dim=1))
        child_codes = (uniq >> 2).repeat_interleave(k_tokens)
        child_pos = cen.repeat_interleave(k_tokens, 0)
    return (torch.cat(parts), meta, torch.cat(rel), torch.cat(key), key_off, torch.cat(n_parts),
            torch.cat(nbr_parts))


def level_tables(nbr_all: torch.Tensor, metas: list, c: int) -> list[torch.Tensor]:
    """Window ``c``'s per-level neighbor tables out of a batch's ``nbr_all`` (levels within windows)."""
    off = sum(m[2] for i in range(c) for m in metas[i])
    out = []
    for lev in range(len(metas[c])):
        g = metas[c][lev][2]
        out.append(nbr_all[off: off + g])
        off += g
    return out
