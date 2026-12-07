# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Configuration of the encoder and of whole-section inference (Section 2.2 and Appendix C.10 of the paper).

A model folder's ``config.json`` contains these two sections. Lengths are in micrometers; unknown keys raise an
error.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, get_args, get_origin, get_type_hints

LATTICE_UM = 8.0   # lattice of a section's Field (half the leaf tile); finer for a small window: field.default_lattice
OFFSETS = 8        # default placements of the window grid a field is averaged over (1: as the paper, Appendix C.10)
PLACEMENTS = (1, 4, 8, 16)      # numbers of placements a field can be averaged over


@dataclass
class ModelConfig:
    """Architecture settings (Section 2.2, Tables 6 and 9). They are stored in a model folder and determine the
    shapes of its weights."""

    gene_dim: int = 128                 # d_g, width of the gene embedding x_i = M_gene[g_i]
    gat_hidden: int = 128               # head width of the local encoder; local width = gat_hidden * gat_heads
    gat_heads: int = 8
    local_layers: int = 3               # L_loc
    d: int = 1024                       # field dimension: z_i lies on the unit sphere S^(d-1)
    d_gene: int = 128                   # columns of u_i that keep the gene embedding (W_x x_i in eq. 18)
    k_nn: int = 8                       # k_nn, neighbors per transcript in the molecular graph
    graph_radius_um: float = 15.0       # r_0, the radius of the molecular graph
    tile_um: float = 16.0               # s_0, the width of a leaf tile
    levels: int = 7                     # L, quadtree levels; the window is s0 * 2^(L-1) wide
    d_tile: int = 1024                  # d_tile, token width of the hierarchy
    tokens_per_tile: int = 4            # K, summary tokens per tile
    heads: int = 16                     # H, attention heads of the hierarchy and the readout
    mlp_ratio: int = 4
    pma_blocks: int = 2                 # pooling blocks per level above the leaf level
    pma_blocks_level0: int = 1          # pooling blocks at the leaf level
    neighborhood_blocks: int = 4        # D_nat, Neighborhood Attention blocks per level
    neighborhood_radius: int = 1        # neighborhood radius in tiles
    readout_levels: tuple[int, ...] = (0, 1, 2, 3)   # J_out, the levels eq. 6 reads


@dataclass
class DataConfig:
    """Settings for reading a table and splitting a section into inference windows."""

    min_qv: float = 20.0                # Xenium quality threshold: transcripts below it are dropped when reading
    window_um: float = 1024.0           # W, one encoder window
    margin_um: float = 128.0            # m, context halo; windows step by W - 2m and own their interior
    inference_cap: int = 400_000        # transcripts encoded per pass of an inference window (Appendix C.10)


@dataclass
class Config:
    """Encoder and inference-window settings. A window must be as wide as the top tile of its quadtree."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        m, d = self.model, self.data
        if abs(d.window_um - m.tile_um * 2 ** (m.levels - 1)) > 1e-6:
            raise ValueError(f"data.window_um ({d.window_um:g}) must equal model.tile_um * 2^(levels - 1) "
                             f"({m.tile_um * 2 ** (m.levels - 1):g})")
        if max(m.readout_levels) >= m.levels:
            raise ValueError("model.readout_levels must be below model.levels")

    @classmethod
    def sections(cls) -> tuple[str, ...]:
        """Return the names of the configuration sections."""
        return tuple(f.name for f in fields(cls))

    @property
    def base_bits(self) -> int:
        """Morton bits of the finest level (2**base_bits tiles per window side)."""
        return self.model.levels - 1

    @property
    def stride_um(self) -> float:
        """Step between inference windows, equal to the interior each window owns."""
        return self.data.window_um - 2.0 * self.data.margin_um

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as plain data (tuples as lists), as written to ``config.json``.

        Example:
            >>> from laminar.config import Config
            >>> Config().to_dict()["model"]["d"]
            1024
        """
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        """Build a configuration from nested dicts; unknown keys raise ``ValueError``.

        Example:
            >>> from laminar.config import Config
            >>> Config.from_dict({"model": {"d": 256}}).model.d
            256
        """
        return _build(cls, data)


def _plain(x: Any) -> Any:
    """Convert tuples to lists recursively, for writing to JSON and YAML."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _build(cls: type, data: dict[str, Any]) -> Any:
    """Build a dataclass from a dict. Unknown keys raise; numbers and tuples are coerced to the annotated types."""
    hints = get_type_hints(cls)
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown configuration key(s) {sorted(unknown)} in section {cls.__name__}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data or data[f.name] is None:
            continue
        val, typ = data[f.name], hints[f.name]
        if is_dataclass(typ):
            kwargs[f.name] = _build(typ, val)
        elif get_origin(typ) is tuple:
            kwargs[f.name] = tuple(get_args(typ)[0](v) for v in val)
        elif typ in (int, float):
            kwargs[f.name] = typ(float(val)) if typ is int else float(val)
        else:
            kwargs[f.name] = val
    return cls(**kwargs)
