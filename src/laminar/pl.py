# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Plots of a tissue embedding field (matplotlib only): the section colored by its regional embeddings, a UMAP of
queried units, and the same units on the sphere. A query unit is a cell, a niche, a region or a bin.

A section can be plotted at three resolutions. ``field`` shows bins as an image, or queried units as discs. ``cells``
shows every cell as its outline, the rounded convex hull of its transcripts, filled with its color. ``transcripts``
shows every transcript as a point, colored by its own vector when the field stores per-transcript vectors
(``embed(..., vectors=...)``) and otherwise by its cell or bin, optionally with cell outlines.
``window=(x0, y0, x1, y1)`` restricts a plot to one rectangle of the section, and ``zoom`` shows one location at
several magnifications side by side, from the whole section down to single transcripts.

All plots accept the same ``color`` argument: None colors a unit by its regional embedding, and the name of an
``obs`` column colors it by that column (with a legend for categories and a color bar for numbers).

``basis`` selects one of three ways to map regional embeddings to RGB.

``basis="section"`` is PCA to RGB for a single section: the three leading principal directions of the units shown,
each stretched from its 5th to its 95th percentile onto [0, 1]. It is the default for one section. The colors are
specific to that plot, so two sections plotted separately are not comparable. An array (d, 3) replaces the principal
directions, with the same stretch.

``fit_colors`` fits this recipe once, on units of your choice, and returns the map. Passed as ``basis=``, the map
colors other units, windows and figures by the same rule. ``zoom`` fits one map for all its panels.

``basis="shared"`` is the fixed affine map distributed with the weights,
``rgb = clip(0.5 + 0.5 * (x @ basis - center) / (stretch * scale))``. It uses no statistic of the units shown, so the
same regional embedding has the same color in every section and every plot. It is the default when several sections
are plotted together (the two defaults are the constants ``DEFAULT_BASIS`` and ``SEVERAL_BASIS``). The map projects
many dimensions onto three, so different regional embeddings can share a color.

``stretch`` (default 1.0 in every function) sets the contrast. For ``"shared"`` and for maps from ``fit_colors`` it
multiplies the map's own ``scale``, and 1.0 is the map as fitted. For ``"section"`` and arrays, 1.0 is the 5th to
95th percentile range. Smaller values increase the contrast and larger values reduce it.

A numeric column is mapped onto ``cmap`` (default ``NUMBERS``) from ``vmin`` to ``vmax`` (default: the column's
range), so panels plotted with the same two values share one color scale. ``legend=False`` omits the legend or color
bar, for figures with one key for several panels.
"""
from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

UMAP_HINT = 'pip install "laminar-bio[plot]"'   # the extra bounds umap-learn below 0.6
DEFAULT_BASIS = "section"   # colors of one section: its own principal directions, 5th to 95th percentile stretch
SEVERAL_BASIS = "shared"    # colors of several sections drawn together: the map shipped with the weights
PERCENTILES = (5.0, 95.0)  # the range of each color channel that ``stretch=1.0`` maps onto [0, 1]
PCA_SAMPLE = 50_000       # units used to fit the principal directions and the percentiles of basis="section"
CATEGORIES = ("tab20", "tab20b", "tab20c")   # color maps of a categorical obs column, their gray shades left out
NUMBERS = "viridis"       # matplotlib color map of a numeric obs column
MISSING = (0.88, 0.88, 0.88)  # color of a unit whose obs value is missing (never one of the category colors)
LEGEND_ROWS = 20          # legend entries per column
DISC_FILL = 0.9           # a unit's disc spans this share of the median distance between neighboring units
OTHER = {True: (0.24, 0.24, 0.27), False: (0.84, 0.84, 0.86)}   # cells and transcripts outside the units drawn, on a
#                                                                 dark (True) or light (False) background
SIZE = (6, 6)             # inches of a new figure of one section
SHARP = 2.25              # marker area (points squared) below which transcripts are drawn without antialiasing: a
#                           point smaller than a pixel then covers one whole pixel at full color, not part of it dimmed
CRISP = 10.0              # spacing of cells (points) below which their outlines are drawn without antialiasing: the
#                           edges of many small cells stay sharp, and the image stays small
TILE = 64.0               # side (um) of the tiles in which per-transcript vectors are read for a picture
VECTOR_ROWS = 8192        # per-transcript vectors read at a time for a picture
POINTS = 1.6              # distance on the page (points) from which zoom draws single transcripts, or cells
TRIM, TRIM_FROM = 0.05, 20  # a cell's outline leaves out this share of its transcripts, the farthest from its center,
#                           when the cell has at least this many
EDGE = 0.72               # on a light background the edge of a cell is its own color darkened to this share, so that a
#                           pale cell keeps its shape; on a dark background the edge has the color of the background
ZOOM_PANEL = 2.4          # inches of one panel of a new zoom figure
ZOOM_FIT = 4              # zoom fits its colors on bins of this many lattice widths when the field has no cells


def colors(x: np.ndarray, basis: np.ndarray | str = DEFAULT_BASIS, model_basis: Mapping[str, np.ndarray] | None = None,
           stretch: float = 1.0) -> np.ndarray:
    """Map regional embeddings ``x`` (n, d) to RGB in [0, 1] (n, 3); see the module docstring for ``basis`` and
    ``stretch``.

    ``model_basis`` is the map distributed with the weights (``model.color_map``: ``basis`` (d, 3), ``center``
    (3,), ``scale`` (3,)). Without it, ``basis="shared"`` falls back to ``"section"`` with a warning.

    Example:
        >>> import numpy as np
        >>> from laminar.pl import colors
        >>> colors(np.eye(4), basis="section").shape
        (4, 3)
    """
    x = np.asarray(x, np.float32)
    basis = _check_basis(basis)
    if isinstance(basis, Mapping):
        return _model_rgb(x, basis, stretch)
    if isinstance(basis, str) and basis == "shared":
        if model_basis is not None:
            return _model_rgb(x, model_basis, stretch)
        _warn_no_map()
        basis = "section"
    b = _directions(x[:: _stride(x.shape[0])] if isinstance(basis, str) else x[:0], basis, x.shape[1])
    return _section_rgb(x @ b, _channel_range(x[:: _stride(x.shape[0])] @ b), stretch)


def fit_colors(x: Any, basis: np.ndarray | str = DEFAULT_BASIS) -> dict[str, np.ndarray]:
    """Fit a map from regional embeddings to RGB, to color several plots consistently.

    ``x`` contains the units to fit on: an AnnData of queried units or an array (n, d) of regional embeddings.
    ``basis`` is ``"section"`` (their three leading principal directions) or an array (d, 3) of
    directions. Each direction is stretched from its 5th to its 95th percentile onto [0, 1]. The returned map has
    the same form as the map distributed with the weights (``basis`` (d, 3), ``center`` (3,), ``scale`` (3,)).
    Passed as ``basis=`` to any function in this module, it colors other units, windows and figures by the same
    rule, so a color represents the same regional embedding in all of them.

    Example:
        >>> import numpy as np
        >>> from laminar.pl import colors, fit_colors
        >>> rule = fit_colors(np.eye(4))
        >>> colors(np.eye(4)[:2], basis=rule).shape
        (2, 3)
    """
    x = np.asarray(x.obsm["X_laminar"] if hasattr(x, "obsm") else x, np.float32)
    if isinstance(basis, str) and basis != "section":
        raise ValueError(f"fit_colors fits basis='section' or an array of directions, not {basis!r}")
    sample = x[:: _stride(x.shape[0])]
    b = _directions(sample if isinstance(basis, str) else x[:0], basis, x.shape[1])
    rng = _channel_range(sample @ b)
    return {"basis": b, "center": rng.mean(0).astype(np.float32),
            "scale": (np.maximum(rng[1] - rng[0], 1e-6) / 2.0).astype(np.float32)}


def _stride(n: int) -> int:
    """Return the sampling stride for fitting principal directions on at most PCA_SAMPLE units."""
    return max(1, -(-n // PCA_SAMPLE))


def _check_basis(basis: Any) -> Any:
    """Validate ``basis`` (``"model"``, the earlier name of ``"shared"``, is accepted) or raise a ValueError."""
    if isinstance(basis, Mapping):
        missing = [k for k in ("basis", "center", "scale") if k not in basis]
        if missing:
            raise ValueError(f"a map given as basis needs 'basis', 'center' and 'scale'; missing: {missing}")
        return basis
    if isinstance(basis, str) and basis == "model":
        return "shared"
    if isinstance(basis, str) and basis not in ("shared", "section"):
        raise ValueError(f"basis must be 'section', 'shared', a (d, 3) array or a map of fit_colors, not {basis!r}")
    return basis


def _warn_no_map() -> None:
    """Warn that basis='shared' falls back to 'section' for units without a color map."""
    warnings.warn("these units have no color map: colors come from the principal directions of the "
                  "units shown (basis='section') and are not comparable between calls", stacklevel=3)


def _model_rgb(x: np.ndarray, model_basis: Mapping[str, np.ndarray], stretch: float) -> np.ndarray:
    """Apply the distributed affine map to regional embeddings ``x``; no statistic of ``x`` is used."""
    p = x @ np.asarray(model_basis["basis"], np.float32)
    p = (p - np.asarray(model_basis["center"])) / (stretch * np.asarray(model_basis["scale"]))
    return np.clip(0.5 + 0.5 * p, 0.0, 1.0)


def _directions(sample: np.ndarray, basis: np.ndarray | str, d: int) -> np.ndarray:
    """Return the (d, 3) directions of a section basis: the top three principal directions of ``sample``, or the
    given array."""
    if isinstance(basis, str):
        mean = sample.mean(0, dtype=np.float64)
        cov = np.zeros((d, d))
        for a in range(0, sample.shape[0], 4096):          # covariance in blocks: no copy of the whole sample
            block = sample[a:a + 4096].astype(np.float64) - mean
            cov += block.T @ block
        vectors = np.linalg.eigh(cov)[1][:, ::-1][:, :3]
        vectors = vectors * np.sign(vectors[np.abs(vectors).argmax(0), np.arange(vectors.shape[1])])
        return np.pad(vectors, ((0, 0), (0, 3 - vectors.shape[1]))).astype(np.float32)
    b = np.asarray(basis, np.float32)
    if b.shape != (d, 3):
        raise ValueError(f"an array basis must have shape ({d}, 3), not {b.shape}")
    return b


def _channel_range(p: np.ndarray) -> np.ndarray:
    """Return the 5th and 95th percentile of each of the three projections ``p`` (2, 3)."""
    return np.percentile(p.astype(np.float64), PERCENTILES, axis=0)


def _section_rgb(p: np.ndarray, rng: np.ndarray, stretch: float) -> np.ndarray:
    """Map projections ``p`` to RGB by stretching each channel's range ``rng`` (low, high), widened by ``stretch``,
    onto [0, 1]."""
    mid, width = rng.mean(0), np.maximum(rng[1] - rng[0], 1e-6) * stretch
    return np.clip(0.5 + (p - mid) / width, 0.0, 1.0)


def _model_basis(obj: Any) -> dict[str, np.ndarray] | None:
    """Return the color map stored with a Field or a query result."""
    if hasattr(obj, "color_map"):
        return obj.color_map
    info = obj.uns.get("laminar", {})
    return {k: np.asarray(info[f"color_{k}"]) for k in ("basis", "center", "scale")} if "color_basis" in info else None


def _paint(adata: Any, color: str | None, basis: np.ndarray | str, stretch: float, vmin: float | None = None,
           vmax: float | None = None, cmap: Any = None) -> tuple[np.ndarray, Any]:
    """Return RGB (n, 3) for every unit and its key: None for embedding colors, (names, colors) for the categories
    of an ``obs`` column, or the matplotlib mappable for a numeric one."""
    if color is None:
        return colors(adata.obsm["X_laminar"], basis, _model_basis(adata), stretch), None
    if color not in adata.obs:
        raise KeyError(f"color={color!r} is not a column of obs; columns: {list(adata.obs.columns)}")
    col = adata.obs[color]
    if col.dtype.kind in "biuf":
        return _numeric(col.to_numpy(float), vmin, vmax, cmap)
    cats = col.astype("category")
    names = [str(c) for c in cats.cat.categories]
    shades = _category_colors(adata, color, len(names))
    codes = cats.cat.codes.to_numpy()
    missing = codes < 0
    if missing.any():
        names, shades = names + ["missing"], np.vstack([shades, MISSING])
    return np.where(missing[:, None], MISSING, shades[np.maximum(codes, 0)]), (names, shades)


def _category_colors(adata: Any, column: str, n: int) -> np.ndarray:
    """Return colors for the ``n`` categories of an ``obs`` column. Uses scanpy's ``uns["<column>_colors"]`` when it
    has one color per category; otherwise this module's palette, which is then stored there, so scanpy and Laminar
    plots of the same column show each category in the same color."""
    from matplotlib.colors import to_hex, to_rgb
    key = f"{column}_colors"
    stored = adata.uns.get(key)
    if stored is not None and len(stored) == n:
        return np.array([to_rgb(c) for c in stored], dtype=float).reshape(-1, 3)
    shades = _palette(n)
    adata.uns[key] = [to_hex(c) for c in shades]
    return shades


def _palette(n: int) -> np.ndarray:
    """Return ``n`` distinct colors without grays (51 in total; beyond that colors repeat, with a warning)."""
    import matplotlib
    cols = []
    for name in CATEGORIES:
        cmap = matplotlib.colormaps[name]
        cols += [cmap(i)[:3] for i in range(cmap.N) if max(cmap(i)[:3]) - min(cmap(i)[:3]) > 0.15]
    if n > len(cols):
        warnings.warn(f"{n} categories but {len(cols)} distinct colors: colors repeat after the {len(cols)}th",
                      stacklevel=4)
    return np.array([cols[i % len(cols)] for i in range(n)]).reshape(-1, 3)


def _numeric(values: np.ndarray, vmin: float | None = None, vmax: float | None = None, cmap: Any = None
             ) -> tuple[np.ndarray, Any]:
    """Map numbers onto ``cmap`` (default NUMBERS) from ``vmin`` to ``vmax`` (default: their range). Returns RGB
    (n, 3) and the mappable for the color bar (missing values: MISSING)."""
    import matplotlib
    ok = np.isfinite(values)
    low = vmin if vmin is not None else (values[ok].min() if ok.any() else 0.0)
    high = vmax if vmax is not None else (values[ok].max() if ok.any() else 1.0)
    mappable = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(low, high), cmap or NUMBERS)
    rgb = mappable.to_rgba(values)[:, :3]
    rgb[~ok] = MISSING
    return rgb, mappable


def _key(ax: Any, key: Any, label: str | None, legend: bool = True) -> None:
    """Add the legend of a categorical coloring (a square chip per category) or the color bar of a numeric one."""
    if key is None or not legend:
        return
    if isinstance(key, tuple):
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor=c, edgecolor="none", label=n) for n, c in zip(*key)], title=label,
                  loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, borderaxespad=0.0,
                  handlelength=0.9, handleheight=0.9, handletextpad=0.5, labelspacing=0.35, columnspacing=1.2,
                  alignment="left", ncol=max(1, -(-len(key[0]) // LEGEND_ROWS)))
    else:
        bar = ax.figure.colorbar(key, ax=ax, label=label, shrink=0.6, aspect=24, pad=0.03)
        bar.outline.set_visible(False)


def _spacing(xy: np.ndarray) -> float:
    """Return the median nearest-neighbor distance (um) between units, computed on at most PCA_SAMPLE units."""
    from scipy.spatial import cKDTree
    if xy.shape[0] < 2:
        return 10.0
    sample = xy[:: _stride(xy.shape[0])]
    return float(np.median(cKDTree(xy).query(sample, k=2)[0][:, 1])) or 10.0


def _discs(ax: Any, xy: np.ndarray, rgb: np.ndarray, diameter: float) -> None:
    """Plot one disc of ``diameter`` um per unit at its position. The size is in micrometers, so it does not change
    with the figure size."""
    from matplotlib.collections import EllipseCollection
    d = np.full(xy.shape[0], diameter)
    ax.add_collection(EllipseCollection(d, d, np.zeros_like(d), units="xy", offsets=xy, offset_transform=ax.transData,
                                        facecolors=rgb, edgecolors="none", linewidths=0))
    if xy.shape[0]:
        (x0, y0), (x1, y1) = xy.min(0) - diameter, xy.max(0) + diameter
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)


def _bin_size(a: Any) -> float:
    """Return the width (um) of queried bins from ``uns["laminar"]``, or, when a concatenation dropped it, from the
    bin centers, which lie at (lattice + 0.5) times the width."""
    info = a.uns.get("laminar", {}) if hasattr(a, "uns") else {}
    if "bin_um" in info:
        return float(info["bin_um"])
    lattice, xy = np.asarray(a.obsm["lattice"], np.float64), np.asarray(a.obsm["spatial"], np.float64)
    return float(np.median(xy / (lattice + 0.5)))


def _marker_size(n: int) -> float:
    """Return a marker area that keeps the inked area of a scatter roughly constant: 20,000 / n points squared, at
    least 0.2."""
    return max(0.2, 2e4 / max(1, n))


def _unit(s: np.ndarray) -> np.ndarray:
    """Normalize float32 sums to unit vectors (zero where a sum is zero), in float64 for one block."""
    s = s.astype(np.float64)
    norm = np.linalg.norm(s, axis=1, keepdims=True)
    return np.where(norm > 0, s / np.maximum(norm, 1e-12), 0.0).astype(np.float32)


def _bin_colors(f: Any, k: int, color: str | None, basis: np.ndarray | str, stretch: float,
                vmin: float | None = None, vmax: float | None = None, cmap: Any = None
                ) -> tuple[np.ndarray, np.ndarray, Any]:
    """Return bin coordinates (m, 2), RGB (m, 3) and the key for a Field's bins coarsened by ``k``, computed from
    blocks of sums. No AnnData and no copy of all sums is made, so a whole section needs little memory beyond the
    Field."""
    table = f._bin_table(k)
    ij, n = table[0], table[1]
    keep = n > 0
    ij, n = ij[keep], n[keep]

    def blocks():
        r = 0
        for r0, r1, s in f._bin_blocks(k, table):
            sel = keep[r0:r1]
            if sel.any():
                yield r, s[sel]
                r += int(sel.sum())

    if color is not None:
        if color == "n_transcripts":
            values = n.astype(float)
        elif color == "coherence":
            values = np.zeros(n.shape[0])
            for r, s in blocks():
                values[r:r + s.shape[0]] = np.linalg.norm(s.astype(np.float64), axis=1) / n[r:r + s.shape[0]]
        else:
            raise ValueError(f"color={color!r}: a Field can be colored by 'n_transcripts' or 'coherence'; other "
                             f"columns are obs columns of queried units, so pass field.query(...) instead of the Field")
        rgb, key = _numeric(values, vmin, vmax, cmap)
        return ij, rgb.astype(np.float32), key
    rgb = np.zeros((n.shape[0], 3), np.float32)
    basis = _check_basis(basis)
    if isinstance(basis, str) and basis == "shared":
        if f.color_map is not None:
            basis = f.color_map
        else:
            _warn_no_map()
            basis = "section"
    if isinstance(basis, Mapping):
        for r, s in blocks():
            rgb[r:r + s.shape[0]] = _model_rgb(_unit(s), basis, stretch)
        return ij, rgb, None
    step = _stride(n.shape[0])
    sample = [np.zeros((0, f.d), np.float32)]
    if isinstance(basis, str):
        sample = [_unit(s)[(-r) % step::step].copy() for r, s in blocks()]      # copies: a view would keep its block
    b = _directions(np.concatenate(sample), basis, f.d)
    if isinstance(basis, str):
        rng = _channel_range(np.concatenate(sample) @ b)
    else:
        rng = _channel_range(np.concatenate([_unit(s)[(-r) % step::step] for r, s in blocks()]) @ b)
    for r, s in blocks():
        rgb[r:r + s.shape[0]] = _section_rgb(_unit(s) @ b, rng, stretch)
    return ij, rgb, None


def _draw_bins(ax: Any, ij: np.ndarray, rgb: np.ndarray, b: float) -> None:
    """Plot bins of ``b`` um with integer coordinates ``ij`` and colors ``rgb`` as an image."""
    low = ij.min(0)
    ij = ij - low
    img = np.zeros((ij[:, 1].max() + 1, ij[:, 0].max() + 1, 4), np.float32)    # transparent where nothing was read
    img[ij[:, 1], ij[:, 0], :3] = rgb
    img[ij[:, 1], ij[:, 0], 3] = 1.0
    ax.imshow(img, origin="lower", interpolation="nearest",
              extent=(low[0] * b, (low[0] + img.shape[1]) * b, low[1] * b, (low[1] + img.shape[0]) * b))


def field(obj: Any, bins: float | None = None, color: str | None = None, basis: np.ndarray | str | None = None,
          ax: Any = None, size: float | None = None, stretch: float = 1.0, axes: bool = False,
          scale_bar: bool | float = True, vmin: float | None = None, vmax: float | None = None, cmap: Any = None,
          legend: bool = True, window: Any = None) -> Any:
    """Plot a section colored by its regional embeddings or by an ``obs`` column; plot a list of sections side by
    side.

    A Field is plotted as an image of bins (``bins`` um, a multiple of the field's bin size, which is the default),
    computed directly from its regional states in blocks. No AnnData is built, so a whole section needs little
    memory beyond the Field itself. For a Field, ``color`` is None (regional embeddings), ``"n_transcripts"`` or
    ``"coherence"`` (the directional coherence). When ``bins`` is not a multiple of the field's bin size, the image
    is computed by querying the per-transcript vectors.
    Queried units (AnnData) are plotted as an image when they are bins, and otherwise as one disc per unit at its
    centroid, ``size`` um across (default: 0.9 times the median distance between neighboring units, so cells look
    like cells at any figure size), colored as in ``umap`` and ``sphere``.

    ``basis`` is ``"section"`` (PCA to RGB, the default for one section), ``"shared"`` (the map distributed
    with the weights, the default for a list of sections, so colors agree between them) or an array of directions;
    see the module docstring. A list gives one panel per section, and ``ax`` is then a list of axes or None.

    The plot shows only the tissue: no axes (``axes=True`` restores the coordinates), a hairline frame around the
    extent, equal aspect, transparent bins where there are no transcripts (so the axes or figure background shows
    through) and a scale bar (``scale_bar=False`` removes it, and a number sets its length in um). The bar length is
    the largest of 1, 2 or 5 times a power of ten that does not exceed a fifth of the section's width. The bar is
    white on a dark background and black on a light one, with a thin outline in the background color so it stays
    legible over the tissue. Use ``ax.set_facecolor`` for dark axes. ``vmin``, ``vmax`` and ``cmap`` set the color
    scale of a numeric ``color``, and ``legend=False`` omits its legend or color bar. ``window=(x0, y0, x1, y1)`` in um
    shows only that rectangle, with the colors computed for the whole input. Figures created here are registered with
    pyplot; close them with ``matplotlib.pyplot.close(ax.figure)`` when you only need the file.

    Example:
        >>> import laminar
        >>> ax = laminar.pl.field(field, bins=16)  # doctest: +SKIP
        >>> ax = laminar.pl.field(field.query(by="cell_id"), color="n_transcripts")  # doctest: +SKIP
        >>> axes = laminar.pl.field([field, field])  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    if isinstance(obj, (list, tuple)):
        if ax is None:
            _, ax = plt.subplots(1, len(obj), figsize=(6 * len(obj), 6), squeeze=False)
            ax = ax[0]
        if len(ax) != len(obj):
            raise ValueError(f"{len(obj)} sections but {len(ax)} axes")
        return [field(o, bins, color, SEVERAL_BASIS if basis is None else basis, a, size, stretch, axes, scale_bar,
                      vmin, vmax, cmap, legend, window) for o, a in zip(obj, ax)]
    basis = DEFAULT_BASIS if basis is None else basis
    if ax is None:
        _, ax = plt.subplots(figsize=SIZE)
    if hasattr(obj, "query"):
        b = float(bins or obj.lattice_um)
        k = b / obj.lattice_um
        if abs(k - round(k)) < 1e-9 and round(k) >= 1:
            ij, rgb, key = _bin_colors(obj, int(round(k)), color, basis, stretch, vmin, vmax, cmap)
            _draw_bins(ax, ij, rgb, b)
            _key(ax, key, color, legend)
            return _finish(_window(ax, window), axes, scale_bar)
        if color is not None:
            raise ValueError(f"color={color!r} with bins={b:g}, which is not a multiple of the field's bin size: pass "
                             f"field.query(bins=...) with the units' obs column instead of the Field")
        a = obj.query(bins=b)
    elif bins is not None:
        raise ValueError("bins= applies to a Field; these units are already queried")
    else:
        a = obj
    rgb, key = _paint(a, color, basis, stretch, vmin, vmax, cmap)
    if "lattice" in a.obsm:
        _draw_bins(ax, np.asarray(a.obsm["lattice"]), rgb, _bin_size(a))
    else:
        xy = np.asarray(a.obsm["spatial"], np.float64)
        _discs(ax, xy, rgb, float(size) if size else DISC_FILL * _spacing(xy))
    _key(ax, key, color, legend)
    return _finish(_window(ax, window), axes, scale_bar)


def _window(ax: Any, window: Any) -> Any:
    """Limit the axes to the rectangle ``window`` (x0, y0, x1, y1) in um, if one is given."""
    if window is not None:
        x0, y0, x1, y1 = (float(v) for v in window)
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"window is (x0, y0, x1, y1) in um with x1 > x0 and y1 > y0, not {window!r}")
        _frame_extent(ax, (x0, y0, x1, y1))
    return ax


def _ground(ax: Any) -> tuple[tuple, bool]:
    """Return the background color of the axes (or of the figure where the axes are transparent) and whether it is
    dark."""
    face = ax.get_facecolor() if ax.patch.get_alpha() != 0 else ax.figure.get_facecolor()
    return face, float(np.dot(face[:3], (0.299, 0.587, 0.114))) < 0.5


def _extent(f: Any, window: Any) -> tuple[float, float, float, float]:
    """Return the plotted rectangle (x0, y0, x1, y1) in um: ``window``, or the extent of the field's transcripts."""
    if window is None:
        return float(f.x.min()), float(f.y.min()), float(f.x.max()), float(f.y.max())
    x0, y0, x1, y1 = (float(v) for v in window)
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"window is (x0, y0, x1, y1) in um with x1 > x0 and y1 > y0, not {window!r}")
    return x0, y0, x1, y1


def _in_extent(f: Any, w: tuple[float, float, float, float], pad: float = 0.0) -> np.ndarray:
    """Return a mask of the transcripts inside the rectangle ``w`` widened by ``pad`` um."""
    return (f.x >= w[0] - pad) & (f.x < w[2] + pad) & (f.y >= w[1] - pad) & (f.y < w[3] + pad)


def _cell_rows(f: Any, units: Any) -> tuple[Any, np.ndarray]:
    """Return the queried cells of ``f`` (``units``, or all its cells) and, for every cell of ``f``, its row in
    ``units`` (-1 for a cell that is not in ``units``)."""
    if f.cell_ids is None:
        raise ValueError("this field has no cells: plot it with laminar.pl.field, or pass units queried with bins=")
    if units is None:
        units = f.query(by="cell_id")
    if "lattice" in units.obsm:
        raise ValueError("units are bins: laminar.pl.cells plots cells, queried with field.query(by='cell_id')")
    names = np.asarray(units.obs_names).astype(str)
    if names.size == 0:
        return units, np.full(len(f.cell_ids), -1, np.int64)
    order = np.argsort(names)
    pos = np.clip(np.searchsorted(names[order], f.cell_ids), 0, names.size - 1)
    return units, np.where(names[order][pos] == f.cell_ids, order[pos], -1).astype(np.int64)


def _bin_rows(f: Any, units: Any, sel: np.ndarray) -> np.ndarray:
    """Return, for every transcript in ``sel``, its row in ``units`` (bins queried from ``f``); -1 outside them."""
    b = _bin_size(units)
    lat = np.asarray(units.obsm["lattice"], np.int64)
    ix, iy = np.floor(f.x[sel] / b).astype(np.int64), np.floor(f.y[sel] / b).astype(np.int64)
    if lat.shape[0] == 0 or sel.size == 0:
        return np.full(sel.size, -1, np.int64)
    low = min(int(lat.min()), int(ix.min()), int(iy.min()))
    span = max(int(lat.max()), int(ix.max()), int(iy.max())) - low + 1
    keys = (lat[:, 0] - low) * span + (lat[:, 1] - low)
    want = (ix - low) * span + (iy - low)
    order = np.argsort(keys)
    pos = np.clip(np.searchsorted(keys[order], want), 0, keys.size - 1)
    return np.where(keys[order][pos] == want, order[pos], -1)


def _round(polygon: np.ndarray, times: int = 2) -> np.ndarray:
    """Round a polygon by cutting its corners ``times`` times (a quarter of each edge at either end). The result
    lies inside the original polygon."""
    for _ in range(times):
        nxt = np.roll(polygon, -1, axis=0)
        polygon = np.stack([0.75 * polygon + 0.25 * nxt, 0.25 * polygon + 0.75 * nxt], 1).reshape(-1, 2)
    return polygon


def _hulls(f: Any, w: tuple[float, float, float, float]) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the outline of every cell with a transcript near the rectangle ``w``, and the cell of each outline.
    An outline is the convex hull of the cell's transcripts with rounded corners. For cells with ``TRIM_FROM`` or
    more transcripts, the ``TRIM`` fraction farthest from the center is excluded, so a few stray transcripts do not
    stretch the outline over neighboring cells. Cells with fewer than three transcripts, or with all transcripts on
    one line, have no outline."""
    from scipy.spatial import ConvexHull
    near = f.cell_index[_in_extent(f, w, pad=50.0)]
    keep = np.zeros(len(f.cell_ids), bool)
    keep[near[near >= 0]] = True
    sel = np.flatnonzero((f.cell_index >= 0) & keep[np.maximum(f.cell_index, 0)])
    sel = sel[np.argsort(f.cell_index[sel], kind="stable")]
    cell = f.cell_index[sel]
    starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]]) if cell.size else np.zeros(0, np.int64)
    ends = np.r_[starts[1:], cell.size]
    polygons, owner = [], []
    for a, b in zip(starts, ends):
        if b - a < 3:
            continue
        pts = np.column_stack([f.x[sel[a:b]], f.y[sel[a:b]]]).astype(np.float64)
        if b - a >= TRIM_FROM:
            far = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
            pts = pts[far <= np.quantile(far, 1.0 - TRIM)]
        try:
            polygons.append(_round(pts[ConvexHull(pts).vertices]))
        except (RuntimeError, ValueError):       # all on one line, or repeated points
            continue
        owner.append(cell[a])
    return polygons, np.asarray(owner, np.int64)


def _page_spacing(ax: Any, w: tuple[float, float, float, float], n: int) -> float:
    """Return the distance (in points) between ``n`` units spread evenly over the rectangle ``w`` plotted in
    ``ax``."""
    fig = ax.figure
    box = ax.get_position()
    scale = min(box.width * fig.get_figwidth() / (w[2] - w[0]), box.height * fig.get_figheight() / (w[3] - w[1])) * 72
    return float(np.sqrt((w[2] - w[0]) * (w[3] - w[1]) / max(n, 1)) * scale)


def _point_size(ax: Any, w: tuple[float, float, float, float], n: int) -> float:
    """Return the marker area (points squared) at which ``n`` points spread over the rectangle ``w`` just touch."""
    return float(np.clip(_page_spacing(ax, w, n) ** 2, 0.02, 30.0))


def _frame_extent(ax: Any, w: tuple[float, float, float, float]) -> None:
    ax.set_xlim(w[0], w[2])
    ax.set_ylim(w[1], w[3])


def cells(f: Any, units: Any = None, color: str | None = None, basis: np.ndarray | str | None = None, ax: Any = None,
          stretch: float = 1.0, window: Any = None, axes: bool = False, scale_bar: bool | float = True,
          vmin: float | None = None, vmax: float | None = None, cmap: Any = None, legend: bool = True) -> Any:
    """Plot every cell of a Field as its outline, the convex hull of its transcripts, filled with its color.

    A cell is colored by its regional embedding (``color=None``, ``basis`` as in :func:`field`) or by a column of
    ``units``, the cells queried from this field with ``field.query(by="cell_id")`` or a subset of them. Without
    ``units`` the cells are queried here. Cells not in ``units`` are shown in dim gray. ``window=(x0, y0, x1, y1)`` in
    um restricts the plot to that rectangle, with its own scale bar; for a whole section with many cells, a window
    is faster. Outlines are computed from the transcripts, so no segmentation file is needed. An outline is the
    convex hull of the cell's transcripts with rounded corners, excluding the few transcripts farthest from the
    cell's center (``TRIM``). Cells with fewer than three transcripts have no outline and are not shown. Cell edges
    are a darker shade of the cell color on a light background (``EDGE``) and the background color on a dark one.
    Cells less than ``CRISP`` points apart on the page are rendered without antialiasing, which keeps their edges
    sharp and the image small. The other arguments are as in :func:`field`.

    Example:
        >>> import laminar
        >>> ax = laminar.pl.cells(field)  # doctest: +SKIP
        >>> ax = laminar.pl.cells(field, cells, color="n_transcripts", window=(0, 0, 100, 100))  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    basis = DEFAULT_BASIS if basis is None else basis
    units, row = _cell_rows(f, units)
    rgb, key = _paint(units, color, basis, stretch, vmin, vmax, cmap)
    if ax is None:
        _, ax = plt.subplots(figsize=SIZE)
    w = _extent(f, window)
    polygons, owner = _hulls(f, w)
    face, dark = _ground(ax)
    r = row[owner]
    fill = np.where((r >= 0)[:, None], rgb[np.maximum(r, 0)] if rgb.shape[0] else 0.0, OTHER[dark])
    edges = [face[:3]] if dark or not len(polygons) else np.clip(np.asarray(fill, np.float64)[:, :3] * EDGE, 0.0, 1.0)
    ax.add_collection(PolyCollection(polygons, facecolors=fill, edgecolors=edges, linewidths=0.35,
                                     antialiased=_page_spacing(ax, w, len(polygons)) >= CRISP))
    _frame_extent(ax, w)
    _key(ax, key, color, legend)
    return _finish(ax, axes, scale_bar)


def _disc_sums(f: Any, rows: np.ndarray, radius: float) -> np.ndarray:
    """Return, for each transcript in ``rows``, the float32 sum of the vectors of transcripts within ``radius`` um."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    v = f._read_vectors()
    x, y = f.x[rows], f.y[rows]
    near = np.flatnonzero(_in_extent(f, (float(x.min()), float(y.min()), float(x.max()), float(y.max())), pad=radius)
                          & f.encoded)
    pairs = cKDTree(np.column_stack([x, y])).query_ball_tree(cKDTree(np.column_stack([f.x[near], f.y[near]])), radius)
    sizes = np.fromiter((len(q) for q in pairs), np.int64, len(pairs))
    members = csr_matrix((np.ones(int(sizes.sum()), np.float32), np.fromiter((j for q in pairs for j in q), np.int64,
                          int(sizes.sum())), np.r_[0, np.cumsum(sizes)]), shape=(rows.size, near.size))
    return members @ np.asarray(v[near], np.float32)


def _vector_colors(f: Any, sel: np.ndarray, radius: float | None, basis: Any, stretch: float) -> np.ndarray:
    """Return RGB for the transcripts ``sel`` from the per-transcript vectors: each transcript's own vector, or the
    regional embedding of the disc of ``radius`` um around it. Vectors are read tile by tile, so a whole section
    needs little memory."""
    v = f._read_vectors()

    def unit(rows: np.ndarray) -> np.ndarray:
        return _unit(np.asarray(v[rows], np.float32) if radius is None else _disc_sums(f, rows, radius))

    tile = np.floor(f.x[sel] / TILE).astype(np.int64) * 1_000_003 + np.floor(f.y[sel] / TILE).astype(np.int64)
    order = np.argsort(tile, kind="stable")
    cuts = np.flatnonzero(np.r_[True, tile[order][1:] != tile[order][:-1], True])
    basis = _check_basis(basis)
    if isinstance(basis, str) and basis == "shared":
        if f.color_map is None:
            _warn_no_map()
        basis = f.color_map if f.color_map is not None else "section"
    if not isinstance(basis, Mapping):          # fitted on at most PCA_SAMPLE of the transcripts drawn
        sample = np.sort(sel[:: _stride(sel.size)])
        fit = np.concatenate([unit(sample[a:a + VECTOR_ROWS]) for a in range(0, sample.size, VECTOR_ROWS)])
        basis = fit_colors(fit, basis)
    rgb = np.zeros((sel.size, 3), np.float32)
    for a, b in zip(cuts[:-1], cuts[1:]):
        part = order[a:b]
        for c in range(0, part.size, VECTOR_ROWS):
            rows = np.sort(part[c:c + VECTOR_ROWS])
            rgb[rows] = _model_rgb(unit(sel[rows]), basis, stretch)
    return rgb


def transcripts(f: Any, units: Any = None, color: str | None = None, basis: np.ndarray | str | None = None,
                ax: Any = None, size: float | None = None, stretch: float = 1.0, window: Any = None,
                outlines: bool = False, radius: float | None = None, axes: bool = False,
                scale_bar: bool | float = True, vmin: float | None = None, vmax: float | None = None, cmap: Any = None,
                legend: bool = True) -> Any:
    """Plot every transcript of a Field as a point.

    Without ``units``, a transcript is colored by its own embedding when the field stores per-transcript vectors
    (``embed(..., vectors=...)``), and otherwise by its bin in the field (``color`` is then None,
    ``"n_transcripts"`` or ``"coherence"``, as for a Field in :func:`field`). ``radius`` (um) colors a transcript by
    the regional embedding of the disc of that radius around it, computed from the per-transcript vectors.
    Neighboring transcripts share most of their disc, so the plot is smoother than with single vectors. With
    ``units`` queried from this field, by cell or with ``bins=``, a transcript takes the color of its cell or bin:
    the regional embedding (``color=None``) or a column of ``units``. Transcripts outside the units are shown in dim
    gray. ``outlines=True`` adds cell outlines (as in :func:`cells`). ``size`` is the marker area in points squared
    (default: points that just touch). Points smaller than ``SHARP`` are rendered without antialiasing, so a whole
    section shows at full color and the file stays small. ``window`` and the other arguments are as in
    :func:`cells`.

    Example:
        >>> import laminar
        >>> ax = laminar.pl.transcripts(field)  # doctest: +SKIP
        >>> ax = laminar.pl.transcripts(field, cells, outlines=True, window=(0, 0, 60, 60))  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    basis = DEFAULT_BASIS if basis is None else basis
    if ax is None:
        _, ax = plt.subplots(figsize=SIZE)
    w = _extent(f, window)
    sel = np.arange(f.n_transcripts) if window is None else np.flatnonzero(_in_extent(f, w))
    if radius is not None and (units is not None or color is not None or not f.has_vectors):
        raise ValueError("radius= colors every transcript by the disc around it: it needs the per-transcript vectors "
                         "(embed with vectors=...) and takes neither units nor color")
    if units is None and color is None and f.has_vectors:
        key, rows = None, np.where(f.encoded[sel], np.arange(sel.size), -1)
        rgb = np.zeros((sel.size, 3), np.float32)
        if (rows >= 0).any():
            rgb[rows >= 0] = _vector_colors(f, sel[rows >= 0], radius, basis, stretch)
    elif units is None:
        _, rgb, key = _bin_colors(f, 1, color, basis, stretch, vmin, vmax, cmap)
        kept = f._bin_table(1)[1] > 0
        rows = np.where(kept, np.cumsum(kept) - 1, -1)[f.bin_of[sel]]
    elif "lattice" in units.obsm:
        rgb, key = _paint(units, color, basis, stretch, vmin, vmax, cmap)
        rows = _bin_rows(f, units, sel)
    else:
        units, row = _cell_rows(f, units)
        rgb, key = _paint(units, color, basis, stretch, vmin, vmax, cmap)
        ci = f.cell_index[sel] if f.cell_index is not None else np.full(sel.size, -1)
        rows = np.where(ci >= 0, row[np.maximum(ci, 0)], -1)
    face, dark = _ground(ax)
    order = np.argsort(rows >= 0, kind="stable")               # the gray ones first, under the colored ones
    sel, rows = sel[order], rows[order]
    c = np.where((rows >= 0)[:, None], np.asarray(rgb)[np.maximum(rows, 0)] if len(rgb) else 0.0, OTHER[dark])
    _frame_extent(ax, w)
    ax.set_aspect("equal")
    s = size or _point_size(ax, w, sel.size)
    ax.scatter(f.x[sel], f.y[sel], s=s, c=c, linewidths=0, rasterized=True, antialiased=s >= SHARP)
    if outlines and f.cell_index is not None:
        polygons, _ = _hulls(f, w)
        ink = (0.96, 0.96, 0.96) if dark else (0.08, 0.08, 0.09)
        weight = float(np.clip(_page_spacing(ax, w, max(1, len(polygons))) / 40.0, 0.5, 1.3))   # heavier when closer
        ax.add_collection(PolyCollection(polygons, facecolors="none", edgecolors=[ink], linewidths=weight))
    _frame_extent(ax, w)
    _key(ax, key, color, legend)
    return _finish(ax, axes, scale_bar)


def _length(um: float) -> str:
    """Format a length for a figure label: micrometers below one millimeter, millimeters above."""
    return f"{um:.3g} \u00b5m" if um < 1000 else f"{um / 1000:.3g} mm"


def _zoom_unit(f: Any, ax: Any, w: tuple[float, float, float, float]) -> str:
    """Choose what a :func:`zoom` panel shows at the magnification of the rectangle ``w``: transcripts once they are
    at least ``POINTS`` points apart on the page, otherwise cells (bins for a field without cells, or when cells
    would be closer than ``POINTS``)."""
    inside = _in_extent(f, w)
    if _page_spacing(ax, w, int(inside.sum())) >= POINTS:
        return "transcripts"
    if f.cell_index is None:
        return "bins"
    n_cells = np.unique(f.cell_index[inside & (f.cell_index >= 0)]).size
    return "cells" if _page_spacing(ax, w, n_cells) >= POINTS else "bins"


def zoom(f: Any, windows: Any, units: Any = None, color: str | None = None, basis: Any = None, ax: Any = None,
         stretch: float = 1.0, draw: Any = None, radius: float | None = None, names: Any = None,
         vmin: float | None = None, vmax: float | None = None, cmap: Any = None) -> list:
    """Plot one location of a section at several magnifications, as a row of panels that each zoom into the
    previous one.

    ``windows`` lists the rectangles (x0, y0, x1, y1) in um from widest to narrowest; None means the whole field.
    Every panel except the last marks the next rectangle with a box, and every panel has its own scale bar. The
    title of each panel gives its width and what it shows, under the panel name if ``names`` provides one.

    The magnification determines what a panel shows: transcripts as points with cell outlines (:func:`transcripts`)
    once neighboring transcripts are at least ``POINTS`` points apart on the page, cells (:func:`cells`) while they
    are closer, and bins (:func:`field`) for a field without cells or when cells are closer than that. ``draw``
    overrides this per panel with ``"transcripts"``, ``"cells"`` or ``"bins"``.

    All panels share one color map. With ``color=None`` it is fitted once (:func:`fit_colors`) on ``units``, by
    default the field's cells (or its bins when it has no cells), and applied to cells, bins and transcripts alike.
    A transcript is colored by its own embedding when the field stores per-transcript vectors
    (``embed(..., vectors=...)``), or by the disc of ``radius`` um around it; without the vectors it takes the color
    of its cell or bin. When ``color`` names a column of ``units``, cells or bins are colored by that column and each
    transcript by its cell or bin. ``units`` are cells or bins queried from this field. ``ax`` is one axes per
    rectangle; without it, a new figure is created.

    Example:
        >>> import laminar
        >>> axes = laminar.pl.zoom(field, [None, (0, 0, 100, 100), (40, 40, 70, 70)])  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.patheffects import withStroke
    views = [_extent(f, w) for w in windows]
    if ax is None:
        _, ax = plt.subplots(1, len(views), figsize=(ZOOM_PANEL * len(views), ZOOM_PANEL + 0.5), layout="constrained")
    ax = list(np.atleast_1d(ax).ravel())
    draw = [None] * len(views) if draw is None else list(draw)
    names = [None] * len(views) if names is None else list(names)
    if not len(ax) == len(draw) == len(names) == len(views):
        raise ValueError(f"{len(views)} rectangles need the same number of axes, names and draw entries")
    if any(d not in (None, "transcripts", "cells", "bins") for d in draw):
        raise ValueError(f"draw entries must be None, 'transcripts', 'cells' or 'bins', not {draw}")
    if units is None:
        units = f.query(by="cell_id") if f.cell_ids is not None else f.query(bins=ZOOM_FIT * f.lattice_um)
    basis = _check_basis(DEFAULT_BASIS if basis is None else basis)
    if color is None and not isinstance(basis, Mapping) and not (isinstance(basis, str) and basis == "shared"):
        basis = fit_colors(units, basis)
    by_cell = "lattice" not in units.obsm
    if by_cell and (f.cell_ids is None or not (_cell_rows(f, units)[1] >= 0).any()):
        raise ValueError("zoom needs cells or bins as units: query them with field.query(by='cell_id') or with bins=")
    for i, (a, w) in enumerate(zip(ax, views)):
        what = draw[i] or _zoom_unit(f, a, w)
        if what == "cells" and not by_cell:
            what = "bins"
        label = what
        if what == "transcripts" and color is None and (f.has_vectors or not by_cell):
            transcripts(f, None, None, basis, a, None, stretch, w, f.cell_index is not None,
                        radius if f.has_vectors else None, legend=False)
        elif what == "transcripts":
            transcripts(f, units, color, basis, a, None, stretch, w, f.cell_index is not None, None, False, True,
                        vmin, vmax, cmap, False)
        elif what == "cells":
            cells(f, units, color, basis, a, stretch, w, False, True, vmin, vmax, cmap, False)
        elif by_cell or color is None:
            k = max(1, int(np.ceil(POINTS / max(_page_spacing(a, w, 1) / max(w[2] - w[0], w[3] - w[1])
                                                * f.lattice_um, 1e-9))))
            field(f, k * f.lattice_um, None if by_cell else color, basis, a, None, stretch, False, True, vmin, vmax,
                  cmap, False, w)
            label = f"{k * f.lattice_um:g} \u00b5m bins"
        else:
            field(units, None, color, basis, a, None, stretch, False, True, vmin, vmax, cmap, False, w)
            label = f"{_bin_size(units):g} \u00b5m bins"
        face, dark = _ground(a)
        ink = "#f4f4f5" if dark else "#141416"
        a.set_title(f"{_length(w[2] - w[0])}, {label}", fontsize=8.5, color="#b4b4bc" if dark else "#5c5c66")
        if names[i] is not None:
            a.annotate(str(names[i]), (0.5, 1.0), (0, 19), "axes fraction", "offset points", ha="center",
                       va="bottom", fontsize=10.5, fontweight="bold", color=ink)
        if i + 1 < len(views):
            n = views[i + 1]
            a.add_patch(Rectangle((n[0], n[1]), n[2] - n[0], n[3] - n[1], fill=False, edgecolor=ink, linewidth=1.1,
                                  gid="zoom", path_effects=[withStroke(linewidth=2.3, foreground=face[:3])]))
    return ax


def _bar_length(width: float) -> float:
    """Return the scale bar length: the largest of 1, 2 or 5 times a power of ten that is at most a fifth of
    ``width``."""
    top = width / 5.0
    power = 10.0 ** np.floor(np.log10(top))
    return float(max(m * power for m in (1.0, 2.0, 5.0) if m * power <= top))


def _finish(ax: Any, axes: bool = False, scale_bar: bool | float = True) -> Any:
    """Set equal aspect, then show micrometer axes, or hide the axes and add a scale bar."""
    ax.set_aspect("equal")
    if axes:
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
        return ax
    ax.set_axis_off()
    from matplotlib.patches import Rectangle
    from matplotlib.patheffects import withStroke
    face, dark = _ground(ax)
    ink = "white" if dark else "black"
    if not np.allclose(face[:3], ax.figure.get_facecolor()[:3]):   # axes that are turned off do not draw their own
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor=face[:3], edgecolor="none",  # background
                               zorder=-10, clip_on=False, gid="ground"))
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=0.6, clip_on=False,
                           edgecolor="#3a3a42" if dark else "#c8c8cc"))
    if scale_bar is not False:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        length = _bar_length(abs(x1 - x0)) if scale_bar is True else float(scale_bar)
        halo = [withStroke(linewidth=2.2, foreground=face[:3])]
        right, base = max(x0, x1) - 0.05 * abs(x1 - x0), min(y0, y1) + 0.05 * abs(y1 - y0)
        ax.plot([right - length, right], [base, base], color=ink, lw=2.2, solid_capstyle="butt", clip_on=False,
                path_effects=[withStroke(linewidth=3.6, foreground=face[:3])])
        ax.text(right - length / 2, base + 0.02 * abs(y1 - y0), f"{length:g} \u00b5m", color=ink, ha="center",
                va="bottom", fontsize=8.5, path_effects=halo)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
    return ax


def _umap(x: np.ndarray, sphere: bool, seed: int, n_neighbors: int) -> np.ndarray:
    """Compute UMAP coordinates of unit vectors: planar, or (latitude, longitude) with a haversine output metric."""
    try:
        import umap
    except ImportError as exc:
        raise ImportError(f"laminar.pl.umap and laminar.pl.sphere need umap-learn: {UMAP_HINT}") from exc
    kw = {"output_metric": "haversine"} if sphere else {}
    if "n_jobs" in inspect.signature(umap.UMAP.__init__).parameters:
        kw["n_jobs"] = 1      # a seeded UMAP runs on one thread; saying so avoids umap-learn's warning about threads
    return umap.UMAP(metric="cosine", n_neighbors=n_neighbors, random_state=seed, **kw).fit_transform(x)


def umap(adata: Any, color: str | None = None, basis: np.ndarray | str | None = None, ax: Any = None,
         seed: int = 0, n_neighbors: int = 15, stretch: float = 1.0, vmin: float | None = None,
         vmax: float | None = None, cmap: Any = None, legend: bool = True) -> Any:
    """Plot a UMAP (cosine distance) of the regional embeddings of queried units (``obsm["X_laminar"]``).

    Units are colored by their regional embedding or by an ``obs`` column. The UMAP is stored in
    ``adata.obsm["X_umap"]`` and reused by later calls. ``basis``, ``vmin``, ``vmax``, ``cmap`` and ``legend`` are as
    in :func:`field` (default basis: the section's own).

    Example:
        >>> import laminar
        >>> cells = field.query(by="cell_id")  # doctest: +SKIP
        >>> ax = laminar.pl.umap(cells)  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    basis = DEFAULT_BASIS if basis is None else basis
    if "X_umap" not in adata.obsm:
        adata.obsm["X_umap"] = _umap(adata.obsm["X_laminar"], False, seed, n_neighbors)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    rgb, key = _paint(adata, color, basis, stretch, vmin, vmax, cmap)
    e = adata.obsm["X_umap"]
    ax.scatter(e[:, 0], e[:, 1], c=rgb, s=_marker_size(e.shape[0]), linewidths=0)
    _key(ax, key, color, legend)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("UMAP 1", loc="left")
    ax.set_ylabel("UMAP 2", loc="bottom")
    return ax


def sphere(adata: Any, color: str | None = None, basis: np.ndarray | str | None = None, ax: Any = None,
           seed: int = 0, n_neighbors: int = 15, elev: float = 20.0, azim: float = 30.0, stretch: float = 1.0,
           vmin: float | None = None, vmax: float | None = None, cmap: Any = None, legend: bool = True) -> Any:
    """Plot the regional embeddings of queried units on a sphere.

    The coordinates are a UMAP with cosine distance and a haversine output metric, shown on a globe viewed from
    (``elev``, ``azim``) degrees. Units are colored by their regional embedding or by an ``obs`` column
    (``basis``, ``vmin``, ``vmax``, ``cmap`` and ``legend`` as in :func:`field`). The (latitude, longitude) pairs are
    stored in ``adata.obsm["X_sphere"]`` and reused by later calls.

    Example:
        >>> import laminar
        >>> cells = field.query(by="cell_id")  # doctest: +SKIP
        >>> ax = laminar.pl.sphere(cells)  # doctest: +SKIP
    """
    import matplotlib.pyplot as plt
    basis = DEFAULT_BASIS if basis is None else basis
    if "X_sphere" not in adata.obsm:
        adata.obsm["X_sphere"] = _umap(adata.obsm["X_laminar"], True, seed, n_neighbors)
    lat, lon = adata.obsm["X_sphere"][:, 0], adata.obsm["X_sphere"][:, 1]
    xyz = np.stack([np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)], 1)
    if ax is None:
        ax = plt.figure(figsize=(6, 6)).add_subplot(projection="3d")
    rgb, key = _paint(adata, color, basis, stretch, vmin, vmax, cmap)
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=rgb, s=_marker_size(xyz.shape[0]), linewidths=0)
    _key(ax, key, color, legend)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    return ax
