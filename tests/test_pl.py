import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")

import laminar  # noqa: E402
from laminar import Laminar  # noqa: E402
from laminar.pl import colors  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    """Every figure a test opens is closed after it."""
    yield
    plt.close("all")


def units(n: int, d: int = 32, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_model_map_gives_a_vector_one_color():
    rng = np.random.default_rng(1)
    cmap = {"basis": rng.normal(size=(32, 3)), "center": rng.normal(size=3) * 0.1, "scale": np.full(3, 0.3)}
    a, b = units(50), np.concatenate([units(1), 5.0 * units(200, seed=2)[:, ::-1]])
    assert np.array_equal(colors(a, "shared", cmap)[0], colors(b, "shared", cmap)[0])
    assert not np.allclose(colors(a, "section")[0], colors(b, "section")[0])
    assert not np.allclose(colors(a, cmap["basis"])[0], colors(b, cmap["basis"])[0])
    expected = np.clip(0.5 + 0.5 * (a @ cmap["basis"] - cmap["center"]) / (1.0 * cmap["scale"]), 0, 1)
    assert np.allclose(colors(a, "shared", cmap), expected, atol=1e-6)


def test_missing_map_and_wrong_basis_say_so():
    with pytest.warns(UserWarning, match="no color map"):
        assert colors(units(20), "shared").shape == (20, 3)
    with pytest.raises(ValueError, match="basis must be"):
        colors(units(20), "pca")
    with pytest.raises(ValueError, match="shape"):
        colors(units(20), np.zeros((5, 3)))


def test_views_color_bins_and_cells_alike(model_dir, section):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    field = model.embed(section, precision="float32", offsets=1, verbose=False)
    cells, bins = field.query(by="cell_id"), field.query(bins=16)
    for a in (cells, bins):
        assert np.array_equal(a.uns["laminar"]["color_basis"], model.color_map["basis"].astype(np.float32))
    image = laminar.pl.field(field, bins=16, basis="shared").get_images()[0].get_array()[..., :3]
    assert image.shape == (19, 19, 3)
    ij = bins.obsm["lattice"] - bins.obsm["lattice"].min(0)
    assert np.allclose(image[ij[:, 1], ij[:, 0]], colors(bins.obsm["X_laminar"], "shared", model.color_map), atol=1e-6)
    points = laminar.pl.field(cells, basis="shared").collections[0]
    want = colors(cells.obsm["X_laminar"], "shared", model.color_map)
    assert np.allclose(points.get_facecolors()[:, :3], want, atol=1e-6)


def test_one_color_argument_for_the_three_views(model_dir, section):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    field = model.embed(section, precision="float32", offsets=1, verbose=False)
    cells, bins = field.query(by="cell_id"), field.query(bins=32)
    cells.obs["side"] = np.where(cells.obsm["spatial"][:, 0] > 150, "right", "left")
    cells.obsm["X_umap"] = cells.obsm["spatial"].copy()
    cells.obsm["X_sphere"] = cells.obsm["spatial"] / 100.0
    for view in (laminar.pl.field, laminar.pl.umap, laminar.pl.sphere):
        ax = view(cells, color="side")
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["left", "right"]
        n_axes = len(view(cells, color="n_transcripts").figure.axes)
        assert n_axes == 2 and len(view(cells).figure.axes) == 1
    image = laminar.pl.field(bins, color="n_transcripts").get_images()[0].get_array()[..., :3]
    assert image.shape == (10, 10, 3)
    with pytest.raises(KeyError, match="not a column of obs"):
        laminar.pl.umap(cells, color="nope")
    with pytest.raises(ValueError, match="queried units"):
        laminar.pl.field(field, color="side")


def small_field(n=20000, extent=300.0, d=16, seed=0, color_map=True):
    from laminar import Field
    rng = np.random.default_rng(seed)
    f = Field(rng.uniform(0, extent, n).astype(np.float32), rng.uniform(0, extent, n).astype(np.float32), None, None,
              8.0, d)
    z = rng.standard_normal((n, d)).astype(np.float32) + np.arange(d, dtype=np.float32) * (f.x / extent)[:, None] * 0.2
    f._add(np.arange(n), z / np.linalg.norm(z, axis=1, keepdims=True))
    f._count()
    if color_map:
        f.color_map = {"basis": rng.normal(size=(d, 3)), "center": rng.normal(size=3) * 0.05, "scale": np.full(3, 0.3)}
    return f


def drawn(ax):
    return ax.get_images()[0].get_array()[..., :3]


@pytest.mark.parametrize("basis", ["shared", "section", "array"])
@pytest.mark.parametrize("bins", [8, 24])
def test_a_field_is_drawn_from_blocks_with_the_colors_of_its_query(basis, bins, monkeypatch):
    from laminar import field as field_module
    f = small_field()
    b = np.random.default_rng(3).normal(size=(16, 3)).astype(np.float32) if basis == "array" else basis
    a = f.query(bins=bins)
    ref = drawn(laminar.pl.field(a, basis=b))
    monkeypatch.setattr(field_module, "VECTOR_CHUNK", 400)       # many blocks
    got = drawn(laminar.pl.field(f, bins=bins, basis=b))
    assert got.shape == ref.shape and np.allclose(got, ref, atol=2e-4)


def test_pl_field_of_a_field_builds_no_anndata_and_holds_little(monkeypatch):
    import tracemalloc

    from laminar import Field
    from laminar import field as field_module
    f = small_field(n=60000, extent=2500.0, d=128)
    monkeypatch.setattr(Field, "query", lambda *a, **k: pytest.fail("pl.field called query"))
    monkeypatch.setattr(field_module, "_adata", lambda *a, **k: pytest.fail("pl.field built an AnnData"))
    monkeypatch.setattr("laminar.pl.PCA_SAMPLE", 2000)
    monkeypatch.setattr(field_module, "BLOCK_NUMBERS", 1 << 16)      # the working blocks are what is being measured
    laminar.pl.field(f)                                         # imports and the first figure are not what is measured
    tracemalloc.start()
    laminar.pl.field(f)
    laminar.pl.field(f, bins=16)
    laminar.pl.field(f, basis="section")                        # three passes over the blocks, a sample of units kept
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert f.bin_sum.nbytes > 10e6 and peak < 0.6 * f.bin_sum.nbytes


@pytest.mark.parametrize("color", ["n_transcripts", "coherence"])
def test_a_field_can_be_colored_by_counts_or_coherence(color):
    f = small_field()
    got = drawn(laminar.pl.field(f, bins=16, color=color))
    ref = drawn(laminar.pl.field(f.query(bins=16), color=color))
    assert np.allclose(got, ref, atol=1e-6)
    ax = laminar.pl.field(f, color=color)
    assert len(ax.figure.axes) == 2
    with pytest.raises(ValueError, match="queried units"):
        laminar.pl.field(f, color="type")


@pytest.mark.parametrize("n_categories, columns", [(6, 1), (20, 1), (45, 3)])
def test_the_legend_matches_the_colors_of_the_points(n_categories, columns):
    import anndata as ad
    import pandas as pd
    from matplotlib.colors import to_rgb
    n = 3 * n_categories * 4
    names = [f"type{i % n_categories:02d}" for i in range(n)]
    obs = pd.DataFrame({"type": pd.Categorical(names)}, index=[f"c{i}" for i in range(n)])
    a = ad.AnnData(X=np.zeros((n, 0), np.float32), obs=obs)
    a.obsm["X_laminar"] = units(n, 8)
    a.obsm["X_umap"] = np.random.default_rng(0).normal(size=(n, 2)).astype(np.float32)
    ax = laminar.pl.umap(a, color="type")
    legend = ax.get_legend()
    shown = {t.get_text(): to_rgb(h.get_facecolor()) for t, h in zip(legend.get_texts(), legend.legend_handles)}
    points = ax.collections[0].get_facecolors()[:, :3]
    assert len(shown) == n_categories and legend._ncols == columns
    for name, rgb in shown.items():
        assert np.allclose(points[np.array(names) == name], rgb, atol=1e-6)
    if n_categories <= 20:
        assert len({tuple(np.round(c, 4)) for c in shown.values()}) == n_categories


def test_color_none_is_the_shared_map_in_all_three_views():
    f = small_field()
    cells = f.query(bins=24)
    cells.obsm["X_umap"] = cells.obsm["spatial"].copy()
    cells.obsm["X_sphere"] = cells.obsm["spatial"] / 100.0
    want = colors(cells.obsm["X_laminar"], "shared", f.color_map)
    assert np.allclose(laminar.pl.umap(cells, basis="shared").collections[0].get_facecolors()[:, :3], want, atol=1e-6)
    assert np.allclose(laminar.pl.sphere(cells, basis="shared").collections[0]._facecolors[:, :3], want, atol=1e-6)
    ij = cells.obsm["lattice"] - cells.obsm["lattice"].min(0)
    assert np.allclose(drawn(laminar.pl.field(f, bins=24, basis="shared"))[ij[:, 1], ij[:, 0]], want, atol=1e-4)


def test_one_section_gets_its_own_basis_with_a_5_to_95_stretch_and_several_get_the_shared_map():
    f = small_field()
    a = f.query(bins=16)
    x = a.obsm["X_laminar"]
    default = laminar.pl.colors(x, laminar.pl.DEFAULT_BASIS)
    assert laminar.pl.DEFAULT_BASIS == "section" and laminar.pl.SEVERAL_BASIS == "shared"
    for c in range(3):                       # 5 % of the units at or below 0, 5 % at or above 1, the middle spread out
        assert 0.03 < (default[:, c] <= 0).mean() < 0.12 and 0.03 < (default[:, c] >= 1).mean() < 0.12
    assert np.allclose(drawn(laminar.pl.field(f, bins=16))[(a.obsm["lattice"] - a.obsm["lattice"].min(0))[:, 1],
                                                           (a.obsm["lattice"] - a.obsm["lattice"].min(0))[:, 0]],
                       default, atol=2e-4)
    two = laminar.pl.field([f, f], bins=16)
    shared = colors(x, "shared", f.color_map)
    ij = a.obsm["lattice"] - a.obsm["lattice"].min(0)
    assert len(two) == 2 and np.allclose(drawn(two[1])[ij[:, 1], ij[:, 0]], shared, atol=1e-4)
    assert np.allclose(colors(x, "model", f.color_map), shared)           # the earlier name still works
    wide = laminar.pl.colors(x, "section", stretch=2.0)
    assert np.abs(wide - 0.5).mean() < np.abs(default - 0.5).mean()
    with pytest.raises(ValueError, match="one panel|axes"):
        laminar.pl.field([f, f], ax=[plt_axes()])


def plt_axes():
    import matplotlib.pyplot as plt
    return plt.subplots()[1]


def test_more_than_20_categories_have_distinct_colors_and_missing_is_its_own_gray():
    import anndata as ad
    import pandas as pd
    from matplotlib.colors import to_rgb
    n, k = 600, 45
    names = [f"t{i % k:02d}" for i in range(n)]
    obs = pd.DataFrame({"type": pd.Categorical([None if i < 5 else v for i, v in enumerate(names)])},
                       index=[f"c{i}" for i in range(n)])
    a = ad.AnnData(X=np.zeros((n, 0), np.float32), obs=obs)
    a.obsm["X_laminar"] = units(n, 8)
    a.obsm["X_umap"] = np.random.default_rng(0).normal(size=(n, 2)).astype(np.float32)
    ax = laminar.pl.umap(a, color="type")
    legend = ax.get_legend()
    shown = [tuple(np.round(to_rgb(h.get_facecolor()), 4)) for h in legend.legend_handles]
    assert len(shown) == k + 1 and len(set(shown)) == k + 1 and legend.get_texts()[-1].get_text() == "missing"
    assert np.allclose(ax.collections[0].get_facecolors()[:5, :3], laminar.pl.MISSING)
    obs = pd.DataFrame({"type": pd.Categorical([f"t{i % 60}" for i in range(n)])}, index=obs.index)
    b = ad.AnnData(X=np.zeros((n, 0), np.float32), obs=obs)
    b.obsm["X_laminar"], b.obsm["X_umap"] = a.obsm["X_laminar"], a.obsm["X_umap"]
    with pytest.warns(UserWarning, match="60 categories but 51 distinct colors"):
        laminar.pl.umap(b, color="type")


def test_field_pl_and_regions_import_no_heavy_library():
    """Loaded from their files (the package's __init__ belongs to another module), they import numpy only."""
    import subprocess
    import sys
    from pathlib import Path
    folder = Path(laminar.__file__).parent
    code = ("import importlib.util, sys, time\n"
            "t = time.perf_counter()\n"
            f"for n in ('field', 'pl', 'regions'):\n"
            f"    spec = importlib.util.spec_from_file_location(n, r'{folder}/' + n + '.py')\n"
            "    m = importlib.util.module_from_spec(spec); sys.modules[n] = m; spec.loader.exec_module(m)\n"
            "heavy = ('torch', 'matplotlib', 'anndata', 'scipy', 'geopandas', 'umap', 'pandas')\n"
            "print(sorted(h for h in heavy if h in sys.modules), round(time.perf_counter() - t, 3))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.startswith("[]"), out


def test_the_default_picture_has_no_axes_a_scale_bar_and_nothing_where_there_is_no_tissue():
    f = small_field(n=3000, extent=300.0)
    f2 = small_field(n=3000, extent=300.0, seed=1)
    ax = laminar.pl.field(f, bins=8)
    assert not ax.axison and ax.get_aspect() == 1.0 and ax.get_xlabel() == ""
    alpha = ax.get_images()[0].get_array()[..., 3]
    occupied = f.query(bins=8).obsm["lattice"]
    ij = occupied - occupied.min(0)
    assert alpha.min() == 0 and alpha.max() == 1 and alpha[ij[:, 1], ij[:, 0]].min() == 1
    assert alpha.sum() == len(occupied)
    assert [t.get_text() for t in ax.texts] == ["50 \u00b5m"]            # 300 um wide: a fifth is 60, the rule gives 50
    bar = ax.lines[0].get_xdata()
    assert np.isclose(bar[1] - bar[0], 50.0) and ax.lines[0].get_color() == "black"
    dark = plt.figure().add_subplot()
    dark.set_facecolor("#141416")
    laminar.pl.field(f, ax=dark)
    assert dark.lines[0].get_color() == "white" and dark.get_facecolor()[:3] == matplotlib.colors.to_rgb("#141416")
    # axes that are off draw no background of their own: a patch does, and the page's own background needs none
    ground = [p for p in dark.patches if p.get_gid() == "ground"]
    assert len(ground) == 1 and ground[0].get_facecolor()[:3] == matplotlib.colors.to_rgb("#141416")
    assert not [p for p in ax.patches if p.get_gid() == "ground"]
    assert len(laminar.pl.field(f2, scale_bar=False).texts) == 0 and laminar.pl.field(f2, axes=True).axison
    assert laminar.pl.field(f2, scale_bar=20).texts[0].get_text() == "20 \u00b5m"
    from laminar.pl import _bar_length
    assert [_bar_length(w) for w in (448, 1024, 100, 9, 5000)] == [50.0, 200.0, 20.0, 1.0, 1000.0]



def test_a_category_has_the_color_scanpy_keeps_for_it():
    """``pl.field`` reads ``uns["<column>_colors"]`` (where scanpy keeps the colors of a categorical column) when it
    holds one color per category, and writes its own palette there otherwise."""
    import anndata as ad
    from matplotlib.colors import to_hex, to_rgb

    rng = np.random.default_rng(0)
    a = ad.AnnData(X=np.zeros((60, 2), np.float32))
    a.obsm["X_laminar"] = units(60)
    a.obsm["spatial"] = rng.uniform(0, 200, (60, 2))
    a.obs["k"] = np.array([str(i % 4) for i in range(60)])
    a.obs["k"] = a.obs["k"].astype("category")

    ax = laminar.pl.field(a, color="k", scale_bar=False)
    stored = list(a.uns["k_colors"])
    assert len(stored) == 4 and len(set(stored)) == 4
    drawn = {to_hex(c[:3]) for c in ax.collections[0].get_facecolors()}
    assert drawn == set(stored)

    given = ["#ff0000", "#00ff00", "#0000ff", "#000000"]
    a.uns["k_colors"] = list(given)
    ax = laminar.pl.field(a, color="k", scale_bar=False)
    assert {to_hex(c[:3]) for c in ax.collections[0].get_facecolors()} == set(given)
    assert list(a.uns["k_colors"]) == given
    codes = a.obs["k"].cat.codes.to_numpy()
    faces = ax.collections[0].get_facecolors()[:, :3]
    assert np.allclose(faces, np.array([to_rgb(given[c]) for c in codes]), atol=1e-6)

    a.uns["k_colors"] = ["#ff0000"]                      # not one per category: replaced by the module's palette
    laminar.pl.field(a, color="k", scale_bar=False)
    assert len(a.uns["k_colors"]) == 4


def field_with_cells(n_cells=40, per_cell=30, d=16, seed=0):
    """A field of round cells of ``per_cell`` transcripts each, whose vectors drift along x."""
    from laminar import Field
    rng = np.random.default_rng(seed)
    centers = np.stack(np.meshgrid(np.arange(8) * 30.0 + 20, np.arange(5) * 30.0 + 20), -1).reshape(-1, 2)[:n_cells]
    xy = np.repeat(centers, per_cell, 0) + rng.uniform(-6, 6, (n_cells * per_cell, 2))
    cell = np.repeat(np.arange(n_cells), per_cell)
    f = Field(xy[:, 0], xy[:, 1], cell, np.array([f"cell{i:02d}" for i in range(n_cells)]), 8.0, d)
    z = rng.standard_normal((cell.size, d)).astype(np.float32) + np.arange(d, dtype=np.float32) * (xy[:, :1] / 100)
    f._add(np.arange(cell.size), (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32))
    f._count()
    return f


def test_cells_are_the_outlines_of_their_transcripts_filled_with_their_colors():
    from matplotlib.colors import to_rgb
    from matplotlib.path import Path as Outline
    f = field_with_cells()
    units = f.query(by="cell_id")
    ax = laminar.pl.cells(f, units)
    outlines = ax.collections[0]
    assert len(outlines.get_paths()) == units.n_obs
    want = colors(units.obsm["X_laminar"], "section")
    for path, face, xy, rgb in zip(outlines.get_paths(), outlines.get_facecolors(), units.obsm["spatial"], want):
        assert Outline(path.vertices).contains_point(xy) and np.allclose(face[:3], rgb, atol=1e-6)
    # on a light background the edge of a cell is a darker shade of its own color, on a dark one the background's color
    assert np.allclose(outlines.get_edgecolors()[:, :3], outlines.get_facecolors()[:, :3] * laminar.pl.EDGE, atol=1e-6)
    night = plt.figure(facecolor="#141416").add_subplot()
    night.set_facecolor("#141416")
    edges = laminar.pl.cells(f, units, ax=night).collections[0].get_edgecolors()[:, :3]
    assert np.allclose(edges, to_rgb("#141416"), atol=1e-6)
    units.obs["side"] = np.where(units.obsm["spatial"][:, 0] < 120, "left", "right")
    some = units[:10].copy()
    ax = laminar.pl.cells(f, some, color="side")
    faces = ax.collections[0].get_facecolors()[:, :3]
    shown = {t.get_text(): to_rgb(h.get_facecolor()) for t, h in zip(ax.get_legend().get_texts(),
                                                                       ax.get_legend().legend_handles)}
    assert np.allclose(faces[:10], [shown[s] for s in some.obs["side"]], atol=1e-6)
    assert np.allclose(faces[10:], laminar.pl.OTHER[False], atol=1e-6)      # not in the units: dim gray
    ax = laminar.pl.cells(f, window=(0, 0, 60, 60))
    assert ax.get_xlim() == (0.0, 60.0) and ax.get_ylim() == (0.0, 60.0)
    with pytest.raises(ValueError, match="units are bins"):
        laminar.pl.cells(f, f.query(bins=16))


def _antialiased(collection):
    """Whether a collection is drawn with antialiasing (``Collection.get_antialiased`` came with matplotlib 3.8)."""
    get = getattr(collection, "get_antialiased", None)
    return bool(np.any(get() if get is not None else collection._antialiaseds))


def test_many_small_cells_or_transcripts_are_drawn_sharp():
    import matplotlib.pyplot as plt
    f = field_with_cells()
    for size, sharp in [((1, 1), True), ((8, 8), False)]:
        _, ax = plt.subplots(figsize=size)
        assert _antialiased(laminar.pl.cells(f, ax=ax).collections[0]) != sharp
        _, ax = plt.subplots(figsize=size)
        points = laminar.pl.transcripts(f, ax=ax, window=None if sharp else (0, 0, 40, 40)).collections[0]
        assert _antialiased(points) != sharp
    plt.close("all")


def test_transcripts_take_the_color_of_their_cell_or_their_bin():
    f = field_with_cells()
    cells = f.query(by="cell_id")
    points = laminar.pl.transcripts(f, cells).collections[0]
    xy, rgb = points.get_offsets(), points.get_facecolors()[:, :3]
    assert xy.shape[0] == f.n_transcripts
    want = colors(cells.obsm["X_laminar"], "section")
    cell_of = {(round(float(x), 3), round(float(y), 3)): c for x, y, c in zip(f.x, f.y, f.cell_index)}
    got_cell = np.array([cell_of[(round(float(x), 3), round(float(y), 3))] for x, y in xy])
    assert np.allclose(rgb, want[got_cell], atol=1e-6)
    bins = f.query(bins=16)
    points = laminar.pl.transcripts(f, bins).collections[0]
    xy, rgb = np.asarray(points.get_offsets()), points.get_facecolors()[:, :3]
    lattice = {tuple(ij): r for r, ij in enumerate(bins.obsm["lattice"])}
    rows = np.array([lattice[(int(np.floor(x / 16)), int(np.floor(y / 16)))] for x, y in xy])
    assert np.allclose(rgb, colors(bins.obsm["X_laminar"], "section")[rows], atol=1e-6)
    image = drawn(laminar.pl.field(f))                       # no units: the color of the transcript's lattice bin
    points = laminar.pl.transcripts(f).collections[0]
    xy, rgb = np.asarray(points.get_offsets()), points.get_facecolors()[:, :3]
    low = np.floor(np.stack([f.x, f.y], 1) / 8).astype(int).min(0)
    ij = np.floor(xy / 8).astype(int) - low
    assert np.allclose(rgb, image[ij[:, 1], ij[:, 0]], atol=1e-4)
    ax = laminar.pl.transcripts(f, cells, window=(0, 0, 60, 60), outlines=True)
    shown = np.asarray(ax.collections[0].get_offsets())
    assert shown.shape[0] == int(((f.x < 60) & (f.y < 60)).sum()) and len(ax.collections) == 2


def field_with_vectors(tmp_path, **kw):
    """``field_with_cells`` with its per-transcript vectors kept in a file, as ``embed(..., vectors=...)`` leaves it."""
    from laminar import Field
    g = field_with_cells(**kw)
    rng = np.random.default_rng(1)
    z = rng.standard_normal((g.n_transcripts, g.d)).astype(np.float32)
    z += np.arange(g.d, dtype=np.float32) * (g.x[:, None] / 100)
    z = (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float16)
    path = tmp_path / "vectors.npy"
    np.save(path, z)
    f = Field(g.x, g.y, g.cell_index, g.cell_ids, g.lattice_um, g.d, path)
    f._add(np.arange(g.n_transcripts), z.astype(np.float32))
    f._count()
    return f, z.astype(np.float32)


def test_fit_colors_gives_one_rule_for_several_pictures():
    from laminar.pl import fit_colors
    f = field_with_cells()
    units = f.query(by="cell_id")
    rule = fit_colors(units)
    assert set(rule) == {"basis", "center", "scale"} and rule["basis"].shape == (f.d, 3)
    x = units.obsm["X_laminar"]
    assert np.allclose(colors(x, rule), colors(x, "section"), atol=1e-5)          # the same units: the same colors
    assert np.allclose(colors(x[:5], rule), colors(x, "section")[:5], atol=1e-5)  # a part keeps the colors of the whole
    assert np.allclose(colors(x, rule, stretch=2.0), colors(x, "section", stretch=2.0), atol=1e-5)
    part = laminar.pl.cells(f, units[:10], basis=rule).collections[0].get_facecolors()[:, :3]
    whole = laminar.pl.cells(f, units, basis=rule).collections[0].get_facecolors()[:, :3]
    other = laminar.pl.OTHER[False]
    assert all(any(np.allclose(c, w, atol=1e-6) for w in whole) for c in part if not np.allclose(c, other))
    with pytest.raises(ValueError, match="missing"):
        colors(x, {"basis": rule["basis"]})
    with pytest.raises(ValueError, match="section"):
        fit_colors(units, "shared")


def test_transcripts_take_their_own_color_when_the_field_keeps_vectors(tmp_path):
    from laminar.pl import fit_colors
    f, z = field_with_vectors(tmp_path)
    rule = fit_colors(f.query(by="cell_id"))
    points = laminar.pl.transcripts(f, basis=rule).collections[0]
    xy, rgb = np.asarray(points.get_offsets()), points.get_facecolors()[:, :3]
    row = {(round(float(x), 3), round(float(y), 3)): i for i, (x, y) in enumerate(zip(f.x, f.y))}
    order = np.array([row[(round(float(x), 3), round(float(y), 3))] for x, y in xy])
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    assert np.allclose(rgb, colors(unit, rule)[order], atol=2e-3)
    # the section's own colors are fitted on the transcripts drawn
    rgb = laminar.pl.transcripts(f).collections[0].get_facecolors()[:, :3]
    assert np.allclose(rgb, colors(unit, "section")[order], atol=2e-3)


def test_radius_colors_a_transcript_by_the_disc_around_it(tmp_path):
    from laminar.pl import fit_colors
    f, z = field_with_vectors(tmp_path)
    rule = fit_colors(f.query(by="cell_id"))
    window = (0.0, 0.0, 70.0, 70.0)
    points = laminar.pl.transcripts(f, basis=rule, radius=5.0, window=window).collections[0]
    xy, rgb = np.asarray(points.get_offsets()), points.get_facecolors()[:, :3]
    all_xy = np.column_stack([f.x, f.y]).astype(np.float64)
    sums = np.stack([z[np.linalg.norm(all_xy - q, axis=1) <= 5.0].sum(0) for q in xy])
    unit = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    assert np.allclose(rgb, colors(unit, rule), atol=2e-3)
    g = field_with_cells()
    with pytest.raises(ValueError, match="vectors"):
        laminar.pl.transcripts(g, radius=5.0)
    with pytest.raises(ValueError, match="units"):
        laminar.pl.transcripts(f, f.query(by="cell_id"), radius=5.0)


def test_zoom_draws_each_rectangle_inside_the_one_before(tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    f, _ = field_with_vectors(tmp_path)
    views = [None, (10.0, 10.0, 110.0, 110.0), (20.0, 20.0, 50.0, 50.0)]
    axes = laminar.pl.zoom(f, views, names=["window", "niche", "cells"])
    assert len(axes) == 3
    for ax, view, nxt in zip(axes, views, views[1:] + [None]):
        boxes = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_gid() == "zoom"]
        assert len(boxes) == (nxt is not None)
        if nxt is not None:
            assert np.allclose([*boxes[0].get_xy(), boxes[0].get_width(), boxes[0].get_height()],
                               [nxt[0], nxt[1], nxt[2] - nxt[0], nxt[3] - nxt[1]])
        if view is not None:
            assert np.allclose([*ax.get_xlim(), *ax.get_ylim()], [view[0], view[2], view[1], view[3]])
    drawn = [ax.get_title() for ax in axes]                    # few transcripts: points in every panel
    assert drawn == [f"{w} \u00b5m, transcripts" for w in (222, 100, 30)]
    dense = field_with_cells(per_cell=400)                     # many transcripts: cells until zoomed in
    drawn = [ax.get_title().split(", ")[1] for ax in laminar.pl.zoom(dense, [None, (20.0, 20.0, 50.0, 50.0)])]
    assert drawn == ["cells", "transcripts"]
    # what a panel draws can be named, and a column of the units colors cells and transcripts alike
    units = f.query(by="cell_id")
    units.obs["half"] = np.where(units.obsm["spatial"][:, 0] > 120, "right", "left")
    axes = laminar.pl.zoom(f, views[1:], units, color="half", draw=["bins", "transcripts"])
    assert axes[0].get_title() == "100 \u00b5m, 8 \u00b5m bins" and len(axes[0].images) == 1
    shades = {tuple(np.round(c, 4)) for c in axes[1].collections[0].get_facecolors()[:, :3]}
    assert len(shades) <= 3
    with pytest.raises(ValueError, match="draw"):
        laminar.pl.zoom(f, views, draw=["cells", "dots", "cells"])
    with pytest.raises(ValueError, match="the same number"):
        laminar.pl.zoom(f, views, names=["one"])
    plt.close("all")


def test_field_shows_a_window_in_the_colors_of_the_whole():
    import matplotlib.pyplot as plt
    f = field_with_cells()
    whole = laminar.pl.field(f, bins=16)
    part = laminar.pl.field(f, bins=16, window=(20.0, 20.0, 100.0, 80.0))
    assert np.allclose([*part.get_xlim(), *part.get_ylim()], [20, 100, 20, 80])
    assert np.allclose(whole.images[0].get_array(), part.images[0].get_array())
    with pytest.raises(ValueError, match="window"):
        laminar.pl.field(f, bins=16, window=(5, 5, 1, 1))
    plt.close("all")


def test_outlines_are_round_and_ignore_stray_transcripts():
    from laminar import Field
    from laminar.pl import _hulls
    rng = np.random.default_rng(0)
    xy = rng.uniform(-5, 5, (60, 2))
    xy[0] = (60.0, 0.0)                                   # one stray transcript far from its cell
    f = Field(xy[:, 0], xy[:, 1], np.zeros(60, np.int32), np.array(["a"]), 8.0, 4)
    polygons, owner = _hulls(f, (-10.0, -10.0, 70.0, 10.0))
    assert list(owner) == [0] and polygons[0][:, 0].max() < 6.0 and len(polygons[0]) >= 12

