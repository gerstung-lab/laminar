import json
import warnings

import numpy as np
import pytest

from laminar import Field, Laminar
from laminar import field as field_module
from laminar.inference import placements, subsets

from .conftest import CAP, synthetic_table


@pytest.fixture(scope="module")
def embedded(model_dir, section, tmp_path_factory):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    vec = tmp_path_factory.mktemp("vec") / "vectors.npy"
    return model, model.embed(section, precision="float32", offsets=1, vectors=vec, verbose=False), vec


def test_default_gives_every_transcript_a_vector(embedded, section):
    model, field, vec = embedded
    assert field.n_embedded == field.n_transcripts == 12000
    assert "12,000 transcripts, 12,000 embedded" in repr(field) and f"vectors: {vec}" in repr(field)
    v = np.load(vec).astype(np.float32)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=2e-3)
    seen = []
    again = model.embed(section, precision="float32", offsets=1, verbose=False,
                        progress=lambda share, name: seen.append(share))
    assert np.array_equal(field.bin_sum, again.bin_sum) and "not stored" in repr(again)
    assert seen == sorted(seen) and 0 < seen[0] < seen[-1] == 1.0


def test_one_pass_is_the_paper_protocol(embedded, section):
    model, full, _ = embedded
    one = model.embed(section, precision="float32", passes=1, verbose=False)
    assert 0 < one.n_embedded < one.n_transcripts and f"{one.n_embedded:,} embedded" in repr(one)
    again = model.embed(section, precision="float32", passes=1, verbose=False)
    assert np.array_equal(one.encoded, again.encoded) and np.array_equal(one.bin_sum, again.bin_sum)
    cells = one.query(by="cell_id")
    assert cells.obs["n_transcripts"].sum() == (one.encoded & (one.cell_index >= 0)).sum()
    assert one.query(bins=16).obs["n_transcripts"].sum() == one.n_embedded
    two = model.embed(section, precision="float32", passes=2, verbose=False)
    assert one.n_embedded < two.n_embedded == full.n_transcripts
    with pytest.raises(ValueError, match="passes"):
        model.embed(section, passes=0)


def test_subsets_of_a_dense_window():
    parts = subsets(250, 100, None, [1, 2])
    assert [len(p) for p in parts] == [83, 83, 84] and sorted(np.concatenate(parts).tolist()) == list(range(250))
    paper = subsets(250, 100, 1, [1, 2])
    assert np.array_equal(paper[0], np.sort(np.random.default_rng([1, 2]).choice(250, 100, replace=False)))
    assert [len(p) for p in subsets(250, 100, 2, [1, 2])] == [100, 100]
    assert subsets(100, 100, None, [1, 2]) == [None] and CAP < 2000


def test_regions_compose(embedded):
    _, field, vec = embedded
    v = np.load(vec).astype(np.float64)
    cells = field.query(by="cell_id")
    assert np.allclose(cells.obsm["sum"].sum(0), v[field.cell_index >= 0].sum(0), atol=0.05)
    b8, b16 = field.query(bins=8), field.query(bins=16)
    assert b8.obs["n_transcripts"].sum() == b16.obs["n_transcripts"].sum() == field.n_transcripts
    assert np.allclose(b8.obsm["sum"].sum(0), b16.obsm["sum"].sum(0), atol=1e-2)
    assert np.allclose(np.linalg.norm(cells.obsm["X_laminar"], axis=1), 1.0, atol=1e-5)
    assert ((cells.obs["coherence"] >= 0) & (cells.obs["coherence"] <= 1)).all()
    inside = np.floor(b16.obsm["spatial"] / 16).astype(int)
    assert np.array_equal(inside, b16.obsm["lattice"]) and b16.obs_names[0].startswith("bin_")
    b12 = field.query(bins=12)
    assert b12.obs["n_transcripts"].sum() == field.n_transcripts and b12.uns["laminar"]["exact"]


def test_polygons_and_discs(embedded):
    _, field, _ = embedded
    square = np.array([[0, 0], [150, 0], [150, 150], [0, 150]])
    halves = [np.array([[0, 0], [75, 0], [75, 150], [0, 150]]), np.array([[75, 0], [150, 0], [150, 150], [75, 150]])]
    whole, parts = field.query(polygons=[square]), field.query(polygons=halves)
    assert whole.obs["n_transcripts"].iloc[0] == parts.obs["n_transcripts"].sum()
    assert np.allclose(whole.obsm["sum"][0], parts.obsm["sum"].sum(0), atol=1e-2)
    ring = halves[0].tolist() + [halves[0][0].tolist()]
    geojson = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "left"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    left = field.query(polygons=geojson)
    assert left.obs_names[0] == "left" and left.obs["n_transcripts"].iloc[0] == parts.obs["n_transcripts"].iloc[0]
    with pytest.warns(UserWarning, match="1 of 2 regions"):
        discs = field.query(points=[[100.0, 100.0], [-500.0, -500.0]], radius=20)
    inside = np.hypot(field.x - 100.0, field.y - 100.0) < 20
    assert discs.obs["n_transcripts"].tolist() == [inside.sum()] and not np.isnan(discs.obsm["X_laminar"]).any()


def test_lattice_resolution_without_vectors(model_dir, section):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    field = model.embed(section, precision="float32", offsets=1, verbose=False)
    with pytest.warns(UserWarning, match="bin resolution"):
        field.query(points=[[100.0, 100.0]], radius=20)
    with pytest.raises(ValueError, match="multiple"):
        field.query(bins=12)
    with pytest.raises(ValueError, match="exactly one"):
        field.query()


def test_save_load(embedded, tmp_path):
    _, field, vec = embedded
    back = Field.load(field.save(vec.parent / "f.npz"))            # beside its vectors, where load looks for them
    a, b = back.query(by="cell_id"), field.query(by="cell_id")
    assert np.array_equal(a.obsm["sum"], b.obsm["sum"]) and repr(back) == repr(field)
    assert np.array_equal(a.uns["laminar"]["color_basis"], b.uns["laminar"]["color_basis"])


def test_offsets_average_the_placements(model_dir, monkeypatch):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    tx = model.read(synthetic_table(n=1500, extent=140.0, seed=3))

    def embed(offsets, **kw):
        return model.embed(tx, precision="float32", offsets=offsets, verbose=False, **kw)

    one, s16 = embed(1), embed(16)
    from laminar.model import OFFSETS
    assert np.array_equal(embed(OFFSETS).bin_sum, model.embed(tx, precision="float32", verbose=False).bin_sum)
    assert s16.n_embedded == one.n_embedded == 1500 and "mean of 16 placements" in repr(s16)
    assert not np.allclose(s16.bin_sum, one.bin_sum, atol=1e-3)
    cosets = []
    for r in range(4):
        monkeypatch.setattr("laminar.model.placements", lambda k, r=r: placements(16)[r::4])
        cosets.append(embed(4).bin_sum)
    monkeypatch.undo()
    assert np.allclose(s16.bin_sum, np.mean(cosets, axis=0), atol=2e-5)
    assert placements(4) == placements(16)[::4] and placements(1) == [(0.0, 0.0)]
    with pytest.raises(ValueError, match="offsets"):
        embed(3)


def test_offsets_with_one_pass_average_where_encoded(model_dir, section, tmp_path):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    field = model.embed(section, precision="float32", passes=1, offsets=4, vectors=tmp_path / "v.npy", verbose=False)
    norm = np.linalg.norm(np.load(tmp_path / "v.npy").astype(np.float32), axis=1)
    assert field.n_embedded > model.embed(section, precision="float32", passes=1, offsets=1, verbose=False).n_embedded
    assert (norm[field.encoded] > 0.2).all() and (norm <= 1.002).all() and (norm[~field.encoded] == 0).all()
    cells = field.query(by="cell_id")
    assert (np.linalg.norm(cells.obsm["sum"], axis=1) <= cells.obs["n_transcripts"] * 1.002).all()


@pytest.mark.parametrize("n", [1, 3, 9])
def test_tables_with_fewer_transcripts_than_neighbors(model_dir, n):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    field = model.embed(synthetic_table(n=n, extent=20.0), precision="float32", verbose=False)
    bins = field.query(bins=8)
    assert field.n_embedded == n and bins.obs["n_transcripts"].sum() == n and np.isfinite(bins.obsm["X_laminar"]).all()
    assert np.allclose(np.linalg.norm(bins.obsm["sum"].sum(0)), np.linalg.norm(field.bin_sum.sum(0)), atol=1e-4)


# ---- regions, without a model: a Field filled with random unit vectors --------------------------------------------

def make_field(n=6000, extent=200.0, d=8, vectors=None, seed=0, lattice=8.0, grid=None):
    """A Field of ``n`` transcripts (on a grid of ``grid`` um when given, so that edges hit them) and its vectors."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, extent, n), rng.uniform(0, extent, n)
    if grid:
        x, y = np.round(x / grid) * grid, np.round(y / grid) * grid
    z = rng.standard_normal((n, d)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    f = Field(x.astype(np.float32), y.astype(np.float32), None, None, lattice, d, vectors)
    f._add(np.arange(n), z)
    f._count()
    return f, z


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def inside_box(f, x0, y0, x1, y1, centers=False):
    """Half-open truth for a rectangle: transcripts (or lattice-bin centers) with x0 <= x < x1 and y0 <= y < y1."""
    if centers:
        x, y = (f.bin_ix + 0.5) * f.lattice_um, (f.bin_iy + 0.5) * f.lattice_um
    else:
        x, y = f.x.astype(np.float64), f.y.astype(np.float64)
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def feature(*polygons, name="f"):
    """A GeoJSON MultiPolygon feature; each polygon is a list of rings (outer first, then its holes)."""
    return {"type": "Feature", "properties": {"name": name},
            "geometry": {"type": "MultiPolygon", "coordinates": [[r.tolist() for r in p] for p in polygons]}}


NESTED = [[box(0, 0, 100, 100), box(10, 10, 90, 90)], [box(20, 20, 80, 80), box(30, 30, 70, 70)], [box(40, 40, 60, 60)]]


def nested_truth(f, centers=False):
    """Ring of the frame, its island, the island's island: the union of three polygons with their own holes."""
    a, b = (inside_box(f, *p, centers=centers) for p in ((0, 0, 100, 100), (10, 10, 90, 90)))
    c, d = (inside_box(f, *p, centers=centers) for p in ((20, 20, 80, 80), (30, 30, 70, 70)))
    return (a & ~b) | (c & ~d) | inside_box(f, 40, 40, 60, 60, centers=centers)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0), (2, 0, 1)])
@pytest.mark.parametrize("mode", ["vectors", "lattice"])
def test_multipolygon_islands_in_holes_in_any_order(tmp_path, order, mode):
    vec = tmp_path / "v.npy" if mode == "vectors" else None
    f, z = make_field(vectors=vec, grid=0.25)
    hole = [box(0, 0, 100, 100), box(10, 10, 90, 90)]
    centers = mode == "lattice"
    truth = nested_truth(f, centers)
    geo = {"type": "FeatureCollection", "features": [feature(*(NESTED[i] for i in order), name="m"),
                                                     feature(hole, name="frame")]}
    with warnings_ok(centers):
        a = f.query(polygons=geo)
    assert a.obs_names.tolist() == ["m", "frame"] and a.uns["laminar"]["exact"] == (mode == "vectors")
    expected = truth.sum() if mode == "vectors" else f.bin_n[truth].sum()
    assert a.obs["n_transcripts"].iloc[0] == expected
    stored = z.astype(np.float16)                       # the vector file holds float16
    want = (stored[truth] if mode == "vectors" else f.bin_sum[truth]).astype(np.float64).sum(0)
    assert np.allclose(a.obsm["sum"][0], want, atol=2e-3)
    frame = inside_box(f, 0, 0, 100, 100, centers) & ~inside_box(f, 10, 10, 90, 90, centers)
    assert a.obs["n_transcripts"].iloc[1] == (frame.sum() if mode == "vectors" else f.bin_n[frame].sum())


def warnings_ok(lattice):
    import contextlib
    if not lattice:
        return contextlib.nullcontext()
    return pytest.warns(UserWarning, match="bin resolution")


def test_multipolygon_from_shapely_matches_geojson(tmp_path):
    shapely = pytest.importorskip("shapely.geometry")
    f, _ = make_field(vectors=tmp_path / "v.npy", grid=0.25)
    polys = [shapely.Polygon(p[0], p[1:]) for p in NESTED]
    got = f.query(polygons=[shapely.MultiPolygon(polys[::-1]), polys[0]])
    geo = f.query(polygons=[feature(*NESTED[::-1], name="a"), feature(NESTED[0], name="b")])
    frame = (inside_box(f, 0, 0, 100, 100) & ~inside_box(f, 10, 10, 90, 90)).sum()
    assert got.obs["n_transcripts"].tolist() == geo.obs["n_transcripts"].tolist() == [nested_truth(f).sum(), frame]
    assert np.array_equal(got.obsm["sum"], geo.obsm["sum"])
    one = f.query(polygons=shapely.MultiPolygon(polys))     # a single geometry, not a list
    assert one.obs["n_transcripts"].iloc[0] == nested_truth(f).sum()


def test_overlapping_polygons_of_one_feature_are_united_not_added(tmp_path):
    f, _ = make_field(vectors=tmp_path / "v.npy")
    a = f.query(polygons=[feature([box(0, 0, 60, 60)], [box(30, 30, 90, 90)])])
    both = inside_box(f, 0, 0, 60, 60) | inside_box(f, 30, 30, 90, 90)
    assert a.obs["n_transcripts"].iloc[0] == both.sum()


@pytest.mark.parametrize("step", [100.0, 64.0, 50.0, 40.0])
def test_tiles_compose_exactly_at_lattice_resolution(step):
    f, _ = make_field(n=20000, extent=200.0)
    whole_box = box(0, 0, 200, 200)
    tiles = [box(i, j, i + step, j + step) for i in np.arange(0, 200, step) for j in np.arange(0, 200, step)]
    with pytest.warns(UserWarning, match="bin resolution"):
        parts = f.query(polygons=tiles)
    whole = f.query(polygons=[whole_box])
    assert parts.obs["n_transcripts"].sum() == whole.obs["n_transcripts"].iloc[0] == f.n_transcripts
    assert np.allclose(parts.obsm["sum"].astype(np.float64).sum(0), whole.obsm["sum"][0], atol=2e-3)


def test_tiles_compose_exactly_with_transcripts_on_the_edges(tmp_path):
    f, z = make_field(n=20000, vectors=tmp_path / "v.npy", grid=1.0)     # integer coordinates: edges hit them
    tiles = [box(i, j, i + 50, j + 50) for i in range(0, 200, 50) for j in range(0, 200, 50)]
    parts = f.query(polygons=tiles)
    assert parts.uns["laminar"]["exact"] and (f.x == 200).any()      # transcripts on the outer edge are outside
    inside = (f.x < 200) & (f.y < 200)
    assert parts.obs["n_transcripts"].sum() == inside.sum()
    stored = z.astype(np.float16).astype(np.float64)
    assert np.allclose(parts.obsm["sum"].astype(np.float64).sum(0), stored[inside].sum(0), atol=2e-3)
    # a polygon edge and a bin edge are the same rule: 64 um tiles equal bins=64
    bins = f.query(bins=64)
    squares = [box(i * 64, j * 64, i * 64 + 64, j * 64 + 64) for i, j in bins.obsm["lattice"]]
    again = f.query(polygons=squares)
    assert again.obs["n_transcripts"].tolist() == bins.obs["n_transcripts"].tolist()


def test_a_disc_is_open_at_its_edge(tmp_path):
    f = Field(np.array([10.0, 12.0, 8.0, 10.0, 10.0], np.float32), np.array([10.0, 10.0, 10.0, 12.0, 8.0], np.float32),
              None, None, 8.0, 2, tmp_path / "v.npy")
    f._add(np.arange(5), np.tile([[1.0, 0.0]], (5, 1)).astype(np.float32))
    f._count()
    assert f.query(points=[[10.0, 10.0]], radius=2.0).obs["n_transcripts"].iloc[0] == 3   # (10,10), (8,10), (10,8)
    assert f.query(points=[[10.0, 10.0]], radius=2.5).obs["n_transcripts"].iloc[0] == 5


def test_the_index_agrees_with_testing_every_point(tmp_path):
    from matplotlib.path import Path as MplPath
    rng = np.random.default_rng(5)
    for vec in (tmp_path / "v.npy", None):
        f, _ = make_field(n=8000, extent=300.0, vectors=vec, seed=1)
        if vec is None:
            xy = (np.stack([f.bin_ix, f.bin_iy], 1) + 0.5) * 8.0
            count = f.bin_n
        else:
            xy, count = np.stack([f.x, f.y], 1).astype(np.float64), np.ones(f.n_transcripts, int)
        rings = []
        for _ in range(60):
            c, r, k = rng.uniform(-20, 320, 2), rng.uniform(1, 90), int(rng.integers(3, 12))
            t = np.sort(rng.uniform(0, 2 * np.pi, k))
            rings.append(c + r * np.stack([np.cos(t), np.sin(t)], 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = f.query(polygons=rings)
        by_name = dict(zip(got.obs_names, got.obs["n_transcripts"]))
        for i, ring in enumerate(rings):
            want = count[MplPath(ring).contains_points(xy + np.array(field_module.TIE))].sum()
            assert by_name.get(f"polygon_{i}", 0) == want


def test_blocks_of_sums_do_not_change_the_answer(tmp_path, monkeypatch):
    f, z = make_field(n=5000, vectors=tmp_path / "v.npy")
    box_ = [box(10, 10, 150, 150), box(50, 0, 60, 200)]
    ref = (f.query(bins=24), f.query(bins=12), f.query(polygons=box_), f.query(points=[[100.0, 100.0]], radius=40))
    monkeypatch.setattr(field_module, "VECTOR_CHUNK", 37)
    for a, b in zip(ref, (f.query(bins=24), f.query(bins=12), f.query(polygons=box_),
                          f.query(points=[[100.0, 100.0]], radius=40))):
        assert a.obs["n_transcripts"].tolist() == b.obs["n_transcripts"].tolist()
        assert np.allclose(a.obsm["sum"], b.obsm["sum"], atol=1e-4)
        assert np.allclose(a.obsm["spatial"], b.obsm["spatial"])
    assert ref[0].obs["n_transcripts"].sum() == f.n_transcripts


def test_bins_at_the_lattice_share_the_fields_sums_without_a_copy():
    f, _ = make_field(n=3000)
    a = f.query(bins=8)
    assert np.array_equal(a.obsm["sum"], f.bin_sum) and not np.shares_memory(a.obsm["X_laminar"], f.bin_sum)
    assert not a.obsm["sum"].flags.writeable and f.bin_sum.flags.writeable
    b = f.query(bins=16)
    assert np.allclose(b.obsm["sum"].sum(0), f.bin_sum.sum(0), atol=1e-3)
    copy = a[:10].copy()                                # a copy is writable and leaves the field alone
    copy.obsm["sum"][0, 0] = 123.0
    assert f.bin_sum[0, 0] != 123.0


def test_a_region_without_transcripts_is_dropped_and_named(tmp_path):
    f, _ = make_field(vectors=tmp_path / "v.npy")
    with pytest.warns(UserWarning, match="2 of 4 regions contain no transcripts"):
        a = f.query(polygons=[box(0, 0, 50, 50), box(500, 500, 600, 600), box(60, 60, 90, 90), box(-9, -9, -5, -5)])
    assert a.obs_names.tolist() == ["polygon_0", "polygon_2"]
    assert a.uns["laminar"]["empty"] == ["polygon_1", "polygon_3"]
    assert a.uns["laminar"]["n_requested"] == 4 and (a.obs["n_transcripts"] > 0).all()
    assert (np.linalg.norm(a.obsm["X_laminar"], axis=1) > 0.99).all() and np.isfinite(a.obsm["spatial"]).all()
    with pytest.warns(UserWarning, match="1 of 2 regions"):
        d = f.query(points=[[100.0, 100.0], [-900.0, 0.0]], radius=20)
    assert d.obs_names.tolist() == ["disc_0"] and d.uns["laminar"]["empty"] == ["disc_1"]
    with pytest.warns(UserWarning, match="1 of 1"):
        assert f.query(polygons=[box(500, 500, 600, 600)]).n_obs == 0


def test_save_returns_the_path_it_wrote_and_repr_tells_the_truth(tmp_path):
    f, _ = make_field(vectors=tmp_path / "v.npy")
    written = f.save(tmp_path / "name")
    assert written == tmp_path / "name.npz" and written.exists()
    assert f.save(tmp_path / "other.npz") == tmp_path / "other.npz" and (tmp_path / "other.npz").exists()
    assert f.save(tmp_path / "x.v2") == tmp_path / "x.v2.npz"
    back = Field.load(written)
    assert back.has_vectors and f"vectors: {tmp_path / 'v.npy'}" in repr(back)
    (tmp_path / "v.npy").unlink()
    gone = Field.load(written)
    assert not gone.has_vectors and "file not found" in repr(gone) and "vectors: " + str(tmp_path) not in repr(gone)
    with pytest.warns(UserWarning, match="bin resolution"):
        assert not gone.query(polygons=[box(0, 0, 90, 90)]).uns["laminar"]["exact"]


def test_the_stated_precision_is_the_measured_one(tmp_path):
    f, z = make_field(n=20000, extent=100.0, d=64, vectors=tmp_path / "v.npy")
    tiles = [box(i, j, i + 16, j + 16) for i in range(0, 96, 16) for j in range(0, 96, 16)]
    exact = f.query(polygons=tiles)                    # float16 vectors, float64 sums
    lattice = f.query(bins=16)                         # float32 lattice sums
    pos = {tuple(ij): i for i, ij in enumerate(lattice.obsm["lattice"])}
    rel = []
    for r, t in enumerate(tiles):
        i = pos[(int(t[0, 0] // 16), int(t[0, 1] // 16))]
        d = np.linalg.norm(exact.obsm["sum"][r] - lattice.obsm["sum"][i]) / np.linalg.norm(lattice.obsm["sum"][i])
        rel.append(d)
    assert max(rel) < 3e-4
    halves = f.query(bins=8).obsm["sum"].astype(np.float64)
    coarse = f.query(bins=16).obsm["sum"].astype(np.float64)
    assert np.isclose(halves.sum(0), coarse.sum(0), rtol=0, atol=2e-3 * 1).all() and halves.shape[0] > coarse.shape[0]


def test_polygon_input_errors_and_shapes():
    f, _ = make_field(n=500)
    with pytest.raises(ValueError, match="expected Polygon or MultiPolygon"):
        point = {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [0, 0]}}
        f.query(polygons={"type": "FeatureCollection", "features": [point]})
    with pytest.warns(UserWarning, match="bin resolution"):
        a = f.query(polygons=box(0, 0, 100, 100))       # one bare (k, 2) array
    assert a.n_obs == 1 and json.dumps(a.uns["laminar"]["empty"]) == "[]"


# ---- counts in X, vectors in obsm["X_laminar"] ---------------------------------------------------------------------

NAMES = ["<pad>", "<mask>", "<unk>"] + [f"G{i}" for i in range(9)]


def counted_field(vectors=None, n=6000, cells=True, seed=0):
    """A Field with random vectors, genes G0..G8 (and unmapped transcripts), 20 um square cells, counts attached."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 200, n).astype(np.float32), rng.uniform(0, 200, n).astype(np.float32)
    gene = rng.integers(3, 12, n)
    gene[rng.random(n) < 0.1] = 2
    ci = (np.floor(x / 20) * 10 + np.floor(y / 20)).astype(np.int32) if cells else None
    f = Field(x, y, ci, np.array([f"c{i}" for i in range(100)]) if cells else None, 8.0, 8, vectors)
    z = rng.standard_normal((n, 8)).astype(np.float32)
    f._add(np.arange(n), z / np.linalg.norm(z, axis=1, keepdims=True))
    f._count()
    f.attach_counts(gene, NAMES, 2, {"model": "demo", "weights_version": "1.0"})
    return f, gene


def test_x_holds_counts_and_the_vectors_are_in_obsm(tmp_path):
    import scipy.sparse as sp
    f, gene = counted_field(vectors=tmp_path / "v.npy")
    cells = f.query(by="cell_id")
    assert sp.issparse(cells.X) and cells.X.format == "csr" and cells.obsm["X_laminar"].shape == (100, 8)
    assert np.array_equal(np.asarray(cells.X.sum(1)).ravel(), cells.obs["n_transcripts"].to_numpy())
    assert cells.var_names.tolist() == ["<unk>"] + NAMES[3:]
    assert cells.var["in_vocabulary"].tolist() == [False] + [True] * 9
    assert cells.uns["laminar"]["model"] == "demo" and cells.uns["laminar"]["unit"] == "cell"
    assert cells.uns["laminar"]["embed"]["offsets"] if "offsets" in cells.uns["laminar"]["embed"] else True
    g = cells.var_names.tolist().index("G4")
    assert cells.X[3, g] == ((f.cell_index == 3) & (gene == 7)).sum()
    bins = f.query(bins=8)
    assert bins.X.sum() == f.n_transcripts and bins.obs_names[0].startswith("bin_")


@pytest.mark.parametrize("mode", ["vectors", "lattice"])
def test_counts_of_regions_compose(tmp_path, mode):
    f, gene = counted_field(vectors=tmp_path / "v.npy" if mode == "vectors" else None)
    tiles = [box(i, j, i + 100, j + 100) for i in (0, 100) for j in (0, 100)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parts, whole = f.query(polygons=tiles), f.query(polygons=[box(0, 0, 200, 200)])
        discs = f.query(points=[[100.0, 100.0]], radius=30)
    assert (parts.X.sum(0) == whole.X.sum(0)).all() and parts.X.sum() == f.n_transcripts
    assert np.array_equal(np.asarray(parts.X.sum(1)).ravel(), parts.obs["n_transcripts"].to_numpy())
    assert np.array_equal(np.asarray(discs.X.sum(1)).ravel(), discs.obs["n_transcripts"].to_numpy())
    assert discs.uns["laminar"]["unit"] == "niche" and parts.uns["laminar"]["unit"] == "region"
    coarse = f.query(bins=24)
    assert np.array_equal(np.asarray(coarse.X.sum(1)).ravel(), coarse.obs["n_transcripts"].to_numpy())


def test_counts_follow_the_embedded_transcripts_and_survive_save_load(tmp_path):
    f, gene = counted_field(cells=False)
    f2 = Field(f.x, f.y, None, None, 8.0, 8)
    z = np.ones((3000, 8), np.float32) / np.sqrt(8)
    f2._add(np.arange(3000), z)
    f2._count()
    f2.attach_counts(gene, NAMES, 2)
    assert f2.query(bins=8).X.sum() == 3000
    back = Field.load(f.save(tmp_path / "f"))
    a, b = back.query(bins=16), f.query(bins=16)
    assert (a.X != b.X).nnz == 0 and a.var_names.tolist() == b.var_names.tolist()
    assert a.uns["laminar"]["model"] == "demo"


def test_a_query_result_is_written_as_h5ad(tmp_path):
    import anndata as ad
    f, _ = counted_field()
    a = f.query(by="cell_id")
    a.write_h5ad(tmp_path / "c.h5ad")
    b = ad.read_h5ad(tmp_path / "c.h5ad")
    assert (b.X != a.X).nnz == 0 and np.array_equal(b.obsm["X_laminar"], a.obsm["X_laminar"])


def test_without_counts_x_is_empty_and_says_so():
    f, _ = make_field(n=500)
    a = f.query(bins=16)
    assert a.X.shape == (a.n_obs, 0) and a.uns["laminar"]["counts"] is False


def test_a_geodataframe_gives_the_regions_and_its_index_the_names(tmp_path):
    shapely = pytest.importorskip("shapely.geometry")
    f, _ = make_field(vectors=tmp_path / "v.npy")
    geoms = [shapely.Polygon(box(0, 0, 60, 60)), shapely.Polygon(box(100, 100, 150, 150))]

    class Frame:                                    # what query reads of a GeoDataFrame: .geometry and .index
        geometry, index = geoms, ["tumour", "stroma"]

    a = f.query(polygons=Frame())
    assert a.obs_names.tolist() == ["tumour", "stroma"]
    assert a.obs["n_transcripts"].tolist() == f.query(polygons=geoms).obs["n_transcripts"].tolist()
    gpd = pytest.importorskip("geopandas")
    frame = gpd.GeoDataFrame({"label": ["a", "b"]}, geometry=geoms, index=["r1", "r2"])
    assert f.query(polygons=frame).obs_names.tolist() == ["r1", "r2"]


def test_a_geojson_feature_id_names_the_region(tmp_path):
    f, _ = make_field(vectors=tmp_path / "v.npy")
    feats = [{"type": "Feature", "id": "feature-id", "properties": {}, "geometry": {
        "type": "Polygon", "coordinates": [box(0, 0, 50, 50).tolist() + [[0, 0]]]}},
        {"type": "Feature", "id": 7, "properties": {"name": "own"}, "geometry": {
            "type": "Polygon", "coordinates": [box(60, 60, 90, 90).tolist() + [[60, 60]]]}},
        {"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [box(100, 100, 150, 150).tolist() + [[100, 100]]]}}]
    a = f.query(polygons={"type": "FeatureCollection", "features": feats})
    assert a.obs_names.tolist() == ["feature-id", "own", "polygon_2"]


def test_the_readout_of_a_regional_state():
    from laminar.regions import direction
    phi, r = direction(np.array([[3.0, 4.0], [0.0, 0.0]]), np.array([10, 0]))
    assert np.allclose(phi, [[0.6, 0.8], [0.0, 0.0]]) and np.allclose(r, [0.5, 0.0])


def test_without_matplotlib_the_polygon_test_gives_the_same_regions(tmp_path, monkeypatch):
    import builtins
    f, _ = make_field(vectors=tmp_path / "v.npy", grid=0.25)
    geo = {"type": "FeatureCollection", "features": [feature(*NESTED, name="m"), feature(box(5, 5, 77, 91).tolist() and
           [box(5, 5, 77, 91)], name="b")]}
    with_mpl = f.query(polygons=geo)
    real = builtins.__import__

    def refuse(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", refuse)
    without = f.query(polygons=geo)
    monkeypatch.undo()
    assert without.obs["n_transcripts"].tolist() == with_mpl.obs["n_transcripts"].tolist()
    assert min(with_mpl.obs["n_transcripts"]) > 0
    assert np.array_equal(without.obsm["sum"], with_mpl.obsm["sum"])


def test_a_file_of_another_version_says_so(tmp_path, monkeypatch):
    import json
    f, _ = counted_field()
    path = f.save(tmp_path / "f")
    z = dict(np.load(path, allow_pickle=False))
    info = json.loads(str(z["info"]))
    assert info["format"] == field_module.FILE_FORMAT and info["laminar"]
    old = {k: v for k, v in z.items() if k != "gene"}
    for k in ("format", "laminar"):
        info.pop(k)
    np.savez(tmp_path / "old.npz", **{**old, "info": json.dumps(info)})
    with pytest.raises(ValueError, match="written by an older laminar in a format older .*embed the section again"):
        Field.load(tmp_path / "old.npz")
    info.update(format=field_module.FILE_FORMAT + 1, laminar="9.9.9")
    np.savez(tmp_path / "new.npz", **{**z, "info": json.dumps(info)})
    with pytest.raises(ValueError, match="written by laminar 9.9.9 in a format newer"):
        Field.load(tmp_path / "new.npz")
    assert Field.load(path).n_transcripts == f.n_transcripts


def test_a_saved_field_finds_its_vectors_after_the_folder_moves(tmp_path):
    import shutil
    (tmp_path / "a").mkdir()
    f, _ = make_field(vectors=tmp_path / "a" / "v.npy")
    f.save(tmp_path / "a" / "f.npz")
    shutil.move(tmp_path / "a", tmp_path / "b")
    assert Field.load(tmp_path / "b" / "f.npz").has_vectors


def test_a_saved_field_names_its_vectors_file_and_not_its_folder(tmp_path, monkeypatch):
    """The folder of a user's vectors (often a home folder with the login) must not travel with a shared field."""
    import json
    import shutil
    (tmp_path / "private_folder").mkdir()
    (tmp_path / "elsewhere").mkdir()
    f, _ = make_field(vectors=tmp_path / "private_folder" / "v.npy")
    written = f.save(tmp_path / "private_folder" / "f.npz")
    info = json.loads(str(np.load(written)["info"]))
    assert info["vectors_name"] == "v.npy" and "private_folder" not in json.dumps(info)
    assert b"private_folder" not in written.read_bytes()
    shutil.move(written, tmp_path / "elsewhere" / "f.npz")           # the field alone, away from its vectors
    alone = Field.load(tmp_path / "elsewhere" / "f.npz")
    assert not alone.has_vectors and alone.vectors_path == tmp_path / "elsewhere" / "v.npy"
    monkeypatch.chdir(tmp_path / "private_folder")                   # the vectors lie in the working folder
    assert Field.load(tmp_path / "elsewhere" / "f.npz").has_vectors


@pytest.mark.parametrize("extent, n, expected", [
    (1024.0, 100000, 8.0),       # a section: the lattice
    (448.0, 287836, 4.0),        # under 800 um and dense: 4 um (2 um is not allowed above 400 um)
    (192.0, 400000, 2.0),        # 192 um at 10 per um^2: 2 um bins hold 40
    (192.0, 49042, 4.0),         # 192 um at the pancreas density: 2 um would hold 5
    (448.0, 10000, 8.0),         # narrow and sparse: 4 um would hold 2
])
def test_the_default_lattice_follows_the_size_and_the_density_of_the_window(extent, n, expected):
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, extent, n), rng.uniform(0, extent, n)
    assert field_module.default_lattice(x, y) == expected
    assert field_module.default_lattice(x[:0], y[:0]) == 8.0


def test_embed_takes_the_default_lattice_and_the_callers_value_wins(model_dir):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    tx = model.read(synthetic_table(n=6000, extent=100.0, seed=1))
    assert model.embed(tx, precision="float32", offsets=1, verbose=False).lattice_um == 4.0
    assert model.embed(tx, precision="float32", offsets=1, verbose=False, lattice_um=8.0).lattice_um == 8.0
    assert model.embed(tx, precision="float32", offsets=1, verbose=False, lattice_um=16.0).lattice_um == 16.0


def test_lattices_nest_and_cells_do_not_depend_on_the_lattice():
    rng = np.random.default_rng(3)
    n = 20000
    x, y = rng.uniform(0, 300, n).astype(np.float32), rng.uniform(0, 300, n).astype(np.float32)
    z = rng.standard_normal((n, 8)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    ci = (np.floor(x / 20) * 15 + np.floor(y / 20)).astype(np.int32)
    made = []
    for lattice in (4.0, 8.0):
        f = Field(x, y, ci, np.array([f"c{i}" for i in range(225)]), lattice, 8)
        f._add(np.arange(n), z)
        f._count()
        made.append(f)
    fine, coarse = made
    a, b = fine.query(bins=8), coarse.query(bins=8)
    assert a.obs_names.tolist() == b.obs_names.tolist()
    assert a.obs["n_transcripts"].tolist() == b.obs["n_transcripts"].tolist()
    assert np.abs(a.obsm["sum"] - b.obsm["sum"]).max() < 1e-4
    c, d = fine.query(by="cell_id"), coarse.query(by="cell_id")
    assert np.array_equal(c.obsm["sum"], d.obsm["sum"]) and np.array_equal(c.obsm["spatial"], d.obsm["spatial"])
