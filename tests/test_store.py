"""The store layout and the window lookup agree on every transcript, also on grid lines and one float32 ulp off them."""
import numpy as np
import pytest
import torch

from laminar.config import Config
from laminar.inference import SectionEncoder, placements, window_keys
from laminar.store import GRID_UM, Store, grid_index

X0, Y0 = 1234.567, 987.654      # section origin: not a multiple of anything, so the grid arithmetic is inexact
EXTENT = 3200.0                 # about 17 store grid cells and 4 window strides


def _edges(v0: float, step: float, phase: float = 0.0) -> np.ndarray:
    """float32 coordinates on every line v0 + phase + k step and one ulp either side; for the store grid also the
    first float32 the grid arithmetic puts in the next grid cell, and one ulp either side of it."""
    base = list(np.float32(v0 + phase + step * np.arange(-1, int(EXTENT / step) + 2)))
    if step == GRID_UM and phase == 0.0:
        for k, v in enumerate(list(base), start=-1):
            u = v
            for _ in range(8):
                u = np.nextafter(u, np.float32(-np.inf), dtype=np.float32)
            while grid_index(u, v0, GRID_UM)[()] < k:
                u = np.nextafter(u, np.float32(np.inf), dtype=np.float32)
            base.append(u)
    base = np.array(base, np.float32)
    v = np.concatenate([base, np.nextafter(base, np.float32(np.inf), dtype=np.float32),
                        np.nextafter(base, np.float32(-np.inf), dtype=np.float32)]).astype(np.float32)
    return np.unique(v[(v >= np.float32(v0)) & (v <= np.float32(v0 + EXTENT))])


def _edge_section(cfg: Config) -> Store:
    """Transcripts on every store grid line and every window line of every placement, and one ulp off them."""
    st_x = [_edges(X0, GRID_UM)]
    st_y = [_edges(Y0, GRID_UM)]
    for ox, oy in placements(16):
        st_x.append(_edges(X0, cfg.stride_um, ox - cfg.data.margin_um))
        st_x.append(_edges(X0, cfg.stride_um, ox))
        st_y.append(_edges(Y0, cfg.stride_um, oy - cfg.data.margin_um))
        st_y.append(_edges(Y0, cfg.stride_um, oy))
    xs, ys = np.unique(np.concatenate(st_x)), np.unique(np.concatenate(st_y))
    rng = np.random.default_rng(0)
    x = np.concatenate([xs, rng.choice(xs, ys.size), np.float32([X0])])     # every edge value in x and in y, paired
    y = np.concatenate([rng.choice(ys, xs.size), ys, np.float32([Y0])])     # with others; the origin pins x0, y0
    store, _ = Store.from_arrays(x, y, np.zeros(x.size, np.int64))
    assert store.x0 == float(np.float32(X0)) and store.y0 == float(np.float32(Y0))
    return store


def test_every_slot_holds_one_grid_cell_and_the_store_names_it():
    cfg = Config()
    st = _edge_section(cfg)
    for s in range(st.num_cells):
        a, b = st.offsets[s], st.offsets[s + 1]
        assert (grid_index(st.x[a:b], st.x0, st.w_cell) == st.cell_col[s]).all()
        assert (grid_index(st.y[a:b], st.y0, st.w_cell) == st.cell_row[s]).all()
    key = st.cell_col * (1 << 32) + st.cell_row
    assert np.unique(key).size == key.size


@pytest.mark.parametrize("origin", placements(16))
def test_the_window_lookup_finds_every_transcript_on_the_edges(origin):
    """gather() reads only the store grid cells it computes from the window's bounds; it must return exactly the
    transcripts inside the window (as found by brute force), and each transcript must be owned by one window."""
    cfg = Config()
    st = _edge_section(cfg)
    se = SectionEncoder(None, st, cfg, torch.device("cpu"), False, 1, origin)
    x, y = np.asarray(st.x), np.asarray(st.y)
    owners = np.zeros(st.n, np.int64)
    keys = set(se.keys)
    kx_all = range(int(np.floor((x.min() - se.x0) / se.stride)) - 1, int(np.floor((x.max() - se.x0) / se.stride)) + 2)
    ky_all = range(int(np.floor((y.min() - se.y0) / se.stride)) - 1, int(np.floor((y.max() - se.y0) / se.stride)) + 2)
    for kx in kx_all:
        for ky in ky_all:
            ox, oy = se.x0 + kx * se.stride - se.m, se.y0 + ky * se.stride - se.m
            inside = np.flatnonzero((x >= ox) & (x < ox + se.W) & (y >= oy) & (y < oy + se.W))
            w = se.gather(kx, ky)
            if w is None:
                own_ref = ((np.floor((x[inside] - se.x0) / se.stride) == kx)
                           & (np.floor((y[inside] - se.y0) / se.stride) == ky))
                assert not own_ref.any(), (kx, ky)
                continue
            rows, own = w[0], w[1]
            np.testing.assert_array_equal(np.sort(rows), inside, err_msg=f"window {(kx, ky)}")
            assert (kx, ky) in keys, f"window {(kx, ky)} owns transcripts but is not in window_keys"
            owners[rows[own]] += 1
    assert (owners == 1).all(), f"{int((owners == 0).sum())} transcripts unowned, {int((owners > 1).sum())} twice"
    assert set(window_keys(st, se.stride, se.x0, se.y0)) == keys


def _below_line_in_next_cell(v0: float, line: float) -> np.float32:
    """A float32 coordinate below the line v0 + line (exactly) that ``grid_index`` puts in the grid cell above it."""
    v = np.float32(v0 + line)
    for _ in range(64):
        v = np.nextafter(v, np.float32(-np.inf), dtype=np.float32)
        if float(v) - float(np.float32(v0)) < line and grid_index(v, v0, GRID_UM)[()] == round(line / GRID_UM):
            return v
    raise AssertionError("no such coordinate near this line")


def test_a_lone_transcript_below_a_line_gets_a_window():
    """A grid line that is also a window line (origin 0, stride 4 grid cells): a transcript just below it, which the
    store files in the cell above, is owned by the window below; that window must be visited."""
    cfg = Config()
    x0 = np.float32(X0)
    stride = cfg.stride_um
    for x in (_below_line_in_next_cell(X0, 9 * stride), _below_line_in_next_cell(X0, 10 * stride)):   # such lines
        xs = np.array([x0, x], np.float32)
        ys = np.array([np.float32(Y0), np.float32(Y0 + 1.5 * stride)], np.float32)      # another window row
        st, _ = Store.from_arrays(xs, ys, np.zeros(2, np.int64))
        se = SectionEncoder(None, st, cfg, torch.device("cpu"), False, 1, (0.0, 0.0))
        owned = np.zeros(st.n, np.int64)
        for kx, ky in se.keys:
            w = se.gather(kx, ky)
            if w is not None:
                owned[w[0][w[1]]] += 1
        assert (owned == 1).all(), owned


def test_the_last_row_of_the_layout_stays_in_its_column():
    """The row count of the layout comes from the same arithmetic as the rows, so the top transcript of a column is
    never filed under the next column."""
    y_top = _below_line_in_next_cell(Y0, 5 * GRID_UM)                   # a line with such a coordinate
    xs = np.array([X0, X0, X0 + GRID_UM * 1.5], np.float32)
    ys = np.array([Y0, y_top, Y0], np.float32)
    st, _ = Store.from_arrays(xs, ys, np.zeros(3, np.int64))
    assert st.num_cells == 3
    assert sorted(zip(st.cell_col.tolist(), st.cell_row.tolist())) == [(0, 0), (0, 5), (1, 0)]
