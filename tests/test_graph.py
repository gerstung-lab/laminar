import numpy as np

from laminar.graph import local_graph


def test_degree_cap_radius_and_determinism():
    rng = np.random.default_rng(1)
    pts = np.concatenate([rng.uniform(0, 200, (3000, 2)), rng.normal(100, 2, (3000, 2))]).astype(np.float32)
    e1 = local_graph(pts, 8, 15.0, np.random.default_rng(0))
    e2 = local_graph(pts, 8, 15.0, np.random.default_rng(0))
    assert np.array_equal(e1.numpy(), e2.numpy())
    src, dst = e1.numpy()
    assert (src != dst).all()
    assert np.bincount(dst, minlength=len(pts)).max() <= 8
    assert (np.linalg.norm(pts[src] - pts[dst], axis=1) <= 15.0 + 1e-4).all()
    assert len(set(zip(src.tolist(), dst.tolist()))) == src.size


def test_fewer_points_than_neighbors():
    assert local_graph(np.zeros((1, 2), np.float32), 8, 15.0, np.random.default_rng(0)).shape == (2, 0)
    for n in (2, 3, 8, 9):
        pts = np.random.default_rng(n).uniform(0, 5, (n, 2)).astype(np.float32)
        src, dst = local_graph(pts, 8, 15.0, np.random.default_rng(0)).numpy()
        assert src.size == n * min(8, n - 1) and (src != dst).all()
        assert len(set(zip(src.tolist(), dst.tolist()))) == src.size
