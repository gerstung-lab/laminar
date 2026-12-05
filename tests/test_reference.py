"""Agreement with reference tensors computed by the code the released model was trained with: a tiny encoder with
random weights, one window embedded, and one section with windows above the cap embedded at the paper's protocol."""
from pathlib import Path

import numpy as np
import torch

from laminar.config import Config
from laminar.encoder import Encoder
from laminar.inference import SectionEncoder
from laminar.store import Store

DATA = Path(__file__).parent / "data"


def test_window_matches_reference():
    ref = torch.load(DATA / "window.pt", weights_only=False)
    enc = Encoder(ref["n_genes"], Config.from_dict(ref["config"]))
    enc.load_state_dict(ref["state"], strict=True)
    u = (ref["points"] / 128.0).clamp(0, 1 - 1e-7)
    z = enc.eval().window(ref["gene"], u, ref["edges"])
    cos = (z * ref["z"]).sum(1)
    assert float(cos.min()) > 0.99999
    assert float((z - ref["z"]).abs().max()) < 1e-5


def test_dense_section_matches_reference():
    ref = torch.load(DATA / "section.pt", weights_only=False)
    cfg = Config.from_dict(ref["config"])
    enc = Encoder(ref["n_genes"], cfg)
    enc.load_state_dict(ref["state"], strict=True)
    store = Store(ref["x"].numpy(), ref["y"].numpy(), ref["g"].numpy(), ref["offsets"].numpy(), ref["x0"], ref["y0"],
                  w_cell=ref["w_cell"])
    rebuilt, order = Store.from_arrays(store.x, store.y, store.g, w_cell=ref["w_cell"])
    assert np.array_equal(order, np.arange(store.n)) and np.array_equal(rebuilt.offsets, store.offsets)
    parts = list(SectionEncoder(enc.eval(), store, cfg, torch.device("cpu"), False, 1).run())
    rows, z = np.concatenate([r for r, _ in parts]), np.concatenate([v for _, v in parts])
    assert 0 < rows.size < store.n and np.array_equal(np.sort(rows), ref["rows"].numpy())
    z = torch.from_numpy(z[np.argsort(rows)])
    assert float((z * ref["z"]).sum(1).min()) > 0.99999
    assert float((z - ref["z"]).abs().max()) < 1e-5



def test_the_encoder_returns_the_tokens_of_every_level():
    ref = torch.load(DATA / "window.pt", weights_only=False)
    cfg = Config.from_dict(ref["config"])
    enc = Encoder(ref["n_genes"], cfg)
    enc.load_state_dict(ref["state"], strict=True)
    u = (ref["points"] / 128.0).clamp(0, 1 - 1e-7)
    z, levels = enc.eval().window(ref["gene"], u, ref["edges"], tokens=True)
    assert torch.equal(z, enc.window(ref["gene"], u, ref["edges"])) and len(levels) == cfg.model.levels
    k = cfg.model.tokens_per_tile
    assert all(t.shape[0] % k == 0 and t.shape[1] == cfg.model.d_tile for t in levels)
    assert levels[-1].shape[0] == k                                 # one tile at the top of the hierarchy
