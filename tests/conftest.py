"""Shared fixtures: a small synthetic section and a tiny model folder with random weights and a color map."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from laminar.config import Config
from laminar.encoder import Encoder
from laminar.hub import save_folder

GENES = ["<pad>", "<mask>", "<unk>"] + [f"GENE{i}" for i in range(40)]
CAP = 1500   # transcripts per inference pass in the tests: the 128 um windows of the section hold about 2,200
TINY = {"model": {"gene_dim": 8, "gat_hidden": 8, "gat_heads": 2, "local_layers": 2, "d": 32, "d_gene": 8,
                  "tile_um": 16.0, "levels": 4, "d_tile": 32, "tokens_per_tile": 2, "heads": 4, "mlp_ratio": 2,
                  "pma_blocks": 1, "pma_blocks_level0": 1, "neighborhood_blocks": 1, "readout_levels": [0, 1]},
        "data": {"window_um": 128.0, "margin_um": 16.0, "inference_cap": CAP}}   # an encoder small enough for a CPU
TEST_THREADS = 2   # the tiny models of the tests run as fast on 2 CPU threads as on 8, and far faster on a busy machine

torch.set_num_threads(min(TEST_THREADS, torch.get_num_threads()))


def synthetic_table(n: int = 12000, extent: float = 300.0, seed: int = 0) -> pl.DataFrame:
    """Four quadrants with different gene mixtures, 10 um cells, Xenium column names."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, extent, (n, 2))
    dom = (xy[:, 0] > extent / 2).astype(int) + 2 * (xy[:, 1] > extent / 2)
    genes = np.array([f"GENE{(d * 10 + k) % 40}" for d, k in zip(dom, rng.integers(0, 10, n))])
    cells = (np.floor(xy[:, 0] / 10) * 1000 + np.floor(xy[:, 1] / 10)).astype(int).astype(str)
    return pl.DataFrame({"x_location": xy[:, 0], "y_location": xy[:, 1], "feature_name": genes,
                         "qv": np.full(n, 30.0), "cell_id": cells})


@pytest.fixture(scope="session")
def section(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("section") / "transcripts.parquet"
    synthetic_table().write_parquet(p)
    return p


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    cfg = Config.from_dict(TINY)
    enc = Encoder(len(GENES), cfg).state_dict()
    rng = np.random.default_rng(0)
    color_map = {"basis": rng.normal(size=(cfg.model.d, 3)), "center": rng.normal(size=3) * 0.1, "scale": np.ones(3)}
    return save_folder(tmp_path_factory.mktemp("model"), cfg.to_dict(), GENES, {"ALIAS0": "GENE0"}, enc, color_map)
