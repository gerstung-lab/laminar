import numpy as np
import pytest

from laminar.cli import main


def test_cli_embed(section, model_dir, tmp_path):
    assert main(["embed", str(section), "--model", str(model_dir), "--out", str(tmp_path), "--precision", "float32",
                 "--device", "cpu"]) == 0
    import anndata as ad
    cells = ad.read_h5ad(tmp_path / "cells.h5ad")
    assert cells.n_obs > 0 and np.isfinite(cells.obsm["X_laminar"]).all()
    assert np.array_equal(np.asarray(cells.X.sum(1)).ravel(), cells.obs["n_transcripts"].to_numpy())   # counts in X
    assert cells.uns["laminar"]["model"] == model_dir.name and "GENE0" in cells.var_names
    assert cells.uns["laminar"]["embed"]["lattice_um"] in (2.0, 4.0, 8.0)   # the lattice the result was read from


def test_cli_messages(tmp_path, capsys):
    import laminar
    assert main(["--version"]) == 0 and capsys.readouterr().out.strip() == f"laminar {laminar.__version__}"
    assert main(["embedd"]) == 2 and "unknown command 'embedd'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["embed", str(tmp_path / "missing.parquet"), "--out", str(tmp_path / "out")])
    assert "does not exist" in capsys.readouterr().err and not (tmp_path / "out").exists()


