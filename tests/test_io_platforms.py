"""The reader on tables shaped like vendor exports: the Vizgen detected_transcripts header with its unnamed first
column, the CosMx flat files, the control names of each vendor, and cell ids that arrive as floating point numbers."""
import numpy as np
import pandas as pd
import pytest

from laminar.io import read_transcripts
from laminar.vocab import Vocabulary, is_control

VOCAB = Vocabulary(["<pad>", "<mask>", "<unk>", "CD3E", "EPCAM", "PTPRC", "NEGR1"])


def _merscope(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "barcode_id": rng.integers(0, 500, n), "global_x": rng.uniform(1000, 1100, n),
        "global_y": rng.uniform(2000, 2100, n), "global_z": rng.integers(0, 7, n).astype(float),
        "x": rng.uniform(0, 2048, n), "y": rng.uniform(0, 2048, n), "fov": rng.integers(0, 5, n),
        "gene": rng.choice(["CD3E", "EPCAM", "Blank-12", "Blank-3", "PTPRC"], n),
        "transcript_id": [f"ENST{i}" for i in range(n)],
        "cell_id": rng.choice([-1, 3780001900045100012, 3780001900045100013], n)})


def _cosmx(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    fov, cid = rng.integers(1, 4, n), rng.integers(0, 3, n)
    xl, yl = rng.uniform(0, 4256, n), rng.uniform(0, 4256, n)
    return pd.DataFrame({
        "fov": fov, "cell_ID": cid, "cell": [f"c_1_{f}_{k}" for f, k in zip(fov, cid)],
        "x_global_px": xl + fov * 4256, "y_global_px": yl, "x_local_px": xl, "y_local_px": yl,
        "z": rng.integers(0, 9, n),
        "target": rng.choice(["CD3E", "NegPrb3", "SystemControl12", "FalseCode0042", "Negative7", "EPCAM"], n),
        "CellComp": "Nuclear"})


def test_merscope_vizgen_csv_header_controls_and_no_cell(tmp_path):
    df = _merscope()
    df.to_csv(tmp_path / "detected_transcripts.csv")          # pandas writes the unnamed first column, like Vizgen
    tx = read_transcripts(tmp_path, VOCAB)
    assert tx.source.startswith("MERSCOPE table, coordinates from global_x, global_y")
    keep = ~df["gene"].str.startswith("Blank-")
    assert tx.n_control == int((~keep).sum()) and tx.n == int(keep.sum())
    np.testing.assert_allclose(tx.x, df.loc[keep, "global_x"].to_numpy(np.float32))   # micrometers, unscaled
    assert sorted(tx.cell_ids) == ["3780001900045100012", "3780001900045100013"]    # -1: no cell, 19 digits kept
    assert ((tx.cell_index == -1) == (df.loc[keep, "cell_id"] == -1).to_numpy()).all()


def test_merscope_region_folder(tmp_path):
    (tmp_path / "region_0").mkdir()
    _merscope().to_csv(tmp_path / "region_0" / "detected_transcripts.csv")
    assert read_transcripts(tmp_path, VOCAB).source.startswith("MERSCOPE")


def test_merscope_parquet_next_to_boundaries(tmp_path):             # needs reader_fix.diff
    _merscope().to_parquet(tmp_path / "detected_transcripts.parquet")
    pd.DataFrame({"EntityID": [1, 2], "ZIndex": [0, 0]}).to_parquet(tmp_path / "cell_boundaries.parquet")
    assert read_transcripts(tmp_path, VOCAB).source.startswith("MERSCOPE")


def test_float_cell_ids_minus_one_is_no_cell_and_noted():          # needs reader_fix.diff
    df = _merscope()
    df["cell_id"] = df["cell_id"].astype(float)
    tx = read_transcripts(df, VOCAB)
    assert "-1.0" not in set(tx.cell_ids)
    assert any("floating point" in note for note in tx.notes)


def test_cosmx_flat_files_new_instrument(tmp_path):
    df = _cosmx()
    df.to_csv(tmp_path / "Run1000_S1_tx_file.csv.gz", index=False, compression="gzip")
    pd.DataFrame({"fov": [1, 2, 3], "x_global_px": [4256, 8512, 12768], "y_global_px": [0, 0, 0]}).to_csv(
        tmp_path / "Run1000_S1_fov_positions_file.csv.gz", index=False)
    tx = read_transcripts(tmp_path, VOCAB)
    assert "0.12028 um per pixel (detected" in tx.source
    keep = df["target"].isin(["CD3E", "EPCAM"])
    assert tx.n_control == int((~keep).sum())                      # NegPrb, SystemControl, FalseCode, Negative
    np.testing.assert_allclose(tx.x, (df.loc[keep, "x_global_px"] * 0.12028).to_numpy(np.float32), rtol=1e-6)
    assert all(not c.endswith("_0") for c in tx.cell_ids)          # cell_ID 0: no cell
    assert len(tx.cell_ids) == 6                                   # same cell number in 3 fields of view: 3 cells each


def test_cosmx_cells_without_cell_column_stay_apart_across_fields_of_view():
    tx = read_transcripts(_cosmx().drop(columns=["cell"]), VOCAB)
    assert sorted(tx.cell_ids) == ["1_1", "1_2", "2_1", "2_2", "3_1", "3_2"]


@pytest.mark.parametrize("name", ["NegControlProbe_00042", "NegControlCodeword_0500", "BLANK_0006",
                                  "UnassignedCodeword_0010", "DeprecatedCodeword_0003", "Intergenic_Region_12",
                                  "antisense_CD3E", "Blank-12", "NegPrb3", "SystemControl12", "FalseCode0042",
                                  "Negative7"])
def test_vendor_controls(name):
    assert is_control(name)


@pytest.mark.parametrize("name", ["NEGR1", "CD3E", "FALSE", "BLK"])
def test_real_genes_are_not_controls(name):
    assert not is_control(name)
