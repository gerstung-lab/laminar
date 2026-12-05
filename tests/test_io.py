"""The reader: layouts, units, vocabulary, the summary line, 65 broken or unusual inputs, and ``subset``."""

import gzip
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import laminar.io as lio
from laminar.io import COSMX_UM_PER_PX, read_transcripts, subset
from laminar.vocab import Vocabulary

from .conftest import GENES

VOCAB = Vocabulary(GENES, {"ALIAS0": "GENE0"})
G = GENES[3:]


def test_xenium_controls_quality_aliases(tmp_path):
    df = pl.DataFrame(
        {
            "x_location": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y_location": [1.0] * 5,
            "feature_name": ["GENE1", "NegControlProbe_1", "alias0", "GENE2", "Nope"],
            "qv": [30.0, 30.0, 30.0, 5.0, 30.0],
            "cell_id": ["a", "a", "UNASSIGNED", "b", "b"],
        }
    )
    df.write_parquet(tmp_path / "t.parquet")
    tx = read_transcripts(tmp_path / "t.parquet", VOCAB)
    assert tx.n == 3 and tx.n_rows == 5 and tx.n_dropped == 2 and (tx.n_control, tx.n_low_quality) == (1, 1)
    assert tx.gene.tolist() == [GENES.index("GENE1"), GENES.index("GENE0"), VOCAB.unk]
    assert tx.unmapped == {"Nope": 1}  # the name as written, not upper-cased
    assert tx.n_genes == 2  # <unk> is not a gene
    assert tx.cell_index.tolist() == [0, -1, 1] and tx.cell_ids.tolist() == ["a", "b"]
    assert tx.summary().startswith(
        "Xenium table, coordinates from x_location, y_location: 3 transcripts of 5 rows "
        "(1 control probes, 1 below the quality threshold dropped), 2 genes, 2 cells, "
        "extent 4 x 0 um"
    )
    same = read_transcripts(df, VOCAB), read_transcripts(df.to_pandas(), VOCAB)
    assert all(np.array_equal(t.gene, tx.gene) and np.array_equal(t.x, tx.x) for t in same)


def test_feedback_counts_rows_without_gene_and_names_unmapped_genes():
    genes = [None, "", "Zq1", "Zq1", "Zq2"] + ["GENE3"] * 5
    tx = read_transcripts(pl.DataFrame({"x": np.arange(10.0), "y": np.arange(10.0), "gene": genes}), VOCAB)
    assert tx.n_no_gene == 2 and tx.n_control == 0 and tx.n == 8 and tx.unmapped == {"Zq1": 2, "Zq2": 1}
    line = tx.summary()
    assert "2 without a gene dropped" in line and "62.5% of transcripts in the vocabulary" in line
    assert "the names may be identifiers other than gene symbols" in line and ".unmapped" in line


def test_mouse_symbols_are_stated():
    names = ["Gene1", "Gene2", "Gene3", "Gene4", "Gene5", "Gene6"]
    df = pl.DataFrame({"x": np.arange(6.0), "y": np.arange(6.0), "gene": names})
    assert (
        "mouse symbols and were matched to the human symbol of the same name" in read_transcripts(df, VOCAB).summary()
    )
    assert "mouse" not in read_transcripts(df.with_columns(pl.col("gene").str.to_uppercase()), VOCAB).summary()


def merscope_table() -> pl.DataFrame:
    """The columns of a MERSCOPE detected_transcripts.csv: four 200 um fields of view on a 2 x 2 grid; x, y are
    local to the field of view, global_x, global_y are positions on the section."""
    rng = np.random.default_rng(0)
    fov = np.repeat(np.arange(4), 50)
    local = rng.uniform(0, 200, (200, 2))
    glob = local + np.stack([fov % 2, fov // 2], 1) * 200.0
    gene = np.where(np.arange(200) % 20 == 0, "Blank-7", "GENE5")
    return pl.DataFrame(
        {
            "": np.arange(200),
            "barcode_id": np.arange(200) % 7,
            "global_x": glob[:, 0],
            "global_y": glob[:, 1],
            "global_z": np.zeros(200),
            "x": local[:, 0],
            "y": local[:, 1],
            "fov": fov,
            "gene": gene,
            "transcript_id": np.arange(200),
            "cell_id": np.where(np.arange(200) % 2 == 0, -1, 1000 + fov),
        }
    )


def test_merscope_reads_section_positions(tmp_path):
    table = merscope_table()
    table.write_csv(tmp_path / "detected_transcripts.csv")
    tx = read_transcripts(tmp_path, VOCAB)
    assert "MERSCOPE table, coordinates from global_x, global_y" in tx.summary()
    assert tx.n == 190 and tx.x.max() > 300 and tx.y.max() > 300
    assert np.allclose(np.sort(tx.x), np.sort(table.filter(pl.col("gene") != "Blank-7")["global_x"].to_numpy()))
    assert tx.cell_ids.tolist() == ["1000", "1001", "1002", "1003"] and (tx.cell_index == -1).sum() == 90


def cosmx_table(unique_names: bool, fov_px=(4256, 4256)) -> pl.DataFrame:
    """The columns of a CosMx transcript file: two fields of view, cells numbered 1 to 3 in each, 0 for no cell."""
    rng = np.random.default_rng(1)
    fov = np.repeat([1, 2], 60)
    number = np.tile(np.repeat([0, 1, 2, 3], 15), 2)
    local = rng.uniform(0, 1, (120, 2)) * np.array(fov_px)
    local[0], local[1] = fov_px, (1, 1)  # the field of view's far corner is in the table
    target = np.where(np.arange(120) % 30 == 0, "FalseCode12", np.where(np.arange(120) % 30 == 1, "NegPrb3", "GENE7"))
    cols = {
        "fov": fov,
        "cell_ID": number,
        "x_local_px": local[:, 0],
        "y_local_px": local[:, 1],
        "x_global_px": local[:, 0] + (fov - 1) * 6000.0,
        "y_global_px": local[:, 1],
        "z": np.zeros(120, np.int64),
        "target": target,
        "CellComp": ["Nuclear"] * 120,
    }
    if unique_names:
        cols["cell"] = [f"c_1_{f}_{n}" for f, n in zip(fov, number)]
    return pl.DataFrame(cols)


@pytest.mark.parametrize("unique_names", [False, True])
def test_cosmx_cells_per_field_of_view_and_pixel_size(tmp_path, unique_names):
    table = cosmx_table(unique_names)
    table.write_csv(tmp_path / "S1_tx_file.csv")
    tx = read_transcripts(tmp_path, VOCAB)
    assert tx.n == 112 and len(tx.cell_ids) == 6 and (tx.cell_index == -1).sum() == 26
    assert tx.cell_ids[0] == ("c_1_1_1" if unique_names else "1_1")
    assert np.isclose(tx.x.max(), table["x_global_px"].max() * COSMX_UM_PER_PX, rtol=1e-6)
    assert f"at {COSMX_UM_PER_PX:g} um per pixel (detected from the 4256 x 4256 px field of view)" in tx.summary()
    older = read_transcripts(tmp_path, VOCAB, pixel_um=0.18)
    assert np.isclose(older.x.max(), table["x_global_px"].max() * 0.18, rtol=1e-6)
    assert "0.18 um per pixel (pixel_um)" in older.summary()


def test_cosmx_pixel_size_from_the_field_of_view(tmp_path):
    cosmx_table(True, (5472, 3648)).write_csv(tmp_path / "S1_tx_file.csv")
    tx = read_transcripts(tmp_path, VOCAB)
    assert "at 0.18 um per pixel (detected from the 5472 x 3648 px field of view)" in tx.summary()
    assert "assumed" in read_transcripts(cosmx_table(True).drop("x_local_px", "y_local_px"), VOCAB).summary()


def test_cosmx_float_cell_numbers_and_no_cell_name():
    t = cosmx_table(False).with_columns(pl.col("cell_ID").cast(pl.Float64))
    assert len(read_transcripts(t, VOCAB).cell_ids) == 6
    u = cosmx_table(True).with_columns(pl.col("cell_ID").cast(pl.Float64))
    assert len(read_transcripts(u, VOCAB).cell_ids) == 6  # c_1_<fov>_0 is no cell


def test_plain_table_keeps_cell_zero_and_no_cells(tmp_path):
    pl.DataFrame({"x": [1.0, 2.0], "y": [2.0, 3.0], "gene": ["GENE3", "GENE4"], "cell_id": [0, 1]}).write_csv(
        tmp_path / "p.csv"
    )
    tx = read_transcripts(tmp_path / "p.csv", VOCAB)
    assert tx.cell_ids.tolist() == ["0", "1"] and "plain table, coordinates from x, y" in tx.summary()
    pl.DataFrame({"x": [1.0], "y": [2.0], "gene": ["GENE3"]}).write_csv(tmp_path / "q.csv")
    assert read_transcripts(tmp_path / "q.csv", VOCAB).cell_index is None


def dense(n=3000, extent=200.0, scale=1.0):
    rng = np.random.default_rng(3)
    return pl.DataFrame(
        {"x": rng.uniform(0, extent, n) / scale, "y": rng.uniform(0, extent, n) / scale, "gene": rng.choice(G[:10], n)}
    )


def test_units_pixels_in_any_layout_are_scaled_and_warned_about():
    um, px = read_transcripts(dense(), VOCAB), read_transcripts(dense(scale=0.2125), VOCAB)
    assert "implausible" not in um.summary() and "extent 200 x 200 um" in um.summary()
    line = px.summary()
    assert "extent 941 x 94" in line and "implausible for micrometers" in line and "pass pixel_um=" in line
    fixed = read_transcripts(dense(scale=0.2125), VOCAB, pixel_um=0.2125)
    assert "extent 200 x 200 um" in fixed.summary() and "at 0.2125 um per pixel (pixel_um)" in fixed.summary()
    assert "implausible" not in fixed.summary() and np.allclose(fixed.x, um.x, atol=1e-3)
    mm = read_transcripts(dense(scale=1000.0), VOCAB, pixel_um=1000.0)  # a table in millimetres
    assert np.allclose(mm.x, um.x, atol=1e-2)
    with pytest.raises(ValueError, match="pixel_um must be a positive number"):
        read_transcripts(dense(), VOCAB, pixel_um=-1.0)


def test_units_density_above_the_corpus_is_stated():
    assert "implausible" in read_transcripts(dense(20000, extent=5.0), VOCAB).summary()


def test_read_of_a_dataframe_writes_nothing_outside_the_given_folders(tmp_path, monkeypatch):
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))   # the folder a copy would go to
    read_transcripts(dense(), VOCAB)
    read_transcripts(dense().to_pandas(), VOCAB)
    assert list(scratch.iterdir()) == []


# ----------------------------------------------------------------------------------- 65 broken or unusual inputs
def base(n: int = 2000) -> pl.DataFrame:
    """A valid Xenium-like table: 200 um square, gene symbols of the test vocabulary, qv 30-40, string cell ids."""
    r = np.random.default_rng(1)
    x, y = r.uniform(0, 200, n), r.uniform(0, 200, n)
    cell = np.array([f"c{int(a // 10):02d}{int(b // 10):02d}-1" for a, b in zip(x, y)])
    cell[r.random(n) < 0.2] = "UNASSIGNED"
    return pl.DataFrame(
        {
            "transcript_id": np.arange(n, dtype=np.uint64),
            "cell_id": cell,
            "feature_name": r.choice(G, n),
            "x_location": x.astype(np.float32),
            "y_location": y.astype(np.float32),
            "z_location": r.uniform(0, 10, n).astype(np.float32),
            "qv": r.uniform(30, 40, n).astype(np.float32),
        }
    )


def plain(n: int = 2000) -> pl.DataFrame:
    return base(n).select(
        pl.col("x_location").alias("x"),
        pl.col("y_location").alias("y"),
        pl.col("feature_name").alias("gene"),
        pl.col("cell_id"),
    )


def text(df: pl.DataFrame, **kw) -> str:
    buf = io.BytesIO()
    df.write_csv(buf, **kw)
    return buf.getvalue().decode()


def wr(d: Path, name: str, content) -> Path:
    f = d / name
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(content if isinstance(content, bytes) else content.encode())
    return f


def pq_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_parquet(buf)
    return buf.getvalue()


def lines_with_header_at(k: int, n: int = 2000) -> str:
    rows = text(plain(n)).splitlines()
    return "\n".join(rows[:k] + [rows[0]] + rows[k:]) + "\n"


def cosmx_dir(d: Path, slides: tuple[str, ...]) -> Path:
    for s in slides:
        cosmx_table(True).write_csv(d / f"{s}_tx_file.csv")
    return d


def corrupt_middle(d: Path) -> Path:
    b = bytearray(pq_bytes(base(20000)))
    mid = len(b) // 2
    b[mid : mid + 64] = np.random.default_rng(5).integers(0, 256, 64, dtype=np.uint8).tobytes()
    return wr(d, "transcripts.parquet", bytes(b))


def zip_bytes(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("transcripts.csv", text(df))
    return buf.getvalue()


def with_missing(col, value):
    rows = pl.int_range(pl.len()) < (500 if col == "gene" else 5)
    return plain().with_columns(pl.when(rows).then(value).otherwise(pl.col(col)).alias(col))


def pandas_variant(kind):
    d = base().to_pandas()
    if kind == "categorical":
        d["feature_name"], d["cell_id"] = d["feature_name"].astype("category"), d["cell_id"].astype("category")
    if kind == "bytes":
        d["feature_name"] = d["feature_name"].map(lambda s: s.encode())
    return d


def cut_row(d):
    rows = text(plain()).splitlines()
    return wr(d, "table.csv", "\n".join(rows[:1000]) + "\n" + rows[1000].split(",")[0])


def csv_rows(d, name, sep, mutate=lambda s: s):
    return wr(d, name, mutate(text(plain(), separator=sep)))


def parts(d, folder, n=2):
    return [wr(d, f"{folder}/part-{i}.parquet", pq_bytes(base().slice(i * 1000, 1000))) for i in range(n)]


NOT_NUMBER = "which is not a number"
MISSING = "have a missing or non-finite position"
# name -> (builder(folder) -> input, expected error (type, text found in the message) or None, transcripts read)
CASES: dict[str, tuple] = {
    "wrong_column_names": (
        lambda d: wr(d, "table.csv", text(plain().rename({"x": "xpos", "y": "ypos", "gene": "symbol"}))),
        (ValueError, "found ['xpos', 'ypos', 'symbol', 'cell_id']; expected positions named"),
        None,
    ),
    "empty_file_0_bytes_csv": (lambda d: wr(d, "empty.csv", b""), (ValueError, "the file is empty (0 bytes)"), None),
    "empty_file_0_bytes_parquet": (
        lambda d: wr(d, "transcripts.parquet", b""),
        (ValueError, "the file is empty"),
        None,
    ),
    "empty_header_only_csv": (lambda d: wr(d, "table.csv", "x,y,gene,cell_id\n"), (ValueError, "has no rows"), None),
    "empty_0_rows_parquet": (
        lambda d: wr(d, "transcripts.parquet", pq_bytes(base().head(0))),
        (ValueError, "has no rows"),
        None,
    ),
    "corrupt_truncated_parquet": (
        lambda d: wr(d, "transcripts.parquet", pq_bytes(base(20000))[:20000]),
        (ValueError, "the parquet file is cut short"),
        None,
    ),
    "corrupt_bytes_in_parquet": (corrupt_middle, (ValueError, "which no section has"), None),
    "corrupt_truncated_csv_gz": (
        lambda d: wr(d, "transcripts.csv.gz", gzip.compress(text(base(20000)).encode())[:30000]),
        (ValueError, "the file is damaged or cut short"),
        None,
    ),
    "corrupt_truncated_csv": (cut_row, (ValueError, "1 of the 1,000 rows " + MISSING), None),
    "pixels_named_x_y": (lambda d: plain().with_columns(pl.col("x") / 0.2125, pl.col("y") / 0.2125), None, 2000),
    "pixels_cosmx_local_only": (
        lambda d: wr(d, "S0_tx_file.csv", text(cosmx_table(True).drop("x_global_px", "y_global_px"))),
        (ValueError, "only per-field-of-view positions (x_local_px, y_local_px)"),
        None,
    ),
    "no_gene_in_vocabulary_ensembl": (
        lambda d: plain().with_columns(pl.format("ENSG{}", pl.int_range(pl.len())).alias("gene")),
        (ValueError, "none of the 2,000 gene names in column 'gene'"),
        None,
    ),
    "no_gene_in_vocabulary_integer_codes": (
        lambda d: plain().with_columns((pl.int_range(pl.len()) % 60).alias("gene")),
        (ValueError, "column 'gene' contains numbers"),
        None,
    ),
    "text_not_a_table_txt": (
        lambda d: wr(d, "notes.txt", "These are my notes about the experiment.\nSection 12.\n"),
        (ValueError, "found ['These are my notes about the experiment.']"),
        None,
    ),
    "text_not_a_table_csv": (
        lambda d: wr(d, "table.csv", "Dear all, these are my notes, not a table.\nBest, A.\n"),
        (ValueError, "found ['Dear all', 'these are my notes', 'not a table.']"),
        None,
    ),
    "html_page_named_csv": (
        lambda d: wr(d, "transcripts.csv", "<!DOCTYPE html>\n<html><body>403 Forbidden</body></html>\n"),
        (ValueError, "the file is a web page or a JSON document"),
        None,
    ),
    "json_named_csv": (
        lambda d: wr(d, "table.csv", json.dumps({"x": [1.0], "y": [1.0]}, indent=1)),
        (ValueError, "the file is a web page or a JSON document"),
        None,
    ),
    "parquet_named_csv": (lambda d: wr(d, "transcripts.csv", pq_bytes(base())), None, 2000),
    "csv_named_parquet": (lambda d: wr(d, "transcripts.parquet", text(base())), None, 2000),
    "duplicated_header_column": (
        lambda d: wr(
            d,
            "table.csv",
            text(plain().select("x", "y", "gene", pl.col("cell_id").alias("g2"))).replace(
                "x,y,gene,g2", "x,y,gene,gene", 1
            ),
        ),
        (ValueError, "the header names the column 'gene' more than once"),
        None,
    ),
    "duplicated_header_xy": (
        lambda d: wr(d, "table.csv", text(plain().select("x", "y", "gene")).replace("x,y,gene", "x,x,gene", 1)),
        (ValueError, "the header names the column 'x' more than once"),
        None,
    ),
    "duplicated_header_line_top": (
        lambda d: wr(d, "table.csv", lines_with_header_at(1)),
        (ValueError, "row 1 of column 'x' holds 'x', " + NOT_NUMBER),
        None,
    ),
    "duplicated_header_line_middle": (
        lambda d: wr(d, "table.csv", lines_with_header_at(1001)),
        (ValueError, "row 1001 of column 'x' holds 'x'"),
        None,
    ),
    "duplicated_header_line_late": (
        lambda d: wr(d, "table.csv", lines_with_header_at(20001, 30000)),
        (ValueError, "row 20001 of column 'x' holds 'x'"),
        None,
    ),
    "numeric_columns_as_strings_csv": (
        lambda d: wr(
            d,
            "table.csv",
            "x,y,gene,cell_id\n"
            + "\n".join(f'"{x:.3f}","{y:.3f}",{g},{c}' for x, y, g, c in plain().iter_rows())
            + "\n",
        ),
        None,
        2000,
    ),
    "numeric_columns_as_strings_parquet": (
        lambda d: wr(
            d, "t.parquet", pq_bytes(plain().with_columns(pl.col("x").cast(pl.Utf8), pl.col("y").cast(pl.Utf8)))
        ),
        None,
        2000,
    ),
    "decimal_comma_semicolon_csv": (lambda d: csv_rows(d, "table.csv", ";", lambda s: s.replace(".", ",")), None, 2000),
    "missing_values_in_x": (
        lambda d: wr(d, "table.csv", text(with_missing("x", None))),
        (ValueError, "5 of the 2,000 rows " + MISSING),
        None,
    ),
    "nan_in_y_parquet": (
        lambda d: wr(d, "t.parquet", pq_bytes(with_missing("y", float("nan")))),
        (ValueError, "5 of the 2,000 rows " + MISSING),
        None,
    ),
    "missing_values_in_gene": (lambda d: wr(d, "table.csv", text(with_missing("gene", None))), None, 1500),
    "missing_values_in_gene_parquet": (lambda d: wr(d, "t.parquet", pq_bytes(with_missing("gene", None))), None, 1500),
    "tab_separated_named_csv": (lambda d: csv_rows(d, "table.csv", "\t"), None, 2000),
    "semicolon_separated_named_csv": (lambda d: csv_rows(d, "table.csv", ";"), None, 2000),
    "tab_separated_named_txt": (lambda d: csv_rows(d, "table.txt", "\t"), None, 2000),
    "tab_separated_named_tsv": (lambda d: csv_rows(d, "table.tsv", "\t"), None, 2000),
    "byte_order_mark_csv": (lambda d: wr(d, "table.csv", b"\xef\xbb\xbf" + text(plain()).encode()), None, 2000),
    "utf16_csv": (lambda d: wr(d, "table.csv", text(plain()).encode("utf-16")), (ValueError, "saved as UTF-16"), None),
    "crlf_csv": (lambda d: wr(d, "table.csv", text(plain()).replace("\n", "\r\n")), None, 2000),
    "uppercase_column_names": (
        lambda d: wr(d, "table.csv", text(plain().rename({"x": "X", "y": "Y", "gene": "Gene", "cell_id": "Cell_ID"}))),
        None,
        2000,
    ),
    "capitalised_xenium_names": (
        lambda d: wr(
            d,
            "transcripts.parquet",
            pq_bytes(
                base().rename({"x_location": "X_location", "y_location": "Y_location", "feature_name": "Feature_name"})
            ),
        ),
        None,
        2000,
    ),
    "spaces_in_header": (
        lambda d: wr(d, "table.csv", text(plain().select("x", "y", "gene")).replace("x,y,gene", "x, y, gene", 1)),
        None,
        2000,
    ),
    "pandas_dataframe": (lambda d: base().to_pandas(), None, 2000),
    "pandas_dataframe_categorical_gene": (lambda d: pandas_variant("categorical"), None, 2000),
    "pandas_dataframe_bytes_gene": (lambda d: pandas_variant("bytes"), None, 2000),
    "polars_dataframe": (lambda d: base(), None, 2000),
    "polars_lazyframe": (lambda d: base().lazy(), None, 2000),
    "numpy_array": (
        lambda d: np.zeros((10, 3)),
        (TypeError, "expected a path, a pandas, polars or dask DataFrame, not ndarray"),
        None,
    ),
    "anndata_object": (
        lambda d: pytest.importorskip("anndata").AnnData(X=np.zeros((3, 2), np.float32)),
        (TypeError, "not AnnData"),
        None,
    ),
    "folder_not_instrument_output": (
        lambda d: wr(d, "some/readme.txt", "hello").parent,
        (FileNotFoundError, "no transcript table in"),
        None,
    ),
    "folder_with_two_cosmx_slides": (
        lambda d: cosmx_dir(d, ("S1", "S2")),
        (ValueError, "contains 2 transcript tables (S1_tx_file.csv, S2_tx_file.csv)"),
        None,
    ),
    "merscope_run_folder": (
        lambda d: wr(d, "run/region_0/detected_transcripts.csv", text(merscope_table())).parents[1],
        None,
        190,
    ),
    "partitioned_parquet_folder": (lambda d: parts(d, "ds.parquet")[0].parent, None, 2000),
    "partitioned_parquet_named_transcripts": (lambda d: parts(d, "x/transcripts.parquet")[0].parents[1], None, 2000),
    "spatialdata_points_folder": (
        lambda d: wr(d, "sd.zarr/points/transcripts/points.parquet/part.0.parquet", pq_bytes(base())).parents[4],
        (FileNotFoundError, "no transcript table in"),
        None,
    ),
    "csv_gz": (lambda d: wr(d, "transcripts.csv.gz", gzip.compress(text(base()).encode())), None, 2000),
    "csv_zip": (
        lambda d: wr(d, "transcripts.csv.zip", zip_bytes(base())),
        (ValueError, "the file is a zip archive; unzip it"),
        None,
    ),
    "gz_without_gz_suffix": (lambda d: wr(d, "transcripts.csv", gzip.compress(text(base()).encode())), None, 2000),
    "missing_path": (
        lambda d: d / "nope" / "transcripts.parquet",
        (FileNotFoundError, "does not exist; check the path"),
        None,
    ),
    "tilde_path": (
        lambda d: "~/laminar_does_not_exist/transcripts.parquet",
        (FileNotFoundError, "does not exist"),
        None,
    ),
    "latin1_csv": (
        lambda d: wr(d, "table.csv", text(plain()).replace("GENE1,", "GENÉ1,").encode("latin-1")),
        None,
        2000,
    ),
    "xlsx_extension": (
        lambda d: wr(d, "table.xlsx", b"PK\x03\x04 not really"),
        (ValueError, "the file is an Excel workbook"),
        None,
    ),
    "integer_xy": (lambda d: plain().with_columns(pl.col("x").cast(pl.Int32), pl.col("y").cast(pl.Int32)), None, 2000),
    "all_low_quality": (
        lambda d: wr(d, "transcripts.parquet", pq_bytes(base().with_columns(pl.lit(5.0).alias("qv")))),
        (ValueError, "no transcripts left after dropping 0 control probes, 0 rows without a gene and 2,000 rows"),
        None,
    ),
    "qv_as_string": (
        lambda d: wr(d, "transcripts.csv", text(base().with_columns(pl.lit("high").alias("qv")))),
        (ValueError, "column 'qv' contains text ('high', 'high')"),
        None,
    ),
    "one_transcript": (lambda d: wr(d, "table.csv", text(plain().head(1))), None, 1),
}


def run_case(name: str, folder: Path) -> tuple[str, str]:
    """(outcome, message): the error as raised, or the summary line of the transcripts read."""
    arg = CASES[name][0](folder)
    try:
        return "read", read_transcripts(arg, VOCAB).summary()
    except (ValueError, TypeError, FileNotFoundError) as exc:
        return type(exc).__name__, str(exc)


def test_the_65_inputs_are_all_there():
    assert len(CASES) == 65


@pytest.mark.parametrize("name", list(CASES))
def test_broken_input_gives_one_sentence_or_reads(name, tmp_path):
    _, error, n = CASES[name]
    outcome, message = run_case(name, tmp_path)
    if error is None:
        assert outcome == "read", message
        assert f"{n:,} transcripts" in message
        return
    kind, found = error
    assert outcome == kind.__name__ and found in message, message
    assert "\n" not in message and "polars.exceptions" not in message and "Traceback" not in message
    if kind is ValueError and name not in ("pixels_named_x_y",):
        assert message.startswith(str(tmp_path)) or message.startswith("the table")


# ----------------------------------------------------------------------------------------------------- subset
def table_for_subset(tmp_path, n=40000, rg=3000):
    rng = np.random.default_rng(2)
    df = pl.DataFrame({"x": rng.uniform(0, 100, n), "y": rng.uniform(0, 100, n), "gene": rng.choice(G, n)})
    df.write_parquet(tmp_path / "t.parquet", row_group_size=rg)
    return df


def test_subset_window_and_share(tmp_path):
    n = 40000
    df = table_for_subset(tmp_path, n)
    box = pl.read_parquet(subset(tmp_path / "t.parquet", tmp_path / "box.parquet", box=(0, 0, 50, 100)))
    assert box.equals(df.filter(pl.col("x") < 50))
    tenth = [
        pl.read_parquet(subset(tmp_path / "t.parquet", tmp_path / f"s{i}.parquet", fraction=0.1)) for i in range(2)
    ]
    assert tenth[0].equals(tenth[1]) and abs(tenth[0].height - n / 10) < n / 100
    assert not (tmp_path / ".s0.parquet.partial").exists()
    with pytest.raises(ValueError, match="box="):
        subset(tmp_path / "t.parquet", tmp_path / "none.parquet")


def test_subset_draw_is_the_packages_hash_and_independent_of_chunking(tmp_path, monkeypatch):
    from laminar.store import hash_uniform

    n = 40000
    df = table_for_subset(tmp_path, n)
    expected = df.filter(pl.Series(hash_uniform(np.arange(n), 0, lio.SUBSET_TAG, 7) < 0.1))
    got = pl.read_parquet(subset(tmp_path / "t.parquet", tmp_path / "a.parquet", fraction=0.1, seed=7))
    assert got.equals(expected)
    monkeypatch.setattr(lio, "SUBSET_BATCH", 777)
    assert pl.read_parquet(subset(tmp_path / "t.parquet", tmp_path / "b.parquet", fraction=0.1, seed=7)).equals(
        expected
    )
    wr(tmp_path, "t.csv.gz", gzip.compress(text(df).encode()))
    from_csv = pl.read_parquet(subset(tmp_path / "t.csv.gz", tmp_path / "c.parquet", fraction=0.1, seed=7))
    assert from_csv.height == expected.height and np.allclose(from_csv["x"], expected["x"])
    both = pl.read_parquet(
        subset(tmp_path / "t.parquet", tmp_path / "d.parquet", box=(0, 0, 30, 30), fraction=0.1, seed=7)
    )
    assert both.equals(expected.filter((pl.col("x") < 30) & (pl.col("y") < 30)))


def test_subset_pixels_and_errors(tmp_path):
    df = table_for_subset(tmp_path)
    px = pl.read_parquet(subset(tmp_path / "t.parquet", tmp_path / "p.parquet", box=(0, 0, 10, 10), pixel_um=0.5))
    assert px.equals(df.filter((pl.col("x") * 0.5 < 10) & (pl.col("y") * 0.5 < 10)))
    wr(tmp_path, "bad.csv", b"")
    with pytest.raises(ValueError, match="the file is empty"):
        subset(tmp_path / "bad.csv", tmp_path / "o.parquet", fraction=0.5)
    with pytest.raises(ValueError, match="fraction must be in"):
        subset(tmp_path / "t.parquet", tmp_path / "o.parquet", fraction=2.0)


# ------------------------------------------------------------------------------------------ DataFrame inputs
def test_dask_frame_is_read_by_partition_and_equals_the_polars_read():
    dd = pytest.importorskip("dask.dataframe")
    df = base(5000)
    ref = read_transcripts(df, VOCAB)
    got = read_transcripts(dd.from_pandas(df.to_pandas(), npartitions=7), VOCAB)
    assert got.summary() == ref.summary()
    for a in ("x", "y", "gene", "cell_index", "cell_ids"):
        assert np.array_equal(getattr(got, a), getattr(ref, a))


def test_spatialdata_points_stand_in_embeds():
    """``sdata.points[name]`` is a dask DataFrame with x, y, z and a categorical gene column (the index is the row)."""
    dd = pytest.importorskip("dask.dataframe")
    pts = plain(3000).to_pandas().rename(columns={"cell_id": "cell_id"})
    pts["z"] = 0.0
    pts["gene"] = pts["gene"].astype("category")
    tx = read_transcripts(dd.from_pandas(pts, npartitions=3), VOCAB)
    assert tx.n == 3000 and "plain table, coordinates from x, y" in tx.summary()


def test_dataframe_errors_name_columns_and_modules_stay_unimported():
    dd = pytest.importorskip("dask.dataframe")
    import pandas as pd
    with pytest.raises(ValueError, match=r"found \['a', 'b'\].*expected"):
        read_transcripts(dd.from_pandas(pd.DataFrame({"a": [1.0], "b": [2.0]}), npartitions=1), VOCAB)
    with pytest.raises(ValueError, match=r"found \['a', 'b'\].*expected"):
        read_transcripts(pd.DataFrame({"a": [1.0], "b": [2.0]}), VOCAB)


def test_import_laminar_io_does_not_load_polars_pandas_dask():
    import subprocess
    import sys
    code = "import sys, laminar.io; print([m for m in ('polars', 'pandas', 'dask', 'pyarrow') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
