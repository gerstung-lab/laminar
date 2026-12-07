# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Read transcript tables (Appendix C.1) from Xenium, MERSCOPE, CosMx, or any table with x, y and a gene column.

Columns are detected by name, ignoring case and surrounding spaces. Rows below the Xenium quality threshold, rows
without a gene and vendor control probes are dropped, and each kind is counted separately. Gene symbols are mapped
to the vocabulary (unknown symbols to ``<unk>``). Vendor cell ids are kept for queries but never enter the encoder.
The cell ids ``UNASSIGNED``, ``-1`` and the empty string mean "no cell"; in a CosMx table, where cells are numbered
within each field of view, cell number 0 means "no cell".

Positions are in micrometers, except in a CosMx table (pixels, with the pixel size detected) or when the caller sets
``pixel_um``, the size of one position unit in micrometers, for any layout. Every input error is reported in one
sentence that names the file, what was found, what was expected and how to fix it.

The released model was pretrained on 10x Xenium sections and one 10x Atera section. MERSCOPE and CosMx tables are read
into the same form, but the model has not seen these platforms in pretraining.
"""
from __future__ import annotations

import csv
import gzip
import importlib
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import DataConfig
from .store import hash_uniform
from .vocab import Vocabulary, is_control


class _Lazy:
    """Module imported on first attribute access, which keeps ``import laminar`` fast."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> Any:
        module = importlib.import_module(self._name)
        self.__dict__.update(module.__dict__)
        return getattr(module, attr)


pl = _Lazy("polars")

LAYOUTS = (                   # (layout, x column, y column, unit), instrument columns before plain ones:
    ("Xenium", "x_location", "y_location", "um"),          # a MERSCOPE table also has x and y, local to one
    ("MERSCOPE", "global_x", "global_y", "um"),            # field of view, which must never be read as positions
    ("CosMx", "x_global_px", "y_global_px", "px"),
    ("plain", "x_um", "y_um", "um"),
    ("plain", "x", "y", "um"),
)
GENE_COLS = ("feature_name", "gene", "target", "gene_name", "feature", "gene_id")
CELL_COLS = ("cell_id", "cell")
NO_CELL = ("UNASSIGNED", "-1", "", "-1.0", "NaN")   # cell ids that mean "no cell" (-1.0, NaN: a float column)
COSMX_CELL, COSMX_NUMBER, COSMX_FOV = "cell", "cell_id", "fov"   # CosMx numbers cells from 1 within each field of
                              # view (0: no cell), so a cell is its unique ``cell`` name or the pair (fov, cell_ID)
COSMX_LOCAL = ("x_local_px", "y_local_px")
QV_COL = "qv"                 # Xenium quality value
COSMX_UM_PER_PX = 0.12028     # CosMx pixel size when the field of view cannot tell (older public data: 0.18)
COSMX_FOV_OLD, COSMX_FOV_NEW = (5472, 3648, 0.18), (4256, 4256, COSMX_UM_PER_PX)   # field of view (px), pixel (um)
DENSITY_UM2 = (0.03, 200.0)   # plausible transcripts per um2 over the bounding box: whole sections span 0.040-10.6
MAX_POSITION_UM = 1e6        # a position beyond 1 m is damage, not a section
EXTENT_UM = 30000.0           # (632 pretraining sections); a dense 2 mm window holds 22; none is wider than 23,883 um
FILE_NAMES = ("transcripts.parquet", "transcripts.csv.gz", "transcripts.csv", "detected_transcripts.csv",
              "detected_transcripts.csv.gz", "detected_transcripts.parquet")
MOUSE_SYMBOL = re.compile(r"^[A-Z][A-Za-z0-9_.-]*$")   # Gad1, Slc17a7: one capital, then lower case letters
SUBSET_TAG = 4095             # tag of the row hash that ``subset(fraction=)`` draws with (store.hash_uniform)
SUBSET_BATCH = 1_000_000      # rows held in memory at a time by ``subset(fraction=)``


@dataclass
class Transcripts:
    """Transcripts of one section after reading: positions in um, vocabulary rows and vendor cell index (-1: none).

    Example:
        >>> tx = model.read("transcripts.parquet")  # doctest: +SKIP
        >>> tx.n, tx.x[:3], tx.gene[:3]  # doctest: +SKIP
        >>> tx.unmapped  # doctest: +SKIP
    """

    x: np.ndarray
    y: np.ndarray
    gene: np.ndarray
    cell_index: np.ndarray | None
    cell_ids: np.ndarray | None
    n_rows: int
    n_genes: int
    unmapped: dict[str, int] = field(default_factory=dict)   # gene name as written in the table -> transcripts
    source: str = "table"
    n_control: int = 0            # rows dropped as vendor control probes
    n_low_quality: int = 0        # rows dropped below the quality threshold
    n_no_gene: int = 0            # rows dropped because the gene is empty
    notes: list[str] = field(default_factory=list)   # sentences the summary appends (units, mouse symbols)

    @property
    def n(self) -> int:
        """Number of transcripts kept out of the table's ``n_rows`` rows."""
        return int(self.x.shape[0])

    @property
    def n_dropped(self) -> int:
        """Number of table rows that were dropped."""
        return self.n_rows - self.n

    @property
    def extent_um(self) -> tuple[float, float]:
        """Width and height of the bounding box of the positions, in micrometers."""
        return float(self.x.max() - self.x.min()), float(self.y.max() - self.y.min())

    def summary(self) -> str:
        """Return a one-line summary: detected layout and unit, transcripts kept and dropped, genes, cells, extent
        in um, the fraction of transcripts in the vocabulary, and a warning for anything that looks wrong.

        Example:
            >>> tx = model.read("transcripts.parquet")  # doctest: +SKIP
            >>> print(tx.summary())  # doctest: +SKIP
            >>> sorted(tx.unmapped, key=tx.unmapped.get)[-5:]  # doctest: +SKIP
        """
        why = [f"{n:,} {what}" for n, what in ((self.n_control, "control probes"), (self.n_no_gene, "without a gene"),
                                                (self.n_low_quality, "below the quality threshold")) if n]
        head = f"{self.n:,} transcripts" + (f" of {self.n_rows:,} rows ({', '.join(why)} dropped)" if why else "")
        w, h = self.extent_um
        parts = [head, f"{self.n_genes:,} genes"]
        if self.cell_ids is not None:
            parts.append(f"{len(self.cell_ids):,} cells")
        parts.append(f"extent {w:,.0f} x {h:,.0f} um")
        share = 1.0 - sum(self.unmapped.values()) / max(1, self.n)
        text = f"{100 * share:.1f}% of transcripts in the vocabulary"
        if self.unmapped:
            top = ", ".join(sorted(self.unmapped, key=lambda s: -self.unmapped[s])[:3])
            n_out = len(self.unmapped)
            text += f" ({n_out:,} {'name' if n_out == 1 else 'names'} outside it, e.g. {top}; see .unmapped"
            text += "; the names may be identifiers other than gene symbols)" if share < 0.9 else ")"
        parts.append(text)
        return f"{self.source}: " + ", ".join(parts) + "." + "".join(" " + n for n in self.notes)


# ------------------------------------------------------------------------------------------- finding and opening
def find_table(path: Path) -> Path:
    """Return the transcript table of a file or an instrument output folder (including a folder of parquet parts).

    Example:
        >>> from pathlib import Path
        >>> from laminar.io import find_table
        >>> find_table(Path("xenium_output"))  # doctest: +SKIP
    """
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist; check the path (a transcripts file or an output folder)")
    for name in FILE_NAMES:
        for cand in (path / name, path / "outs" / name):
            if cand.exists():
                return cand
    for patterns in (("*tx_file.csv*", "*_transcripts.csv*"), ("region_*/detected_transcripts.csv*",)):
        hits = sorted({h for p in patterns for h in path.glob(p)})
        if len(hits) > 1:
            raise ValueError(f"{path} contains {len(hits)} transcript tables ({', '.join(h.name for h in hits[:4])}"
                             f"{', ...' if len(hits) > 4 else ''}); pass the one you want as a file")
        if hits:
            return hits[0]
    if any(path.glob("*.parquet")):
        return path
    raise FileNotFoundError(f"no transcript table in {path}; expected one of {', '.join(FILE_NAMES)}, a CosMx "
                            f"*_tx_file.csv, a MERSCOPE region_*/detected_transcripts.csv or parquet parts")


@dataclass
class Source:
    """Table to scan: its name for messages, its kind and, for a csv, the separator and decimal mark."""

    name: str
    kind: str                     # "parquet" | "csv" | "frame"
    paths: list[Path] = field(default_factory=list)
    sep: str = ","
    decimal_comma: bool = False
    frame: pl.LazyFrame | None = None

    def lazy(self) -> pl.LazyFrame:
        """Return a lazy frame over the table."""
        if self.frame is not None:
            return self.frame
        if self.kind == "parquet":
            return pl.scan_parquet([str(p) for p in self.paths])
        return pl.scan_csv(self.paths[0], separator=self.sep, decimal_comma=self.decimal_comma,
                           infer_schema_length=10000, encoding="utf8-lossy", truncate_ragged_lines=True)


def _head(path: Path, size: int = 65536) -> bytes:
    """Return the first bytes of a file, decompressed if it is gzip-compressed."""
    with open(path, "rb") as fh:
        raw = fh.read(size)
    if raw[:2] == b"\x1f\x8b":
        try:
            with gzip.open(path, "rb") as gz:
                return gz.read(size)
        except (OSError, EOFError) as exc:
            raise ValueError(f"{path}: the gzip file is damaged or cut short; download or copy it again") from exc
    return raw


def _open(data: Any) -> Source:
    """Classify an input: a polars or pandas frame, a file (by its content, not its extension) or a folder."""
    if not isinstance(data, (str, os.PathLike)):
        kind = type(data).__module__.split(".")[0]      # by module name: pandas and dask are never imported here
        if kind == "polars" and hasattr(data, "lazy"):
            return Source("the table", "frame", frame=data.lazy())
        if not hasattr(data, "columns") or not (hasattr(data, "iloc") or hasattr(data, "npartitions")):
            raise TypeError(f"expected a path, a pandas, polars or dask DataFrame, not {type(data).__name__}; "
                            f"give the transcripts table (columns x, y, gene)")
        if data.columns.has_duplicates:
            raise ValueError("the table: the DataFrame has two columns with the same name; rename one")
        if hasattr(data, "npartitions"):
            return Source("the table", "frame", frame=_dask_frame(data).lazy())
        return Source("the table", "frame", frame=_polars(data).lazy())
    path = find_table(Path(data).expanduser())
    if path.is_dir():
        return Source(str(path), "parquet", paths=sorted(path.glob("*.parquet")) or sorted(path.glob("**/*.parquet")))
    if path.stat().st_size == 0:
        raise ValueError(f"{path}: the file is empty (0 bytes); download or copy it again")
    head = _head(path)
    if head[:4] == b"PAR1":
        with open(path, "rb") as fh:
            fh.seek(-4, 2)
            if fh.read(4) != b"PAR1":
                raise ValueError(f"{path}: the parquet file is cut short (it does not end with the parquet marker); "
                                 f"download or copy it again")
        return Source(str(path), "parquet", paths=[path])
    if head[:2] == b"PK":
        what = ("an Excel workbook; export the sheet as CSV" if path.suffix.lower() in (".xlsx", ".xls")
                else "a zip archive; unzip it and pass the table inside")
        raise ValueError(f"{path}: the file is {what}")
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raise ValueError(f"{path}: the file is saved as UTF-16; save it again as UTF-8 text (CSV UTF-8)")
    if b"\x00" in head:
        raise ValueError(f"{path}: the file contains binary data (it starts with {head[:8]!r}), neither a parquet nor "
                         f"a csv table; check that the download is complete and that this is the transcripts table")
    first = head.decode("utf-8", errors="replace").lstrip("﻿").split("\n", 1)[0].rstrip("\r")
    if first.lstrip().startswith(("<", "{", "[")):
        raise ValueError(f"{path}: the file is a web page or a JSON document (it starts with {first[:30]!r}), not a "
                         f"table, usually because a download failed; download it again")
    sep = max(",\t;|", key=first.count) if any(s in first for s in ",\t;|") else ","
    names = next(csv.reader([first], delimiter=sep), [])
    dup = next((n for n in names if names.count(n) > 1), None)
    if dup is not None:
        raise ValueError(f"{path}: the header names the column '{dup}' more than once; remove or rename one")
    lines = head.decode("utf-8", errors="replace").split("\n")
    return Source(str(path), "csv", paths=[path], sep=sep,
                  decimal_comma=sep == ";" and len(lines) > 1 and re.search(r"\d,\d", lines[1]) is not None)


def _polars(frame: Any) -> pl.DataFrame:
    """Convert a pandas frame to polars, with categorical columns as text."""
    out = pl.from_pandas(frame)
    cats = [n for n, d in out.schema.items() if d in (pl.Categorical, pl.Enum) or isinstance(d, pl.Enum)]
    return out.with_columns(pl.col(cats).cast(pl.Utf8)) if cats else out


def _dask_frame(data: Any) -> pl.DataFrame:
    """Read a dask frame one partition at a time: each partition is computed, reduced to the columns the reader
    uses and appended. Peak memory is one partition plus those columns for the whole table (which the reader keeps
    anyway), never all columns of all partitions at once."""
    c = detect_columns([str(col) for col in data.columns], "the table")
    keep = list(dict.fromkeys(v for k, v in c.items() if k not in ("layout", "unit") and v))
    parts = []
    for i in range(data.npartitions):
        part = _polars(data.get_partition(i).compute()[keep])
        if part.height:
            parts.append(part)
    if not parts:
        return _polars(data._meta[keep])
    return pl.concat(parts, how="vertical_relaxed")


@contextmanager
def _reading(name: str) -> Iterator[None]:
    """Turn a library error raised while reading ``name`` into one sentence that names the file and the fix."""
    try:
        yield
    except FileNotFoundError:
        raise
    except (pl.exceptions.PolarsError, OSError, EOFError) as exc:
        text = str(exc).strip()
        line = text.splitlines()[0][:200] if text else type(exc).__name__
        if any(k in text.lower() for k in ("end of file", "par1", "out of specification", "corrupt")):
            what = "the file is damaged or cut short"
        else:
            what = f"the table cannot be read ({line})"
        raise ValueError(f"{name}: {what}; download or copy it again, or save it as a complete CSV or parquet "
                         f"file") from exc


def _not_a_number(src: Source, columns: list[str]) -> str | None:
    """Locate a non-numeric value in ``columns`` of a csv (None if there is none, or if the table is not a csv)."""
    if src.kind != "csv":
        return None
    raw = pl.scan_csv(src.paths[0], separator=src.sep, infer_schema=False, encoding="utf8-lossy",
                      truncate_ragged_lines=True).with_row_index("_row")
    for col in columns:
        value = pl.col(col)
        bad = raw.filter(value.cast(pl.Float64, strict=False).is_null() & (value.str.strip_chars() != "")
                         ).head(1).collect()
        if bad.height:
            return (f"row {int(bad['_row'][0]) + 1} of column '{col}' holds '{str(bad[col][0])[:40]}', which is not "
                    f"a number (a header line repeated after joining files? remove it)")
    return None


# ------------------------------------------------------------------------------------------- columns and units
def detect_columns(columns: list[str], name: str = "the table") -> dict[str, str | None]:
    """Detect the layout of a table and its columns: x, y, their unit, gene, and optionally cell id, fov and qv.

    Example:
        >>> from laminar.io import detect_columns
        >>> found = detect_columns(["global_x", "global_y", "x", "y", "fov", "gene"])
        >>> found["layout"], found["x"], found["y"]
        ('MERSCOPE', 'global_x', 'global_y')
    """
    by: dict[str, str] = {}
    for col in columns:
        by.setdefault(str(col).strip().lower(), col)
    layout = next((entry for entry in LAYOUTS if entry[1] in by and entry[2] in by), None)
    gene = next((c for c in GENE_COLS if c in by), None)
    if layout is None or gene is None:
        shown = [str(c).strip()[:40] for c in columns[:15]] + (["..."] if len(columns) > 15 else [])
        local = ("; the table has only per-field-of-view positions (x_local_px, y_local_px), the section positions "
                 "x_global_px, y_global_px are needed") if COSMX_LOCAL[0] in by and layout is None else ""
        pairs = " or ".join(f"({x}, {y})" for _, x, y, _ in LAYOUTS)
        raise ValueError(f"{name}: cannot find the transcript columns: found {shown}; expected positions named "
                         f"{pairs} and a gene column named one of {list(GENE_COLS)}{local}; rename the columns "
                         f"in the table")
    found: dict[str, str | None] = {"layout": layout[0], "x": by[layout[1]], "y": by[layout[2]], "unit": layout[3],
                                    "gene": by[gene], "qv": by.get(QV_COL), "cell": None, "cell_number": None,
                                    "fov": None, "x_local": by.get(COSMX_LOCAL[0]), "y_local": by.get(COSMX_LOCAL[1])}
    if layout[0] == "CosMx":
        found.update(cell=by.get(COSMX_CELL), cell_number=by.get(COSMX_NUMBER), fov=by.get(COSMX_FOV))
    else:
        found["cell"] = next((by[c] for c in CELL_COLS if c in by), None)
    return found


def _pixel_size(lf: pl.LazyFrame, c: dict[str, str | None], pixel_um: float | None) -> tuple[float, str]:
    """Return micrometers per position unit and its description for the summary line: ``pixel_um`` when given,
    for CosMx the size detected from the largest local pixel coordinates (one field of view), else 1."""
    if pixel_um is not None:
        if not (np.isfinite(pixel_um) and pixel_um > 0):
            raise ValueError(f"pixel_um must be a positive number of micrometers per pixel, not {pixel_um!r}")
        return float(pixel_um), f"at {pixel_um:g} um per pixel (pixel_um)"
    if c["unit"] != "px":
        return 1.0, ""
    if c["x_local"] and c["y_local"]:
        mx, my = lf.select(pl.col(c["x_local"]).max(), pl.col(c["y_local"]).max()).collect().row(0)
        old, new = COSMX_FOV_OLD, COSMX_FOV_NEW
        found = None
        if my is not None and mx is not None:
            if my > old[1] * 1.01 and max(mx, my) <= new[0] * 1.01:
                found = new
            elif new[0] * 1.01 < mx <= old[0] * 1.01 and my <= old[1] * 1.01:
                found = old
        if found:
            w, h, size = found
            return size, f"at {size:g} um per pixel (detected from the {w} x {h} px field of view)"
    return COSMX_UM_PER_PX, (f"at {COSMX_UM_PER_PX:g} um per pixel (assumed: the field of view size does not tell the "
                             f"instrument; pass pixel_um= if that is wrong)")


def _cell(c: dict[str, str | None]) -> tuple[pl.Expr, pl.Expr] | None:
    """Return expressions for each row's cell id and whether it has no cell; None without a cell column."""
    if c["layout"] == "CosMx":
        number = n = None
        if c["cell_number"] is not None:
            n = pl.col(c["cell_number"]).cast(pl.Float64, strict=False)
            number = n.cast(pl.Int64, strict=False).cast(pl.Utf8)
        if c["cell"] is not None:
            key = pl.col(c["cell"]).cast(pl.Utf8)
        elif number is not None:
            key = number if c["fov"] is None else pl.concat_str([pl.col(c["fov"]).cast(pl.Utf8), number], separator="_")
        else:
            return None
        none = key.str.ends_with("_0") if n is None else (n == 0)
        return key, none.fill_null(True) | key.is_null()
    if c["cell"] is None:
        return None
    key = pl.col(c["cell"]).cast(pl.Utf8)
    return key, key.is_null() | key.is_in(NO_CELL)


# ------------------------------------------------------------------------------------------- reading
def read_transcripts(data: str | Path | Any, vocab: Vocabulary, min_qv: float = DataConfig.min_qv,
                     pixel_um: float | None = None) -> Transcripts:
    """Read a transcript table and map its genes to a model vocabulary.

    The table can be a file, an instrument output folder, or a pandas, polars or dask DataFrame. Set ``pixel_um``
    when positions are in pixels of this size (in micrometers), for any layout. None means micrometers, except for
    CosMx, whose pixel size is detected from the field of view.

    Args:
        data: file, instrument output folder, or a pandas, polars (DataFrame or LazyFrame) or dask DataFrame.
        vocab: model vocabulary, ``model.vocab``.
        min_qv: rows with a quality value below this threshold are dropped (default 20).
        pixel_um: pixel size in micrometers when positions are in pixels; None for micrometers.

    Example:
        >>> from laminar import Laminar, read_transcripts
        >>> vocab = Laminar.from_pretrained("Elihei/laminar-b").vocab  # doctest: +SKIP
        >>> print(read_transcripts("transcripts.parquet", vocab, pixel_um=0.2125).summary())  # doctest: +SKIP
    """
    src = _open(data)
    name = src.name
    with _reading(name):
        lf = src.lazy()
        schema = lf.collect_schema()
        c = detect_columns(schema.names(), name)
        _check_types(lf, schema, c, name, min_qv)
        n_rows = int(lf.select(pl.len()).collect().item())
        if n_rows == 0:
            raise ValueError(f"{name} has no rows; pass the transcript table")
        scale, how = _pixel_size(lf, c, pixel_um)
        try:
            return _read(lf, c, vocab, name, n_rows, min_qv, scale, how)
        except pl.exceptions.PolarsError as exc:
            bad = _not_a_number(src, [c["x"], c["y"]])
            if bad is None:
                raise
            raise ValueError(f"{name}: {bad}") from exc


def _check_types(lf: pl.LazyFrame, schema: pl.Schema, c: dict[str, str | None], name: str, min_qv: float) -> None:
    """Reject a numeric gene column or a text quality column, naming the values found."""
    gene, qv = c["gene"], c["qv"]
    if schema[gene].is_numeric():
        values = ", ".join(str(v) for v in lf.select(pl.col(gene).drop_nulls().head(3)).collect()[gene].to_list())
        raise ValueError(f"{name}: column '{gene}' contains numbers ({values}, ...), not gene symbols; the model "
                         f"expects HGNC gene symbols such as CD3E in that column")
    if qv is not None and schema[qv] in (pl.Utf8, pl.Categorical):
        values = ", ".join(repr(v) for v in lf.select(pl.col(qv).drop_nulls().head(2)).collect()[qv].to_list())
        raise ValueError(f"{name}: column '{qv}' contains text ({values}); expected the numeric quality value "
                         f"(rows below {min_qv:g} are dropped); remove or convert the column")


def _read(lf: pl.LazyFrame, c: dict[str, str | None], vocab: Vocabulary, name: str, n_rows: int, min_qv: float,
          scale: float, how: str) -> Transcripts:
    """Count gene names once, select the rows to drop, then collect positions, genes and cells in table order."""
    raw = pl.col(c["gene"]).cast(pl.Utf8).str.strip_chars()
    ok = pl.lit(True) if c["qv"] is None else (pl.col(c["qv"]) >= min_qv).fill_null(False)
    xy = [pl.col(c["x"]).cast(pl.Float64), pl.col(c["y"]).cast(pl.Float64)]
    placed = (xy[0].is_finite() & xy[1].is_finite()).fill_null(False)
    counts = lf.group_by(raw.alias("symbol"), ok.alias("ok"), placed.alias("placed")).len().collect()
    n_low = n_none = n_ctl = n_lost = 0
    seen: dict[str, int] = {}
    for symbol, good, has_xy, n in counts.iter_rows():
        if not has_xy:
            n_lost += n
        elif not good:
            n_low += n
        elif not symbol:
            n_none += n
        elif is_control(symbol):
            n_ctl += n
        else:
            seen[symbol] = seen.get(symbol, 0) + n
    if n_lost:
        first = int(lf.with_row_index("_row").filter(~placed).head(1).collect()["_row"][0]) + 1
        raise ValueError(f"{name}: {n_lost:,} of the {n_rows:,} rows have a missing or non-finite position in "
                         f"columns {c['x']}, {c['y']} (the first is row {first}); remove those rows, or download "
                         f"the file again if it was cut short")
    if not seen:
        raise ValueError(f"{name}: no transcripts left after dropping {n_ctl:,} control probes, {n_none:,} rows "
                         f"without a gene and {n_low:,} rows with qv below {min_qv:g}; check the gene and qv columns")
    symbols = sorted(seen)
    rows = vocab.rows(symbols)
    unmapped = {s: seen[s] for s, r in zip(symbols, rows) if r == vocab.unk}
    if sum(unmapped.values()) == sum(seen.values()):
        top = ", ".join(sorted(seen, key=lambda s: -seen[s])[:3])
        raise ValueError(f"{name}: none of the {len(symbols):,} gene names in column '{c['gene']}' (first: {top}) is "
                         f"in the vocabulary; the model expects HGNC gene symbols such as CD3E "
                         f"(not Ensembl ids or codes); model.vocab.genes lists the known symbols")
    gene = raw.fill_null("").replace_strict(symbols, rows.tolist(), default=-1, return_dtype=pl.Int32)
    kept = lf.filter(ok & (gene >= 0))
    columns = [(xy[0] * scale).cast(pl.Float32).alias("x"), (xy[1] * scale).cast(pl.Float32).alias("y"),
               gene.alias("gene")]
    cell_ids = None
    if _cell(c) is not None:
        key, none = _cell(c)
        cell = pl.when(none).then(None).otherwise(key)
        ids = kept.select(cell.alias("cell")).drop_nulls().unique().collect()["cell"].sort()
        if len(ids):
            cell_ids = ids.to_numpy().astype(str)
            columns.append(cell.replace_strict(ids, pl.int_range(len(ids), dtype=pl.Int32, eager=True), default=-1,
                                               return_dtype=pl.Int32).fill_null(-1).alias("cell"))
    df = kept.select(*columns).collect()
    xs, ys = df["x"].to_numpy(), df["y"].to_numpy()
    reach = max(np.abs(xs).max(), np.abs(ys).max())
    if reach > MAX_POSITION_UM:
        raise ValueError(f"{name}: the positions in columns {c['x']}, {c['y']} reach {reach:.3g} um, which no section "
                         f"has (usually the file was damaged in transfer: download it again; if the unit is not "
                         f"micrometers, pass pixel_um=)")
    source = f"{c['layout']} table, coordinates from {c['x'].strip()}, {c['y'].strip()}" + (f" {how}" if how else "")
    tx = Transcripts(xs, ys, df["gene"].to_numpy(), None if cell_ids is None else df["cell"].to_numpy(), cell_ids,
                     n_rows, len({int(r) for r in rows if r != vocab.unk}), unmapped, source, n_ctl, n_low, n_none)
    _notes(tx, symbols)
    if cell_ids is not None and c["layout"] != "CosMx" and lf.collect_schema()[c["cell"]].is_float():
        tx.notes.append(f"The cell ids in column {c['cell']} are floating point numbers: ids above 2**53 (MERSCOPE ids "
                        f"have 19 digits) lose digits and different cells can share one id; read the column as "
                        f"integers or text.")
    return tx


def _notes(tx: Transcripts, symbols: list[str]) -> None:
    """Append notes about this table to ``tx.notes``: implausible units, mouse gene names."""
    w, h = tx.extent_um
    density = tx.n / max(w * h, 1e-9)
    if tx.n >= 1000 and (not DENSITY_UM2[0] <= density <= DENSITY_UM2[1] or max(w, h) > EXTENT_UM):
        tx.notes.append(f"The positions look implausible for micrometers ({density:.3g} transcripts per um2 over "
                        f"{w:,.0f} x {h:,.0f} um; whole pretraining sections have 0.04 to 11): if they are in pixels, "
                        f"pass pixel_um= the size of one pixel in um (Xenium 0.2125, CosMx 0.12028 or 0.18).")
    if len(symbols) >= 5 and np.mean([bool(MOUSE_SYMBOL.match(s)) and s != s.upper() for s in symbols]) > 0.5:
        tx.notes.append("The gene names look like mouse symbols and were matched to the human symbol of the same name.")


# ------------------------------------------------------------------------------------------- sub-setting
def subset(path: str | Path, out: str | Path, box: tuple[float, float, float, float] | None = None,
           fraction: float | None = None, seed: int = 0, pixel_um: float | None = None) -> Path:
    """Write a spatial window, a random fraction of rows, or both, of a large transcript table to a parquet file.

    ``box`` (x0, y0, x1, y1 in um) selects the window and ``fraction`` the share of rows. A row is kept when the hash
    of its row number and ``seed`` is below ``fraction``, so the same table and ``seed`` give the same rows on every
    machine. The table is streamed in batches, so only one batch is in memory at a time, and parquet row groups that
    lie outside ``box`` are skipped.

    Args:
        path: transcript table, a file or an instrument output folder.
        out: parquet file to write.
        box: (x0, y0, x1, y1) in um; rows with x0 <= x < x1 and y0 <= y < y1 are kept.
        fraction: fraction of rows to keep, in (0, 1].
        seed: random seed for the row selection by ``fraction``.
        pixel_um: pixel size in micrometers when positions are in pixels; None for micrometers.

    Example:
        >>> import laminar
        >>> laminar.subset("atera/transcripts.parquet", "window.parquet", box=(0, 0, 2048, 2048))  # doctest: +SKIP
        >>> laminar.subset("atera/transcripts.parquet", "tenth.parquet", fraction=0.1, seed=1)  # doctest: +SKIP
    """
    if box is None and fraction is None:
        raise ValueError("give box=(x0, y0, x1, y1), fraction= or both")
    if fraction is not None and not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], not {fraction}")
    src, out = _open(path), Path(out)
    if src.kind == "frame":
        raise TypeError("subset needs the path of a table, not a DataFrame")
    with _reading(src.name):
        lf = src.lazy()
        c = detect_columns(lf.collect_schema().names(), src.name)
        scale, _ = _pixel_size(lf, c, pixel_um)
        if fraction is None:
            x, y = pl.col(c["x"]).cast(pl.Float64) * scale, pl.col(c["y"]).cast(pl.Float64) * scale
            lf.filter((x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])).sink_parquet(out)
        else:
            _stream(src, c, out, box, fraction, seed, scale)
    return out


def _batches(src: Source, c: dict[str, str | None], box: tuple | None, scale: float) -> Iterator[tuple[int, Any]]:
    """Yield (first row number, pyarrow batch) over the table in order. Parquet row groups whose x, y range lies
    outside ``box`` are skipped, but their rows are still counted."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq
    offset = 0
    if src.kind == "parquet":
        for path in src.paths:
            pf = pq.ParquetFile(path)
            names = pf.schema_arrow.names
            for g in range(pf.num_row_groups):
                meta = pf.metadata.row_group(g)
                if box is not None and not _overlaps(meta, names, c, box, scale):
                    offset += meta.num_rows
                    continue
                for batch in pf.iter_batches(batch_size=SUBSET_BATCH, row_groups=[g]):
                    yield offset, batch
                    offset += batch.num_rows
        return
    types = {n: pa.float64() if t.is_float() else pa.int64() if t.is_integer() else pa.string()
             for n, t in src.lazy().collect_schema().items()}
    gz = open(src.paths[0], "rb").read(2) == b"\x1f\x8b"
    stream = pa.CompressedInputStream(pa.OSFile(str(src.paths[0])), "gzip") if gz else str(src.paths[0])
    reader = pacsv.open_csv(stream, read_options=pacsv.ReadOptions(block_size=SUBSET_BATCH * 40),
                            parse_options=pacsv.ParseOptions(delimiter=src.sep),
                            convert_options=pacsv.ConvertOptions(column_types=types))
    for batch in reader:
        yield offset, batch
        offset += batch.num_rows


def _overlaps(meta: Any, names: list[str], c: dict[str, str | None], box: tuple, scale: float) -> bool:
    """Return False when the row group's statistics show that no row lies in ``box``."""
    for col, lo, hi in ((c["x"], box[0], box[2]), (c["y"], box[1], box[3])):
        stats = meta.column(names.index(col)).statistics
        if stats is not None and stats.has_min_max:
            try:
                if float(stats.max) * scale < lo or float(stats.min) * scale >= hi:
                    return False
            except (TypeError, ValueError):
                return True
    return True


def _stream(src: Source, c: dict[str, str | None], out: Path, box: tuple | None, fraction: float, seed: int,
            scale: float) -> None:
    """Write the rows with ``hash_uniform(row) < fraction`` that lie inside ``box``, one batch at a time."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    partial = out.with_name(f".{out.name}.partial")
    writer = None
    try:
        for offset, batch in _batches(src, c, box, scale):
            if writer is None:
                writer = pq.ParquetWriter(partial, batch.schema)
            rows = np.arange(offset, offset + batch.num_rows, dtype=np.uint64)
            keep = hash_uniform(rows, 0, SUBSET_TAG, seed) < fraction
            if box is not None:
                x = pc.multiply(pc.cast(batch.column(c["x"]), pa.float64()), scale).to_numpy(zero_copy_only=False)
                y = pc.multiply(pc.cast(batch.column(c["y"]), pa.float64()), scale).to_numpy(zero_copy_only=False)
                keep &= (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
            writer.write_table(pa.Table.from_batches([batch.filter(pa.array(keep))]))
        if writer is None:
            raise ValueError(f"{src.name}: no row of the table lies in the box; check the box and the unit of the "
                             f"positions (pixel_um=)" if box is not None else f"{src.name} has no rows")
        writer.close()
        writer = None
        os.replace(partial, out)
    except pa.ArrowInvalid as exc:
        raise ValueError(f"{src.name}: a value could not be read as the type of its column in the first rows "
                         f"({str(exc).splitlines()[0][:150]}); fix that value, or convert the table to parquet") \
            from exc
    finally:
        if writer is not None:
            writer.close()
        partial.unlink(missing_ok=True)
