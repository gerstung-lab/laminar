# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Command line ``laminar embed`` for whole-section inference (Appendix C.10; the command itself is not in the
paper)."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import LATTICE_UM, OFFSETS, PLACEMENTS
from .hub import HUB_ID


def embed_main(argv: list[str] | None = None) -> int:
    """``laminar embed INPUT``: embed a section and write its field, cells and bins.

    Example:
        >>> from laminar.cli import embed_main
        >>> embed_main(["transcripts.parquet", "--out", "out"])  # doctest: +SKIP
        0
    """
    p = argparse.ArgumentParser(prog="laminar embed", description="Embed a section with a pretrained Laminar model.")
    p.add_argument("input", type=Path, help="10x Xenium or Atera output, or a table with x, y (um) and gene columns")
    p.add_argument("--out", type=Path, default=Path("laminar_out"), help="output folder (default: laminar_out)")
    p.add_argument("--model", default=HUB_ID, help=f"Hub id or local model folder (default: {HUB_ID})")
    p.add_argument("--bins", type=float, default=16.0, help="bin size of bins.h5ad in um (default: 16)")
    p.add_argument("--lattice-um", type=float, default=None,
                   help="bin size (um) of the sums stored in the field (default: chosen from the section, "
                        f"{LATTICE_UM:g} for a section and 4 or 2 for a small, dense window)")
    p.add_argument("--vectors", action="store_true", help="also write the per-transcript vectors (vectors.npy)")
    p.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16",
                   help="bfloat16 (default): autocast on a GPU, as in the paper")
    p.add_argument("--passes", type=int, default=None, metavar="N",
                   help="passes per dense window (default: as many as needed to give every transcript a vector; "
                        "1: one pass per window, as in the paper (Appendix C.10))")
    p.add_argument("--offsets", type=int, default=OFFSETS, choices=PLACEMENTS,
                   help=f"number of window-grid placements to average the field over; run time grows in proportion "
                        f"(default: {OFFSETS}). 1: a single placement, as in the paper (Appendix C.10), "
                        "the fastest setting")
    p.add_argument("--pixel-um", type=float, default=None,
                   help="pixel size in um when positions are in pixels (default: inferred from the file layout)")
    p.add_argument("--device", default=None, help="torch device (default: cuda when available)")
    a = p.parse_args(argv)
    if not a.input.exists():
        p.error(f"input {str(a.input)!r} does not exist")
    from .model import Laminar
    model = Laminar.from_pretrained(a.model, device=a.device)
    tx = model.read(a.input, a.pixel_um)
    a.out.mkdir(parents=True, exist_ok=True)
    field = model.embed(tx, lattice_um=a.lattice_um,
                        vectors=a.out / "vectors.npy" if a.vectors else None, precision=a.precision, passes=a.passes,
                        offsets=a.offsets)
    field.save(a.out / "field.npz")
    field.query(bins=a.bins).write_h5ad(a.out / "bins.h5ad")
    if field.cell_index is not None:
        field.query(by="cell_id").write_h5ad(a.out / "cells.h5ad")
    print(f"[laminar] {field}\n[laminar] wrote {a.out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``laminar`` command.

    Example:
        >>> from laminar.cli import main
        >>> main(["embed", "transcripts.parquet"])  # doctest: +SKIP
        0
    """
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {"embed": embed_main}
    if args and args[0] in ("-V", "--version"):
        from . import __version__
        print(f"laminar {__version__}")
        return 0
    if not args or args[0] not in commands:
        usage = ("usage: laminar embed INPUT [options] | laminar --version\n\n"
                 "Laminar computes tissue embedding fields for imaging-based spatial transcriptomics.\n\n"
                 "commands:\n  embed  embed a section with a pretrained model and write its field, bins and cells\n\n"
                 "Run 'laminar embed --help' to list its options.")
        if args and args[0] not in ("-h", "--help"):
            usage = f"laminar: unknown command {args[0]!r}\n{usage}"
        print(usage, file=sys.stdout if args and args[0] in ("-h", "--help") else sys.stderr)
        return 0 if args and args[0] in ("-h", "--help") else 2
    return commands[args[0]](args[1:])
