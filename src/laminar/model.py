# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The public model class: load released weights and embed a section into a tissue embedding field (Sections 2.1
and 2.2)."""
from __future__ import annotations

import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import OFFSETS, Config
from .encoder import Encoder
from .field import Field, default_lattice
from .hub import HUB_ID, load_folder
from .inference import SectionEncoder, placements
from .io import Transcripts, read_transcripts
from .store import Store
from .vocab import Vocabulary

GPU_GB = 13   # peak GPU memory (GB) of a window at the cap with bfloat16 on an L40S: 12.4 allocated, 13.5 reserved


def default_device() -> str:
    """Return the default device: a CUDA GPU if one is available, else the CPU.

    Example:
        >>> from laminar.model import default_device
        >>> default_device() in ("cuda", "cpu")
        True
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


MPS_WARNING = ("Laminar runs on CUDA GPUs and on the CPU. On the Apple GPU (mps) its results differ from the CPU's: "
               'pass device="cpu".')


def _resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Return ``device`` as a torch device, or ``default_device()`` when it is None. Requesting an Apple GPU ("mps",
    "mps:0" or ``torch.device("mps")``) issues a ``UserWarning`` before anything is moved."""
    dev = torch.device(device or default_device())
    if dev.type == "mps":
        warnings.warn(MPS_WARNING, UserWarning, stacklevel=3)
    return dev


class Laminar:
    """Pretrained Laminar encoder with its gene vocabulary and color map.

    Example:
        >>> from laminar import Laminar
        >>> model = Laminar.from_pretrained("Elihei/laminar-b")  # doctest: +SKIP
        >>> field = model.embed("transcripts.parquet")  # doctest: +SKIP
        >>> cells = field.query(by="cell_id")  # doctest: +SKIP
    """

    def __init__(self, encoder: Encoder, config: Config, vocab: Vocabulary,
                 color_map: dict[str, np.ndarray] | None = None, device: str | torch.device | None = None,
                 info: dict[str, str] | None = None) -> None:
        self.device = _resolve_device(device)
        self.encoder = encoder.to(self.device).eval()
        self.config, self.vocab, self.color_map = config, vocab, color_map
        self.info = dict(info or {})   # the model id (Hub id or folder name) and the weights version

    @classmethod
    def from_pretrained(cls, name: str | Path = HUB_ID, device: str | torch.device | None = None) -> Laminar:
        """Load released weights from a Hugging Face Hub id or a local model folder.

        The model is placed on ``device``, by default a CUDA GPU if one is available, else the CPU.

        Args:
            name: Hugging Face Hub id (default ``Elihei/laminar-b``) or path to a local model folder.
            device: torch device. None selects a CUDA GPU if one is available, else the CPU.

        Example:
            >>> from laminar import Laminar
            >>> model = Laminar.from_pretrained("Elihei/laminar-b")  # doctest: +SKIP
            >>> model.config.model.d  # doctest: +SKIP
            1024
        """
        parts = load_folder(name)
        cfg = Config.from_dict({k: v for k, v in parts["config"].items() if k in Config.sections()})
        vocab = Vocabulary(parts["vocab"], parts["aliases"])
        enc = Encoder(len(vocab), cfg)
        enc.load_state_dict(parts["encoder"], strict=True)
        model_id = str(name) if not Path(str(name)).expanduser().is_dir() else Path(str(name)).resolve().name
        info = {"model": model_id, "weights_version": str(parts["config"].get("weights_version", ""))}
        return cls(enc, cfg, vocab, parts["color_map"], device, info)

    def read(self, data: str | Path | Any, pixel_um: float | None = None) -> Transcripts:
        """Read a transcript table and map its genes to the model vocabulary, without encoding it.

        The table can be a path, a pandas DataFrame, a polars DataFrame or LazyFrame, or a dask DataFrame. Set
        ``pixel_um`` when positions are in pixels of this size (in micrometers). Leave it unset for instrument
        outputs: the unit is inferred from the file layout, and the printed summary line reports it.

        Args:
            data: 10x Xenium or Atera output (file or folder), any table with x, y in micrometers and a gene
                column, or a pandas, polars (DataFrame or LazyFrame) or dask DataFrame.
            pixel_um: pixel size in micrometers when positions are in pixels. None infers the unit from the
                layout.

        Example:
            >>> tx = model.read("transcripts.parquet")  # doctest: +SKIP
            >>> print(tx.summary())  # doctest: +SKIP
            >>> tx.unmapped  # doctest: +SKIP
        """
        return read_transcripts(data, self.vocab, self.config.data.min_qv, pixel_um)

    def embed(self, data: str | Path | Any, lattice_um: float | None = None, vectors: str | Path | None = None,
              precision: str = "bfloat16", passes: int | None = None, offsets: int = OFFSETS,
              verbose: bool = True, progress: Callable[[float, str], None] | None = None) -> Field:
        """Embed a section and return its tissue embedding field.

        Every transcript is encoded as a unit vector, and the vectors are summed into the returned :class:`Field`.
        ``data`` is a 10x Xenium or Atera output (file or folder), any table with x, y in micrometers and a gene
        column, or the result of :meth:`read`.

        ``lattice_um`` is the bin size (um) at which the field stores its regional states S(A). Every query result
        records it in ``uns["laminar"]["embed"]["lattice_um"]``. The default (None) is 8 um for a section, 4 um
        for a window whose longer side is under 800 um, and 2 um for one under 400 um. Finer bins are used only
        while they contain at least 8 transcripts on average (:func:`laminar.field.default_lattice`). An explicit
        value always takes precedence.

        ``vectors`` is the path of an ``.npy`` file that receives the per-transcript vectors (float16, in input
        row order); without it, only the sums are kept. ``precision`` is ``"bfloat16"`` (autocast on a CUDA GPU,
        as in the paper; float32 on a CPU) or ``"float32"``.

        With ``passes=None`` every transcript gets a vector: a window with more than 400,000 transcripts is encoded
        in as many passes as needed. ``passes=1`` encodes a section as the paper does (Appendix C.10 of
        arXiv:2612.12003): one pass per window, over a random subset of 400,000 transcripts where a window holds more.

        ``offsets`` (1, 4, 8 or 16) averages the field over that many placements of the window grid and multiplies
        the run time by the same factor. Four placements are offset in steps of 32 um along x and y, and eight (the
        default) in steps of 16 um, which smooths the field across tile borders. A transcript's vector is the mean
        of its unit vectors over the placements that encoded it (not renormalized), and every sum is a sum of these
        means. ``offsets=1`` uses a single placement, as the paper does (Appendix C.10 of the paper), and is the
        fastest setting.

        ``verbose`` prints the table's summary line and the progress. ``progress`` is called after every pass with
        the fraction of work done (0 to 1) and the pass name, so you can drive your own progress bar.

        Args:
            data: 10x Xenium or Atera output (file or folder), any table with x, y in micrometers and a gene
                column, or the result of :meth:`read`.
            lattice_um: bin size (um) of the stored sums. None selects 8, 4 or 2 um based on the section.
            vectors: path of an ``.npy`` file for one float16 vector per transcript. None keeps only the sums.
            precision: ``"bfloat16"`` (autocast on a CUDA GPU, float32 elsewhere) or ``"float32"``.
            passes: None gives every transcript a vector; 1 encodes each window in one pass, as in the paper.
            offsets: number of window-grid placements to average over: 1, 4, 8 (default) or 16.
            verbose: print the table's summary line and the progress.
            progress: function called after every pass with the fraction of work done and the pass name.

        Example:
            >>> field = model.embed("transcripts.parquet")  # doctest: +SKIP
            >>> print(field)  # doctest: +SKIP
            >>> cells = field.query(by="cell_id")  # doctest: +SKIP
        """
        if precision not in ("bfloat16", "float32"):
            raise ValueError(f"precision must be 'bfloat16' or 'float32', not {precision!r}")
        if passes is not None and (not isinstance(passes, int) or passes < 1):
            raise ValueError(f"passes must be None (every transcript gets a vector) or a positive integer "
                             f"(1 encodes a section as the paper does), not {passes!r}")
        tx = data if isinstance(data, Transcripts) else self.read(data)
        if verbose:
            print(f"[laminar] {tx.summary()}", flush=True)
        store, order = Store.from_arrays(tx.x, tx.y, tx.gene)
        run_precision = precision if self.device.type == "cuda" else "float32"   # bfloat16 runs on CUDA only
        lattice_um = default_lattice(tx.x, tx.y) if lattice_um is None else lattice_um
        field = Field(tx.x, tx.y, tx.cell_index, tx.cell_ids, lattice_um, self.config.model.d, vectors,
                      {"n_rows": tx.n_rows, "passes": passes, "offsets": offsets, "precision": run_precision,
                       "lattice_um": lattice_um})
        field.color_map = self.color_map
        encoders = [SectionEncoder(self.encoder, store, self.config, self.device, precision == "bfloat16", passes, o)
                    for o in placements(offsets)]
        times = None
        if offsets > 1 and passes is not None:   # a dense window leaves a transcript out of some placements:
            times = np.zeros(tx.n, np.float32)   # count the placements that encode it before the mean is taken
            for enc in encoders:
                for rows, *_ in enc.plan():
                    times[order[rows]] += 1.0
        live = sys.stdout.isatty() or "ipykernel" in sys.modules   # a log file gets whole lines, two a minute
        said = time.monotonic()
        try:
            for i, enc in enumerate(encoders):
                for rows, z in enc.run():
                    rows = order[rows]
                    field._add(rows, z, None if offsets == 1 else 1.0 / (offsets if times is None else times[rows]))
                    where = enc.status if offsets == 1 else f"placement {i + 1} of {offsets}, {enc.status}"
                    if verbose and live:
                        print(f"\r[laminar] {where:<64}", end="", flush=True)
                    elif verbose and time.monotonic() - said > 30:
                        print(f"[laminar] {where}", flush=True)
                        said = time.monotonic()
                    if progress is not None:
                        progress((i + enc.done) / offsets, where)
        except torch.OutOfMemoryError as exc:
            more = "" if precision == "bfloat16" else f", and more with precision={precision!r}"
            raise RuntimeError(f"the GPU ran out of memory after {enc.status or 'no window'}: a window of "
                               f"{self.config.data.inference_cap:,} transcripts needs about {GPU_GB} GB "
                               f"of GPU memory with precision='bfloat16'{more}") from exc
        field._count()
        field.attach_counts(tx.gene, self.vocab.genes, self.vocab.unk, info=self.info)
        if verbose:
            done = f"[laminar] {field.n_embedded:,} of {field.n_transcripts:,} transcripts have a vector"
            print(f"\r{done:<74}" if live else done, flush=True)   # the padding clears the line of the last window
        return field
