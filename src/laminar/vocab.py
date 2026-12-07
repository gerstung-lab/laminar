# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""The gene vocabulary of a model (Section 2.2, eq. 15: the rows of M_gene): one row per gene symbol
(HGNC-approved symbols plus panel extras), with alias and previous symbols resolved to their approved symbol.
Symbols outside the vocabulary map to ``<unk>``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

UNK = "<unk>"
CONTROL_TOKENS = ("NEGCONTROLPROBE", "NEGCONTROLCODEWORD", "ANTISENSE", "BLANK", "DEPRECATEDCODEWORD",
                  "UNASSIGNEDCODEWORD", "INTERGENIC", "NEGPRB", "NEGATIVE", "SYSTEMCONTROL", "FALSECODE")


def normalize(symbol: str) -> str:
    """Normalize a gene symbol to the vocabulary's form: trimmed, unquoted, upper case."""
    return symbol.strip().strip('"').strip().upper()


def is_control(symbol: str) -> bool:
    """Return True for vendor control probes and codewords (negative controls, blanks, system controls)."""
    up = symbol.upper()
    return any(tok in up for tok in CONTROL_TOKENS)


class Vocabulary:
    """Gene symbols by row, plus an alias table (alias -> approved symbol).

    Example:
        >>> from laminar.vocab import Vocabulary
        >>> v = Vocabulary(["<pad>", "<mask>", "<unk>", "CD3E"], {"T3E": "CD3E"})
        >>> v.rows(["cd3e", "T3E", "XYZ"]).tolist()
        [3, 3, 2]
    """

    def __init__(self, genes: list[str], aliases: dict[str, str] | None = None) -> None:
        self.genes = list(genes)
        self.aliases = dict(aliases or {})
        self.index = {g: i for i, g in enumerate(self.genes)}
        self.unk = self.index[UNK]
        self.table = dict(self.index)
        for alias, approved in self.aliases.items():
            row = self.index.get(approved)
            if row is not None:
                self.table.setdefault(alias, row)

    def __len__(self) -> int:
        return len(self.genes)

    def rows(self, symbols: list[str] | np.ndarray) -> np.ndarray:
        """Return the vocabulary rows of gene symbols (case-insensitive); unknown symbols map to the ``<unk>``
        row."""
        return np.asarray([self.table.get(normalize(str(s)), self.unk) for s in symbols], dtype=np.int64)

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        """Read ``vocab.json`` ({"genes": [...], "aliases": {...}})."""
        d = json.loads(Path(path).read_text())
        return cls(d["genes"], d.get("aliases"))
