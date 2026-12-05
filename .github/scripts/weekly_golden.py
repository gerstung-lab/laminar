"""Embed the tiny example window with the released weights and compare the lattice bins with a committed golden array.

usage: python .github/scripts/weekly_golden.py compare
       python .github/scripts/weekly_golden.py write [MODEL]    (MODEL: Hub id or local folder)

Settings are fixed (float32, one placement, one pass, 16 um bins) so that the result does not depend on the runner.
The comparison needs the same transcript count per bin and a cosine of at least 0.999 per bin.
"""
import sys
from pathlib import Path

import numpy as np

import laminar
from laminar import Laminar

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "weekly_pancreas_tiny.npz"
COSINE = 0.999


def embed(model_id: str):
    model = Laminar.from_pretrained(model_id, device="cpu")
    field = model.embed(laminar.datasets.pancreas_tiny(), precision="float32", offsets=1, passes=1, verbose=False)
    adata = field.query(bins=16)
    order = np.lexsort(adata.obsm["lattice"].T[::-1])
    return adata.obsm["lattice"][order], adata.obs["n_transcripts"].to_numpy()[order], adata.obsm["X_laminar"][order]


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    model_id = sys.argv[2] if len(sys.argv) > 2 else "Elihei/laminar-b"
    lattice, n, x = embed(model_id)
    if mode == "write":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(GOLDEN, lattice=lattice, n_transcripts=n, X_laminar=x.astype(np.float16),
                            laminar_version=laminar.__version__)
        print(f"wrote {GOLDEN} ({len(n)} bins)")
        return 0
    gold = np.load(GOLDEN)
    ok = np.array_equal(lattice, gold["lattice"]) and np.array_equal(n, gold["n_transcripts"])
    g = gold["X_laminar"].astype(np.float32)
    cos = (x * g).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(g, axis=1))
    print(f"laminar {laminar.__version__}: {len(n)} bins, same bins and counts: {ok}, minimum cosine {cos.min():.6f}")
    return 0 if ok and cos.min() >= COSINE else 1


if __name__ == "__main__":
    sys.exit(main())
