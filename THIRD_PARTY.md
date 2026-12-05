# Third-party code and methods

No file in this repository is copied from another code base. The table lists every file whose code follows
another project's interface or a published algorithm closely, with the license of the code concerned.

| File | Follows | License of the code concerned | Nature |
|---|---|---|---|
| `src/laminar/local.py` (`GATv2Layer`) | PyTorch Geometric `GATv2Conv` (parameter names `lin_l`, `lin_r`, `att`, `bias`; glorot initialization) | MIT | own implementation of the GATv2 attention of Brody et al. (2022) with the same parameter names, so that weights trained with PyTorch Geometric load unchanged |
| `src/laminar/attention.py` (`rescale_init`) | BEiT output-projection rescaling by 1/sqrt(2i) | MIT (microsoft/unilm) | the rule, written independently |
| `src/laminar/store.py` (`hash_uniform`) | splitmix64 finalizer constants (Steele, Lea and Flood 2014; Vigna) | public domain | constants of the published mixer |
| `src/laminar/pl.py` (`sphere`) | the spherical embedding with `output_metric="haversine"` shown in the umap-learn documentation | BSD-3-Clause | uses umap-learn as a library |

Runtime dependencies are listed in `pyproject.toml` and keep their own licenses.
