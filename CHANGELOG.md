# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Tutorial "Tumor domains annotated on histology": the hand-drawn domains of a breast cancer section, read against the
  regional embeddings of its cells, the histology image of the section, marker transcripts and the deposited clusters
  of seven published methods.

### Changed

- Tutorial "From transcripts to cells" reads the clusters against the leading hormone gene of every endocrine cell and
  against Leiden clusters of counts. Of the two groups of endocrine cells published with the data, one consists of PP
  cells.

## [1.0.1] - 2026-12-09

### Changed

- `laminar.pl.umap` and `laminar.pl.sphere` no longer cause a warning of umap-learn about the number of threads. The
  UMAP is seeded and runs on one thread, as before, and its result is unchanged.
- The README shows the cervical carcinoma section at five magnifications. The first tutorial plots its window beside a
  UMAP of the window's cells under one color rule.
- The source archive no longer contains `tutorials/README.md`.

## [1.0.0] - 2026-12-09

First public release.

### Added

- `Laminar.from_pretrained` loads the released model. `Laminar.embed` turns a 10x Xenium or Atera output, a plain
  transcript table, or a pandas, polars or dask DataFrame into a `Field`.
- `Field.query` computes the regional embeddings of cells, square bins, polygons (GeoJSON, shapely or a GeoDataFrame)
  and discs from one field. It returns an AnnData with counts in `X`, regional embeddings in `obsm["X_laminar"]`,
  regional states in `obsm["sum"]`, positions in `obsm["spatial"]`, and the transcript count and directional coherence
  in `obs`. The counts of a region equal the sum over its parts exactly, and its regional state up to float32 rounding
  (relative 2e-7). Regions that tile an area do not double count (half-open rule). Regions without transcripts are not
  returned and are listed in `uns["laminar"]["empty"]`. The bin size of the field is recorded in
  `uns["laminar"]["embed"]["lattice_um"]`.
- `embed(..., offsets=8)` is the default: the field is the mean over eight placements of the window grid. `offsets=1`
  is the protocol of the paper (arXiv:2612.12003); 4 and 16 are also allowed.
- `embed(..., passes=None)` is the default and embeds every transcript; `passes=1` is the paper's protocol.
- `embed(..., lattice_um=None)` stores the sums in 8 µm bins for a section and in 4 or 2 µm bins for a small window
  (rule in `laminar.field.default_lattice`).
- `laminar.pl.field`, `laminar.pl.cells` and `laminar.pl.transcripts` plot a section as bins, as cells (each cell
  outlined from its transcripts) or as single transcripts, in full or within a `window`. `laminar.pl.zoom` plots one
  location at several magnifications with one color rule, down to single transcripts colored by their own embeddings.
  `laminar.pl.umap` and `laminar.pl.sphere` plot regional embeddings as a UMAP and on a sphere. All of them color a
  unit by its regional embedding or by a column of `obs`. `laminar.pl.fit_colors` fits the map from regional
  embeddings to RGB once for several figures. The map shipped with the weights (`basis="shared"`) gives a regional
  embedding the same color in every section. Tissue plots have no axes, a scale bar and transparent empty bins
  (`axes=`, `scale_bar=`).
- `Laminar.read` and `laminar.read_transcripts` read 10x Xenium and Atera outputs, MERSCOPE and CosMx tables and
  plain transcript tables, and print a summary line. `laminar.subset` writes a window or a random fraction of a
  table to a new file without loading it.
- `laminar.datasets`: example windows of public sections.
- `laminar.model.default_device()` selects a CUDA GPU if available, else the CPU.
- `Field.save` writes a format number. `Field.load` refuses a file written in an older or newer format and names the
  laminar version that wrote it.
- Command line: `laminar embed` and `laminar --version`.

[1.0.1]: https://github.com/gerstung-lab/laminar/releases/tag/v1.0.1
[1.0.0]: https://github.com/gerstung-lab/laminar/releases/tag/v1.0.0
