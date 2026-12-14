<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" width="290" alt="Laminar">
</picture>

**Querying biology at any scale with tissue embedding fields**

<!-- badges:start -->
[![arXiv](https://img.shields.io/badge/arXiv-2612.12003-b31b1b.svg)](https://arxiv.org/abs/2612.12003)
[![PyPI](https://img.shields.io/pypi/v/laminar-bio.svg?label=PyPI&color=2a78d6)](https://pypi.org/project/laminar-bio/)
[![Tests](https://github.com/gerstung-lab/laminar/actions/workflows/tests.yml/badge.svg)](https://github.com/gerstung-lab/laminar/actions/workflows/tests.yml)
[![Documentation](https://img.shields.io/badge/docs-online-2a78d6.svg)](https://elihei2.github.io/laminar/docs)
[![Model downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2FElihei%2Flaminar-b&query=%24.downloads&label=model%20downloads&color=ffb000)](https://huggingface.co/Elihei/laminar-b)
[![Demo](https://img.shields.io/badge/Hugging%20Face-demo-ffb000.svg)](https://elihei-laminar.hf.space)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gerstung-lab/laminar/blob/main/tutorials/01_first_field.ipynb)
<!-- badges:end -->

Laminar computes *tissue embedding fields*, a representation that assigns contextual embeddings on a shared unit
hypersphere to every measured transcript. Each transcript embedding depends on the transcript's gene and on the
surrounding tissue. A region of any size or shape can then be represented by summing and normalizing the embeddings of
the transcripts it contains, without re-encoding the tissue. The spatial unit of analysis is therefore chosen at query
time.

The Laminar encoder is a local-to-global encoder whose interaction cost grows linearly with transcript count. It is
pretrained on public data only: 22.2 billion transcripts from 632 imaging-based spatial transcriptomics (iST) sections
(96.8 million cells). Evaluated frozen alongside 14 other methods on seven transfer tasks, from individual cells to
multicellular niches and tissue cores, Laminar has the best mean rank and is the only method in the top three on all
seven ([arXiv:2612.12003](https://arxiv.org/abs/2612.12003)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.webp">
  <img src="assets/hero-light.jpg" alt="A cervical carcinoma section as its molecular field and as its tissue embedding field, each from the whole tissue down to cells and transcripts">
</picture>

<sub>Left: iST represents tissue as a gene-labeled molecular point field spanning transcripts, cells, niches, and whole
tissue. Right: the tissue embedding field assigns a contextual unit embedding to each transcript coordinate. Cells,
bins, niches, and other spatial regions are represented by pooling the same field without re-encoding the tissue.
Annotations are shown only as an external reference after encoding. The tissue is a whole-transcriptome FFPE human
cervical carcinoma section
([10x Genomics Atera, preview data](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-cervical-cancer)), and
the [project page](https://elihei2.github.io/laminar) shows its field in the browser.</sub>

## Install

On a Linux machine without a GPU, install PyTorch from its CPU index first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then install Laminar:

```bash
pip install laminar-bio                  # pip
uv add laminar-bio                       # uv, in a project
uv pip install laminar-bio               # uv, in an environment
uvx --from laminar-bio laminar embed --help   # run the command without installing
```

The distribution is `laminar-bio` and the import is `laminar`.

The UMAP and sphere plots require the plot extra, `"laminar-bio[plot]"`. The available extras are `plot`, `tutorials`
and `spatialdata`, for example `pip install "laminar-bio[tutorials]"`. The tutorials extra requires Python 3.12 or
newer.

## Quick start

```python
import laminar
from laminar import Laminar

model = Laminar.from_pretrained("Elihei/laminar-b")
field = model.embed(laminar.datasets.pancreas())   # one vector per transcript; on a CPU add offsets=1
cells = field.query(by="cell_id")                  # every cell, from the same field
laminar.pl.cells(field)                            # cells, colored by regional embedding
```

The last line plots every cell in the example window. With per-transcript vectors,
`model.embed(..., vectors="pancreas_vectors.npy")`, `laminar.pl.zoom` plots the same field from the whole window down
to single transcripts, each colored by its own embedding; the
[first tutorial](https://elihei2.github.io/laminar/docs/tutorials/01_first_field.html) does this step by step.

One field is read at every scale. The figure shows the cervical carcinoma section of the first figure from the whole
tissue down to single transcripts:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.webp">
  <img src="assets/ladder-light.jpg" alt="The tissue embedding field of a cervical carcinoma section at five magnifications, from the whole section down to single transcripts">
</picture>

<sub>The tissue embedding field of the cervical carcinoma section at five magnifications, as the
[project page](https://elihei2.github.io/laminar) draws it in the browser. Each panel is the box drawn in the panel
before it. Bins and cells are colored by their regional embedding under one color map, and transcripts by their own
embedding under a color map of their own.</sub>

`field.query` computes the regional embedding of a cell, a polygon, a disc or a bin from stored sums of transcript
embeddings, without re-encoding the tissue. For this window the sums are stored in 4 µm bins (`field.lattice_um`).

The first call downloads the model weights (380 MB) and the example window (3 MB) from the Hugging Face Hub and caches
them in `~/.cache/laminar`. `laminar.datasets.pancreas()` is a 448 µm window of a public human pancreatic cancer
section and contains 287,836 transcripts. With the default eight placements of the window grid, `embed` takes about
1 minute on one GPU, and 10 to 30 minutes and about 10 GB of memory on 8 CPU threads. Without a GPU, start with
`model.embed(..., offsets=1)`, which encodes one placement and takes 3 to 5 minutes on a laptop CPU.
To embed your own transcript table, pass its path: `field = model.embed("transcripts.parquet")`.

From the command line:

```bash
laminar embed transcripts.parquet --out laminar_out
```

The command writes `laminar_out/field.npz` (load it with `laminar.Field.load`), `bins.h5ad` with 16 µm bins (size set
by `--bins`), `cells.h5ad` if the table contains cell ids, and `vectors.npy` if `--vectors` is set.

## Public sections

Tissue embedding fields of six public whole-transcriptome sections (10x Genomics Atera), drawn cell by cell. Each
section is encoded from a uniform sample of 0.5 to 2 percent of its transcripts, 12 to 22 million transcripts per
section. Each cell is colored by its regional embedding under a color map fitted to the cells of its section, so colors
are comparable within a section only.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/atera-dark.webp">
  <img src="assets/atera-light.jpg" alt="Tissue embedding fields of six whole-transcriptome sections, drawn cell by cell: colorectal cancer, brain, fresh frozen breast cancer, kidney, FFPE breast cancer and cervical cancer">
</picture>

<sub>Top: colorectal cancer, brain (hippocampus) and breast cancer (fresh frozen). Bottom: kidney, breast cancer (FFPE)
and cervical cancer. The FFPE breast section is the one Atera section in the pretraining corpus, and the cervical
section was held out from it; the other four were not used in pretraining. The
[documentation](https://elihei2.github.io/laminar/docs) opens each section on a 3&nbsp;mm window beside the vendor's
cell types or the H&E image, and the [demo](https://elihei-laminar.hf.space) has a 448&nbsp;µm window of five of
them.</sub>

## Tutorials

Each tutorial answers one question and includes the outputs of a complete run.

<table>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/01_first_field.html"><img src="assets/tutorials/01_first_field.jpg" alt="Your first tissue embedding field"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/01_first_field.html">Your first tissue embedding field</a></b><br>What does a section look like when every transcript carries an embedding of its surroundings?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/02_transcripts_to_cells.html"><img src="assets/tutorials/02_transcripts_to_cells.jpg" alt="From transcripts to cells"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/02_transcripts_to_cells.html">From transcripts to cells</a></b><br>Which cell populations does a window contain, and what does the tissue around a cell add?</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/03_spatial_scales.html"><img src="assets/tutorials/03_spatial_scales.jpg" alt="Reading tissue at different spatial scales"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/03_spatial_scales.html">Reading tissue at different spatial scales</a></b><br>How do cells, bins, discs and drawn regions of one field relate?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/04_similar_regions.html"><img src="assets/tutorials/04_similar_regions.jpg" alt="Finding regions with similar molecular context"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/04_similar_regions.html">Finding regions with similar molecular context</a></b><br>Where else does tissue like this region occur?</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/05_comparing_sections.html"><img src="assets/tutorials/05_comparing_sections.jpg" alt="Comparing tissue sections"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/05_comparing_sections.html">Comparing tissue sections</a></b><br>Which niches recur across sections, and which belong to one tumor?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/06_cell_types.html"><img src="assets/tutorials/06_cell_types.jpg" alt="Transferring cell type labels"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/06_cell_types.html">Transferring cell type labels</a></b><br>Can labels from part of one section be carried to the rest and to the next section?</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/07_niche_types.html"><img src="assets/tutorials/07_niche_types.jpg" alt="Classifying multicellular niches"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/07_niche_types.html">Classifying multicellular niches</a></b><br>Does the embedding of a cell carry what surrounds it?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/08_tumor_domains.html"><img src="assets/tutorials/08_tumor_domains.jpg" alt="Tumor domains annotated on histology"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/08_tumor_domains.html">Tumor domains annotated on histology</a></b><br>How far do domains drawn by hand on a histology image agree with what the transcripts show?</td>
</tr>
</table>

## Benchmarks

<!-- benchmarks:start -->
We evaluate one frozen Laminar encoder across seven transfer tasks, from individual cells to multicellular niches and tissue&nbsp;cores. Laminar achieves the highest estimated Elo and the best mean rank, 1.86 against 5.43 for scGPT-spatial. It is the only method in the top three on every task.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark_ranks-dark.png">
  <img src="assets/benchmark_ranks-light.png" alt="Rank of each method on each of the seven tasks, from cell to tissue scale">
</picture>

<sub>Rank of each method on each task, from cell to tissue scale. The [benchmarks page](https://elihei2.github.io/laminar/docs/benchmarks.html) has the tasks, the methods and the full table.</sub>
<!-- benchmarks:end -->

## Documentation

The [documentation](https://elihei2.github.io/laminar/docs) has the
[installation page](https://elihei2.github.io/laminar/docs/installation.html), the eight
[tutorials](https://elihei2.github.io/laminar/docs/tutorials/index.html), the
[guide](https://elihei2.github.io/laminar/docs/user_guide/index.html) with an
[FAQ](https://elihei2.github.io/laminar/docs/user_guide/faq.html), the
[benchmarks](https://elihei2.github.io/laminar/docs/benchmarks.html) and the
[API](https://elihei2.github.io/laminar/docs/api/index.html). The preprint, [arXiv:2612.12003](https://arxiv.org/abs/2612.12003),
describes the method, the tasks and the ablations.

## Getting help

Please report bugs and ask questions on the [issue tracker](https://github.com/gerstung-lab/laminar/issues).

## Citation

<!-- citation:start -->
If you use Laminar, please cite the preprint:

> Heidari, E., Tinati, M., Jin, D., Balazadeh-Meresht, V., Calafato, D., Stegle, O. and Gerstung, M. Laminar: Querying Biology at Any Scale with Tissue Embedding Fields. [arXiv:2612.12003](https://arxiv.org/abs/2612.12003) (2026).

```bibtex
@misc{heidari2026laminar,
  title         = {Laminar: Querying Biology at Any Scale with Tissue Embedding Fields},
  author        = {Heidari, Elyas and Tinati, Mohammad and Jin, Darui and Balazadeh-Meresht, Vahid and Calafato, Domenico and Stegle, Oliver and Gerstung, Moritz},
  year          = {2026},
  eprint        = {2612.12003},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.12003}
}
```
<!-- citation:end -->

## License

<!-- licence:start -->
The code is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`).
<!-- licence:end -->

<!-- weights_licence:start -->
The weights of Laminar v1 are released under CC BY-NC 4.0 on the [Hugging Face Hub](https://huggingface.co/Elihei/laminar-b). Academic and other non-commercial use is permitted, and commercial use is not covered.
<!-- weights_licence:end -->

<!-- research_use:start -->
Laminar is intended for research use and not for medical purposes. It is not a medical device, and its outputs are not a basis for diagnosis or treatment decisions.
<!-- research_use:end -->

<!-- correspondence:start -->
Correspondence: Elyas Heidari, Oliver Stegle and Moritz Gerstung.
<!-- correspondence:end -->

<!-- owner:start -->
© 2026 DKFZ. Designed by Elyas Heidari in the Gerstung and Stegle labs.
<!-- owner:end -->
