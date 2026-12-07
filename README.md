<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
  <img src="assets/banner-light.png" width="290" alt="Laminar">
</picture>

**Querying biology at any scale with tissue embedding fields**

<!-- badges:start -->
[![Python](https://img.shields.io/badge/python-3.10%2B-2a78d6.svg)](https://elihei2.github.io/laminar/docs/installation.html)
[![License](https://img.shields.io/badge/license-Apache--2.0-2a78d6.svg)](https://github.com/gerstung-lab/laminar/blob/main/LICENSE)
[![Documentation](https://img.shields.io/badge/docs-online-2a78d6.svg)](https://elihei2.github.io/laminar/docs)
[![Project page](https://img.shields.io/badge/project%20page-online-2a78d6.svg)](https://elihei2.github.io/laminar)
[![Model](https://img.shields.io/badge/Hugging%20Face-model-ffb000.svg)](https://huggingface.co/Elihei/laminar-b)
[![Demo](https://img.shields.io/badge/Hugging%20Face-demo-ffb000.svg)](https://elihei-laminar.hf.space)
<!-- badges:end -->

Laminar computes tissue embedding fields, a representation that assigns contextual embeddings on a shared unit
hypersphere to every measured transcript. A region of any size or shape can then be represented by summing and
normalizing the embeddings of the transcripts it contains, without re-encoding the tissue. The spatial unit of analysis
is therefore chosen at query time. Laminar is pretrained on public data only: 632 imaging-based spatial transcriptomics
(iST) sections with 22.2 billion transcripts.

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
field = model.embed(laminar.datasets.pancreas())   # one vector per transcript
cells = field.query(by="cell_id")                  # every cell, from the same field
laminar.pl.cells(field)                            # cells, colored by regional embedding
```

The last line plots every cell in the example window. `laminar.pl.zoom` plots the same field from the whole window down
to single transcripts. The figure shows these panels under the section that the window was cut from:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder-dark.png">
  <img src="assets/ladder-light.png" alt="The section with a box around the example window, and the window at four magnifications, from all of its cells down to single transcripts">
</picture>

<sub>The section is plotted in 16 µm bins, and its box marks the example window. Each panel below zooms into the box
drawn in the previous one. Cells are colored by their regional embedding and transcripts by their own embedding. All
panels share the color map of the section. The [quick start](https://elihei2.github.io/laminar/docs/tutorials/01_quick_start.html) plots the window with a color map fitted on the window alone.</sub>

`field.query` computes the regional embedding of a cell, a polygon, a disc or a bin from stored sums of transcript
embeddings, without re-encoding the tissue. For this window the sums are stored in 4 µm bins (`field.lattice_um`). Each
transcript embedding depends on the transcript's gene and on the surrounding tissue.

The first call downloads the model weights (380 MB) and the example window (3 MB) from the Hugging Face Hub and caches
them in `~/.cache/laminar`. `laminar.datasets.pancreas()` is a 448 µm window of a public human pancreatic cancer
section and contains 287,836 transcripts. With the default eight placements of the window grid, `embed` takes about
1 minute on one GPU, and 10 to 30 minutes and about 10 GB of memory on 8 CPU threads. Without a GPU, start with
`model.embed(..., offsets=1)`, which encodes one placement and takes 3 to 5 minutes on a laptop CPU.
To embed your own transcript table, pass its path: `field = model.embed("transcripts.parquet")`.

## Tutorials

Each tutorial answers one question and includes the outputs of a complete run.

<table>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/01_quick_start.html"><img src="assets/tutorials/01_quick_start.jpg" alt="Quick start"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/01_quick_start.html">Quick start</a></b><br>How do I embed a section and look at it?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/02_querying_a_field.html"><img src="assets/tutorials/02_querying_a_field.jpg" alt="Querying a field"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/02_querying_a_field.html">Querying a field</a></b><br>How do I query cells, bins, discs and polygons from one field?</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/03_cell_typing.html"><img src="assets/tutorials/03_cell_typing.jpg" alt="Cell typing"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/03_cell_typing.html">Cell typing</a></b><br>How do I annotate cell types in one section and transfer them to the next?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/04_niche_typing.html"><img src="assets/tutorials/04_niche_typing.jpg" alt="Niche typing"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/04_niche_typing.html">Niche typing</a></b><br>How do I annotate niches in one section and transfer them to the next?</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/05_niches_across_samples.html"><img src="assets/tutorials/05_niches_across_samples.jpg" alt="Niches across samples"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/05_niches_across_samples.html">Niches across samples</a></b><br>Which niches recur across many sections, without labels?</td>
<td width="50%" valign="top"><a href="https://elihei2.github.io/laminar/docs/tutorials/06_find_similar_tissue.html"><img src="assets/tutorials/06_find_similar_tissue.jpg" alt="Similar tissue"></a><br><b><a href="https://elihei2.github.io/laminar/docs/tutorials/06_find_similar_tissue.html">Similar tissue</a></b><br>Where else does tissue like this region occur?</td>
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

The documentation is at [https://elihei2.github.io/laminar/docs](https://elihei2.github.io/laminar/docs): the
[installation page](https://elihei2.github.io/laminar/docs/installation.html), six
[tutorials](https://elihei2.github.io/laminar/docs/tutorials/index.html), the [user
guide](https://elihei2.github.io/laminar/docs/user_guide/index.html) with an
[FAQ](https://elihei2.github.io/laminar/docs/user_guide/faq.html), the
[benchmarks](https://elihei2.github.io/laminar/docs/benchmarks.html) and the
[API](https://elihei2.github.io/laminar/docs/api/index.html).

## Command line

```bash
laminar embed transcripts.parquet --out laminar_out
```

The command writes `laminar_out/field.npz` (load it with `laminar.Field.load`), `bins.h5ad` with 16 µm bins (size set by `--bins`),
`cells.h5ad` if the table contains cell IDs, and `vectors.npy` if `--vectors` is set.

## Getting help

Please report bugs and ask questions on the [issue tracker](https://github.com/gerstung-lab/laminar/issues).

## Citation

If you use Laminar, please cite the software as given in `CITATION.cff`.

## License

<!-- licence:start -->
Copyright 2026 German Cancer Research Center (DKFZ). DKFZ owns the intellectual property rights in the code and the weights of Laminar. The code is released under the Apache License 2.0 (see `LICENSE` and `NOTICE`).
<!-- licence:end -->

<!-- weights_licence:start -->
The weights of Laminar v1 are released under CC BY-NC 4.0 on the [Hugging Face Hub](https://huggingface.co/Elihei/laminar-b). Academic and other non-commercial use is permitted, and commercial use is not covered.
<!-- weights_licence:end -->

<!-- research_use:start -->
Laminar is intended for research use and not for medical purposes. It is not a medical device, and its outputs are not a basis for diagnosis or treatment decisions.
<!-- research_use:end -->

Laminar is developed by the Gerstung lab and the Stegle lab at DKFZ.

<!-- correspondence:start -->
Correspondence: Elyas Heidari, Oliver Stegle and Moritz Gerstung.
<!-- correspondence:end -->
