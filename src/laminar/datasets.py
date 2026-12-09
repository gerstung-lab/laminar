# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Example datasets: small windows of public sections, downloaded once from the Hugging Face Hub.

Each function returns the local path of one file (:func:`breast_sections` returns a dictionary of paths). The
transcript files are subsets of the vendor's ``transcripts.parquet`` (columns ``cell_id``, ``feature_name``,
``x_location``, ``y_location``, ``qv``) and can be passed directly to ``Laminar.embed``. ``SOURCES.md`` in the data
repository lists the dataset page, license and window of every file.

To work without network access, set the environment variable ``LAMINAR_DATA`` to a local copy of the data
repository. The functions then read their files from that folder and download nothing.

The tutorials run on a CPU in continuous integration. When the environment variable ``LAMINAR_TINY`` is ``1``,
:func:`pancreas_tiny` and the functions used by the tutorials (:func:`pancreas`, :func:`pancreas_cell_groups`,
:func:`pancreas_regions`, :func:`breast_rep1`, :func:`breast_rep2`, :func:`breast_cell_types`,
:func:`breast_sections` and :func:`breast_regions`) return a smaller window of the same section, with the same
files and columns. On a laptop CPU, the small pancreas window embeds in 3 to 6 minutes with the default eight
placements and in under half a minute with ``offsets=1``. Leave the variable unset to get the full windows.
"""
from __future__ import annotations

import os
from pathlib import Path

from .hub import cache_dir

DATA_ID = "Elihei/laminar-data"   # Hub dataset repository that holds the example windows
DATA_ENV = "LAMINAR_DATA"               # a local copy of that repository; when set, nothing is downloaded
TINY_ENV = "LAMINAR_TINY"               # "1": the tutorial functions return the small CPU window of the same section


def fetch(name: str) -> Path:
    """Return the local path of a file in the data repository, downloading it on first use.

    Args:
        name: path inside the repository, for example ``"pancreas/transcripts.parquet"``.

    Example:
        >>> from laminar import datasets
        >>> path = datasets.fetch("SOURCES.md")
        >>> path.name
        'SOURCES.md'
    """
    local = os.environ.get(DATA_ENV)
    if local:
        path = Path(local).expanduser() / name
        if not path.exists():
            raise FileNotFoundError(f"{name!r} is not in the folder set by {DATA_ENV} ({local})")
        return path
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(DATA_ID, name, repo_type="dataset", local_dir=cache_dir() / "data"))


def _window(name: str, small: str = "_ci") -> str:
    """Return the folder of a tutorial window: ``name``, or its small CPU window (``pancreas_ci``,
    ``breast_rep1_ci``, ...) when ``LAMINAR_TINY`` is ``1``. ``pancreas_tiny`` and ``pancreas`` share one CPU
    window."""
    if os.environ.get(TINY_ENV, "") in ("", "0"):
        return name
    return "pancreas_ci" if name in ("pancreas_tiny", "pancreas") else f"{name}{small}"


def pancreas_tiny() -> Path:
    """192 um window of a human pancreatic cancer section (10x Xenium V1, 474 genes), small enough for a CPU.

    The window contains 49,044 rows with quality value 20 or higher. ``embed`` uses 49,042 of them as transcripts;
    the other 2 are control probes.

    The section was not used in pretraining or validation. Size: 0.5 MB. With ``LAMINAR_TINY=1`` the window is 96 um
    wide and contains 124 cells and 10,146 rows with quality value 20 or higher, of which ``embed`` uses 10,145
    (1 is a control probe).

    Example:
        >>> from laminar import datasets
        >>> path = datasets.pancreas_tiny()
        >>> path.parent.name
        'pancreas_tiny'
    """
    return fetch(f"{_window('pancreas_tiny')}/transcripts.parquet")


def pancreas() -> Path:
    """448 um window of the same pancreatic cancer section.

    The window contains 2,385 cells and 287,850 rows with quality value 20 or higher. After removing 14 control
    probes, ``embed`` uses 287,836 transcripts.

    The section was not used in pretraining or validation. Size: 3 MB. Vendor cell groups are available from
    :func:`pancreas_cell_groups`. With ``LAMINAR_TINY=1`` the window is 96 um wide and contains 124 cells and
    10,146 rows with quality value 20 or higher, of which ``embed`` uses 10,145 (1 is a control probe).

    Example:
        >>> from laminar import datasets
        >>> path = datasets.pancreas()
        >>> path.parent.name
        'pancreas'
    """
    return fetch(f"{_window('pancreas')}/transcripts.parquet")


def pancreas_large() -> Path:
    """2,048 um by 2,304 um window of the same section.

    The window contains 6.23 million transcripts with quality value 20 or higher in 51,672 cells.

    Size: 72 MB. Vendor cell groups are available from :func:`pancreas_cell_groups`.

    Example:
        >>> from laminar import datasets
        >>> path = datasets.pancreas_large()
        >>> path.parent.name
        'pancreas_large'
    """
    return fetch("pancreas_large/transcripts.parquet")


def pancreas_cell_groups(window: str = "pancreas") -> Path:
    """Vendor cell groups of a pancreas window, as a CSV with columns ``cell_id`` and ``group``.

    Args:
        window: ``"pancreas_tiny"``, ``"pancreas"`` or ``"pancreas_large"``. The first two return the small CPU
            window when ``LAMINAR_TINY`` is ``1``.

    Example:
        >>> import pandas as pd
        >>> from laminar import datasets
        >>> pd.read_csv(datasets.pancreas_cell_groups()).columns.tolist()
        ['cell_id', 'group']
    """
    return fetch(f"{_window(window)}/cell_groups.csv")


def pancreas_regions() -> Path:
    """Hand-drawn example regions of the ``pancreas`` window for the tutorials, as a GeoJSON file.

    The three polygons, ``islet``, ``islet_acinar_boundary`` and ``acinar``, mimic a pathologist's annotation and
    are not part of the 10x dataset. With ``LAMINAR_TINY=1``, polygons with the same three names are drawn inside
    the small CPU window.

    Example:
        >>> import json
        >>> from laminar import datasets
        >>> features = json.loads(datasets.pancreas_regions().read_text())["features"]
        >>> sorted(f["properties"]["name"] for f in features)[:1]
        ['acinar']
    """
    return fetch(f"{_window('pancreas')}/regions.geojson")


def lung() -> Path:
    """512 um window of a human lung cancer section (10x Xenium Prime 5K, 5,001 genes).

    The window contains 1.18 million transcripts with quality value 20 or higher.

    The section is part of the pretraining corpus. Size: 9 MB.

    Example:
        >>> from laminar import datasets
        >>> path = datasets.lung()
        >>> path.parent.name
        'lung'
    """
    return fetch("lung/transcripts.parquet")


def cervix() -> Path:
    """192 um window of a human cervical cancer section (10x Atera, whole transcriptome).

    The window contains 391,102 rows with quality value 20 or higher. ``embed`` uses 390,954 of them as
    transcripts; the other 148 are control probes.

    The section was held out from the pretraining corpus. Size: 3 MB.

    Example:
        >>> from laminar import datasets
        >>> path = datasets.cervix()
        >>> path.parent.name
        'cervix'
    """
    return fetch("cervix/transcripts.parquet")


def breast_rep1() -> Path:
    """600 um window of replicate 1 of a human breast cancer section (10x Xenium V1, 313 genes).

    The window contains 2,391 cells and 505,803 rows with quality value 20 or higher. After removing 420 control
    probes, ``embed`` uses 505,383 transcripts. Cell types are available from :func:`breast_cell_types`. In the
    tutorials on cell type labels and on niches, replicate 1 is the reference section and replicate 2
    (:func:`breast_rep2`) the new section.

    The section was not used in pretraining or validation. Size: 6 MB. With ``LAMINAR_TINY=1`` the window is 150 um
    wide (29,690 rows with quality value 20 or higher, 247 cells).

    Example:
        >>> from laminar import datasets
        >>> path = datasets.breast_rep1()
        >>> path.parent.name
        'breast_rep1'
    """
    return fetch(f"{_window('breast_rep1')}/transcripts.parquet")


def breast_rep2() -> Path:
    """600 um window of replicate 2 of the human breast cancer experiment, a serial section from the same block as
    replicate 1 (10x Xenium V1, 313 genes).

    The window contains 2,341 cells and 494,900 rows with quality value 20 or higher. After removing 269 control
    probes, ``embed`` uses 494,631 transcripts, which belong to 2,340 of the cells. Cell types are available from
    :func:`breast_cell_types`.

    The section was not used in pretraining or validation. Size: 6 MB. With ``LAMINAR_TINY=1`` the window is 150 um
    wide (26,944 rows with quality value 20 or higher, 234 cells).

    Example:
        >>> from laminar import datasets
        >>> path = datasets.breast_rep2()
        >>> path.parent.name
        'breast_rep2'
    """
    return fetch(f"{_window('breast_rep2')}/transcripts.parquet")


def breast_cell_types(replicate: int = 1) -> Path:
    """Cell types of a breast window, as a CSV with columns ``cell_id`` and ``group``.

    The labels are the supervised annotation published by the dataset authors for each replicate (Janesick et al.,
    Nature Communications 14, 8353, 2023; GEO series GSE243275, file ``GSE243275_Barcode_Cell_Type_Matrices.xlsx``),
    restricted to the cells of the window. ``cell_id`` is the vendor cell id in the window's
    ``transcripts.parquet``, stored as text.

    Args:
        replicate: 1 or 2.

    Example:
        >>> import pandas as pd
        >>> from laminar import datasets
        >>> pd.read_csv(datasets.breast_cell_types(1)).columns.tolist()
        ['cell_id', 'group']
    """
    if replicate not in (1, 2):
        raise ValueError(f"replicate must be 1 or 2, not {replicate!r}")
    return fetch(f"{_window(f'breast_rep{replicate}')}/cell_groups.csv")


BREAST_SECTIONS = {"replicate 1": "breast_rep1", "replicate 2": "breast_rep2", "IDC big 1": "breast_idc_big1",
                   "IDC big 2": "breast_idc_big2", "IDC add-on": "breast_idc_addon", "ILC add-on": "breast_ilc_addon"}


def breast_sections() -> dict[str, Path]:
    """Six windows of human breast cancer sections measured with 10x Xenium and the Human Breast panel, as a
    dictionary that maps section names to transcript table paths.

    The sections are replicates 1 and 2 of one experiment, two sections of invasive ductal carcinoma (IDC), and
    one IDC and one invasive lobular carcinoma (ILC) section measured with a 100-gene add-on panel. All six share
    the 280 genes of the predesigned panel. Each window is 600 um wide and contains about half a million
    transcripts. None of the sections was used in pretraining or validation. Size: 4.6 to 6.3 MB each. With
    ``LAMINAR_TINY=1`` every window is 96 um wide.

    Example:
        >>> from laminar import datasets
        >>> list(datasets.breast_sections())[:2]
        ['replicate 1', 'replicate 2']
    """
    return {name: fetch(f"{_window(folder, '_mini')}/transcripts.parquet") for name, folder in BREAST_SECTIONS.items()}


def breast_regions() -> Path:
    """Hand-drawn region of ``breast_rep1`` for the tutorial on similar regions, as a GeoJSON file with one polygon.

    The polygon is an example annotation and is not part of the 10x dataset. With ``LAMINAR_TINY=1`` it is drawn
    inside the small CPU window of the same section.

    Example:
        >>> from laminar import datasets
        >>> datasets.breast_regions().name
        'regions.geojson'
    """
    return fetch(f"{_window('breast_rep1', '_mini')}/regions.geojson")
