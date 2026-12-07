# Copyright 2026 German Cancer Research Center (DKFZ)
# SPDX-License-Identifier: Apache-2.0
"""Locate, download and read model folders with released weights (distribution only; not described in the paper).

A model folder contains ``config.json`` (encoder architecture and inference windows), ``vocab.json``,
``model.safetensors`` (encoder weights) and optionally ``color_basis.npz`` (the color map used in figures). A model
name is either a local folder or a Hugging Face Hub id. Hub downloads are cached in ``LAMINAR_CACHE`` (default
``~/.cache/laminar``): model folders in ``org--name``, example data in ``data``. They are the package's only network
access.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

HUB_ID = "Elihei/laminar-b"
WEIGHTS_VERSION = "1.0"
FILES = ("config.json", "vocab.json", "model.safetensors")   # every model folder has these
COLOR_FILE = "color_basis.npz"


def cache_dir() -> Path:
    """Return the cache folder for Hub downloads: ``LAMINAR_CACHE``, by default ``~/.cache/laminar``.

    Example:
        >>> from laminar.hub import cache_dir
        >>> cache_dir().name  # doctest: +SKIP
        'laminar'
    """
    return Path(os.environ.get("LAMINAR_CACHE", Path.home() / ".cache" / "laminar"))


def resolve(name: str | Path) -> Path:
    """Return the local folder for a model name: an existing folder, a cached download, or a new Hub download.

    Example:
        >>> from laminar.hub import HUB_ID, resolve
        >>> folder = resolve(HUB_ID)  # doctest: +SKIP
        >>> sorted(p.name for p in folder.iterdir())  # doctest: +SKIP
    """
    p = Path(name).expanduser()
    if p.is_dir():
        return p
    if str(name).count("/") != 1 or str(name).startswith((".", "/", "~")):
        raise FileNotFoundError(f"{name!r} is neither an existing model folder nor a Hub id of the form 'org/name'")
    local = cache_dir() / str(name).replace("/", "--")
    if any(not (local / f).exists() for f in FILES):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=str(name), local_dir=local, allow_patterns=[*FILES, COLOR_FILE])
    return local


def check_config(config: dict[str, Any], folder: str | Path) -> None:
    """Raise an error that states the fix when a model folder was written for another laminar version.

    A newer folder (newer weights version, or settings unknown to this package) requires upgrading the package. An
    older folder (older weights version, or settings this package needs are missing) needs the model folder of this
    version or the laminar that wrote it.

    Example:
        >>> from laminar.hub import check_config
        >>> check_config({"weights_version": "9.0", "model": {}, "data": {}}, "folder")  # doctest: +SKIP
        ValueError: folder was written for a newer laminar (weights version 9.0) ...
    """
    from . import __version__
    from .config import Config
    found = str(config.get("weights_version", "unknown"))
    major, ours = found.split(".")[0], int(WEIGHTS_VERSION.split(".")[0])
    expected = {s: set(getattr(Config(), s).__dataclass_fields__) for s in Config.sections()}
    missing = sorted(f"{s}.{k}" for s in expected for k in expected[s] - set(config.get(s, {})))
    unknown = sorted(f"{s}.{k}" for s in expected for k in set(config.get(s, {})) - expected[s])
    newer = major.isdigit() and int(major) > ours
    if newer or (unknown and not missing):
        what = f"settings this package does not know: {', '.join(unknown[:4])}; " if unknown else ""
        raise ValueError(f"{folder} was written for a newer laminar ({what}weights version {found}); this package, "
                         f"laminar {__version__}, reads weights version {WEIGHTS_VERSION}. Upgrade it: "
                         f"pip install -U laminar-bio")
    if missing or not major.isdigit() or int(major) < ours:
        shown = ", ".join(missing[:4]) + (", ..." if len(missing) > 4 else "")
        raise ValueError(f"{folder} is older than this package: weights version {found}, settings missing: "
                         f"{shown or 'none'}; laminar {__version__} reads weights version {WEIGHTS_VERSION}. Load the "
                         f"model folder of this version ({HUB_ID}) or install the laminar that wrote this folder")


def load_folder(name: str | Path) -> dict[str, Any]:
    """Read a model folder and return its config dict, vocabulary, encoder state and color map.

    Example:
        >>> from laminar.hub import load_folder
        >>> parts = load_folder("Elihei/laminar-b")  # doctest: +SKIP
        >>> parts["config"]["model"]["d"], len(parts["vocab"])  # doctest: +SKIP
    """
    from safetensors.torch import load_file
    d = resolve(name)
    missing = [f for f in FILES if not (d / f).exists()]
    if missing:
        raise FileNotFoundError(f"{d} is not a complete model folder: missing {missing}")
    config = json.loads((d / "config.json").read_text())
    check_config(config, d)
    voc = json.loads((d / "vocab.json").read_text())
    out: dict[str, Any] = {"path": d, "config": config, "vocab": voc["genes"], "aliases": voc.get("aliases", {}),
                           "encoder": load_file(str(d / "model.safetensors")), "color_map": None}
    if (d / COLOR_FILE).exists():
        with np.load(d / COLOR_FILE) as z:
            out["color_map"] = {k: z[k] for k in ("basis", "center", "scale")}
    return out


def save_folder(out: str | Path, config: dict[str, Any], genes: list[str], aliases: dict[str, str],
                encoder: dict[str, Any], color_map: dict[str, np.ndarray] | None = None) -> Path:
    """Write a model folder that :func:`load_folder` and ``Laminar.from_pretrained`` can read. ``config`` contains
    the ``model`` and ``data`` sections of :class:`laminar.config.Config`.

    Example:
        >>> from laminar.hub import save_folder
        >>> state = encoder.state_dict()  # doctest: +SKIP
        >>> folder = save_folder("my_model", cfg.to_dict(), vocab.genes, vocab.aliases, state)  # doctest: +SKIP
        >>> Laminar.from_pretrained(folder)  # doctest: +SKIP
    """
    from safetensors.torch import save_file
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in encoder.items()}, str(d / "model.safetensors"),
              metadata={"format": "pt"})
    if color_map is not None:
        np.savez(d / COLOR_FILE, **{k: np.asarray(color_map[k], np.float32) for k in ("basis", "center", "scale")})
    (d / "vocab.json").write_text(json.dumps({"genes": list(genes), "aliases": dict(aliases)}))
    (d / "config.json").write_text(json.dumps({"weights_version": WEIGHTS_VERSION, "n_genes": len(genes), **config},
                                              indent=1))
    return d

