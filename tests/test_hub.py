import shutil
from pathlib import Path

import pytest

from laminar import Laminar
from laminar.hub import COLOR_FILE, FILES, load_folder, resolve


def test_hub_downloads_only_what_is_needed(monkeypatch, tmp_path, model_dir):
    import huggingface_hub
    calls = []

    def fake_download(repo_id: str, local_dir: Path, allow_patterns: list[str]) -> str:
        calls.append(sorted(allow_patterns))
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            shutil.copy(model_dir / name, Path(local_dir) / name)
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    monkeypatch.setenv("LAMINAR_CACHE", str(tmp_path))
    model = Laminar.from_pretrained("org/model", device="cpu")
    assert calls == [sorted([*FILES, COLOR_FILE])] and model.color_map is not None
    load_folder("org/model")
    assert len(calls) == 1


def test_names_that_are_neither_folder_nor_hub_id(tmp_path):
    with pytest.raises(FileNotFoundError, match="neither"):
        resolve(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="missing"):
        load_folder(tmp_path / "empty")


def test_a_folder_of_another_version_says_what_to_do(model_dir, tmp_path):
    import json
    newer, older = tmp_path / "newer", tmp_path / "older"
    for d in (newer, older):
        shutil.copytree(model_dir, d)
    cfg = json.loads((model_dir / "config.json").read_text())
    cfg["model"]["future_width"] = 3                                        # a setting of a later package
    (newer / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=r"newer laminar .*future_width.*pip install -U laminar-bio"):
        Laminar.from_pretrained(newer, device="cpu")
    cfg = json.loads((model_dir / "config.json").read_text())
    cfg["model"]["d_tower"] = cfg["model"].pop("d_tile")                     # a setting renamed since
    (older / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=r"older than this package: weights version 1\.0, settings missing: model"):
        Laminar.from_pretrained(older, device="cpu")
    cfg["weights_version"] = "2.0"
    (older / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="newer laminar"):
        load_folder(older)
