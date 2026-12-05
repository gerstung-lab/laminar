import pytest

from laminar.config import Config

from .conftest import TINY


def test_round_trip_and_unknown_key():
    cfg = Config.from_dict(TINY)
    assert Config.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="unknown configuration key"):
        Config.from_dict({"model": {"width": 3}})


def test_window_must_match_quadtree():
    with pytest.raises(ValueError, match="window_um"):
        Config.from_dict({"data": {"window_um": 100.0}})


def test_release_defaults():
    cfg = Config()
    assert (cfg.data.window_um, cfg.model.levels, cfg.model.d, cfg.stride_um) == (1024.0, 7, 1024, 768.0)
    assert Config.sections() == ("model", "data")
