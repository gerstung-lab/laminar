"""Averaging the field over placements of the window grid: 8 is the mean of two cosets of 4, 16 the mean of its two
halves of 8, and the default is 8."""
import numpy as np
import pytest

from laminar import Laminar
from laminar.inference import placements
from laminar.model import OFFSETS

from .conftest import synthetic_table


@pytest.fixture(scope="module")
def setup(model_dir):
    model = Laminar.from_pretrained(model_dir, device="cpu")
    return model, model.read(synthetic_table(n=1500, extent=140.0, seed=3))


def embed(model, tx, k, monkeypatch=None, subset=None):
    if subset is not None:
        monkeypatch.setattr("laminar.model.placements", lambda _: subset)
    field = model.embed(tx, precision="float32", offsets=k, verbose=False)
    if monkeypatch is not None:
        monkeypatch.undo()
    return field.bin_sum


def test_placements_nest():
    assert placements(1) == [(0.0, 0.0)]
    assert placements(4) == placements(8)[::2] == placements(16)[::4]
    assert placements(8) == placements(16)[::2] and len(set(placements(16))) == 16
    with pytest.raises(ValueError, match="offsets"):
        placements(3)


def test_eight_and_sixteen_are_means_of_cosets(setup, monkeypatch):
    model, tx = setup
    assert OFFSETS == 8
    s8 = embed(model, tx, 8)
    assert np.array_equal(s8, model.embed(tx, precision="float32", verbose=False).bin_sum)
    fours = [embed(model, tx, 4, monkeypatch, placements(8)[r::2]) for r in range(2)]
    assert np.allclose(s8, np.mean(fours, axis=0), atol=2e-5)
    eights = [embed(model, tx, 8, monkeypatch, placements(16)[r::2]) for r in range(2)]
    assert np.allclose(embed(model, tx, 16), np.mean(eights, axis=0), atol=2e-5)
    assert not np.allclose(s8, embed(model, tx, 1), atol=1e-3)
