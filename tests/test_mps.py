"""The Apple GPU ("mps"): never chosen by default, a warning when asked for, and the comparison of its field with the
CPU's, which runs only where an Apple GPU is present and LAMINAR_TEST_MPS=1 is set."""
import os
import warnings

import numpy as np
import pytest
import torch

from laminar import Laminar
from laminar.config import Config
from laminar.encoder import Encoder
from laminar.model import MPS_WARNING, _resolve_device, default_device
from laminar.vocab import Vocabulary

from .conftest import GENES, TINY


def tiny_parts() -> tuple[Encoder, Config, Vocabulary]:
    cfg = Config.from_dict(TINY)
    return Encoder(len(GENES), cfg), cfg, Vocabulary(GENES)


def ours(seen: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in seen if str(w.message) == MPS_WARNING]


@pytest.mark.parametrize("cuda", [False, True])
def test_the_default_device_is_never_the_apple_gpu(monkeypatch, cuda):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert default_device() == ("cuda" if cuda else "cpu")
    assert _resolve_device(None).type == ("cuda" if cuda else "cpu")


@pytest.mark.parametrize("device", ["mps", "mps:0", torch.device("mps")])
def test_asking_for_the_apple_gpu_warns(device):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert _resolve_device(device).type == "mps"
    assert len(ours(seen)) == 1 and ours(seen)[0].category is UserWarning
    assert "differ from the CPU" in MPS_WARNING and 'device="cpu"' in MPS_WARNING


def test_a_model_on_the_apple_gpu_warns_once_before_it_is_moved():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            Laminar(*tiny_parts(), device="mps")
        except RuntimeError:   # where the Apple GPU is absent or cannot allocate, the move fails after the warning
            pass
    assert len(ours(seen)) == 1 and ours(seen)[0].category is UserWarning


@pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu"), "cuda"])
def test_no_warning_off_the_apple_gpu(device, model_dir):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert _resolve_device(device).type in ("cuda", "cpu")
        if device != "cuda":
            assert Laminar(*tiny_parts(), device=device).device.type in ("cuda", "cpu")
            assert Laminar.from_pretrained(model_dir, device=device).device.type in ("cuda", "cpu")
    assert not ours(seen)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
@pytest.mark.skipif(os.environ.get("LAMINAR_TEST_MPS") != "1",
                    reason="set LAMINAR_TEST_MPS=1 to run it: on some versions of PyTorch and macOS the Apple GPU path "
                           "ends the interpreter, which no xfail can catch")
@pytest.mark.xfail(strict=False, reason="on an Apple M2 with torch 2.5.1 the bin sums on mps differ from the CPU's far "
                                        "beyond rounding")
def test_embed_on_an_apple_gpu_equals_the_cpu(model_dir, section):
    on_cpu = Laminar.from_pretrained(model_dir, device="cpu").embed(section, offsets=1, verbose=False)
    with pytest.warns(UserWarning, match="differ from the CPU"):
        model = Laminar.from_pretrained(model_dir, device="mps")
    on_mps = model.embed(section, offsets=1, verbose=False)
    assert on_mps.meta["precision"] == "float32" and on_mps.n_embedded == on_cpu.n_embedded
    assert np.allclose(on_mps.bin_sum, on_cpu.bin_sum, atol=1e-4)
