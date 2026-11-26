"""The 5 networks: output shape, parameter counts, seeds, dropout.

Run `pytest tests/test_models.py -s -k table` to print the parameter table.
"""

from __future__ import annotations

import pytest
import torch

from volforecast.config import Config, load_base_config
from volforecast.features import INFO_SETS
from volforecast.models import build_model, count_parameters
from volforecast.utils import set_seed

ARCHS = ["mlp", "cnn", "lstm", "gru", "transformer"]
SPEC_PARAMS = {"mlp": 9200, "cnn": 3000, "lstm": 5000, "gru": 3800, "transformer": 9000}  # design sizes
BASE_MODEL = load_base_config()["model"]


def _model_cfg(arch: str, info: str = "full", window: int = 22, dropout: float = 0.1) -> Config:
    return {**BASE_MODEL, "arch": arch, "info": info, "window": window, "dropout": dropout}


def expected_params(arch: str, window: int, f: int, h: int = 32) -> int:
    """Parameter counts written out from the layer sizes of models.py (weights + biases)."""
    if arch == "mlp":
        return (window * f * 64 + 64) + (64 * 32 + 32) + (32 + 1)
    if arch == "cnn":
        return (f * 16 * 3 + 16) + 3 * (16 * 16 * 3 + 16) + (16 * window + 1)
    if arch in ("lstm", "gru"):
        gates = 4 if arch == "lstm" else 3  # PyTorch keeps two biases per gate
        return gates * (f * h + h * h + 2 * h) + (h + 1)
    attention = 3 * (h * h + h) + (h * h + h)  # queries, keys, values, then output projection
    feed_forward = (h * 64 + 64) + (64 * h + h)
    return (f * h + h) + attention + feed_forward + 2 * (2 * h) + (h + 1)  # 2 layer norms, head


@pytest.mark.parametrize("info", list(INFO_SETS))
@pytest.mark.parametrize("arch", ARCHS)
def test_output_shape_and_parameter_count(arch: str, info: str) -> None:
    f = len(INFO_SETS[info])
    model = build_model(_model_cfg(arch, info))
    assert model(torch.randn(7, 22, f)).shape == (7,)
    assert count_parameters(model) == expected_params(arch, 22, f)


@pytest.mark.parametrize("window", [5, 66, 132])
@pytest.mark.parametrize("arch", ARCHS)
def test_other_windows(arch: str, window: int) -> None:
    model = build_model(_model_cfg(arch, window=window))
    assert model(torch.randn(3, window, 5)).shape == (3,)
    assert count_parameters(model) == expected_params(arch, window, 5)


def test_parameter_table_is_within_20_percent_of_section_5_2() -> None:
    print(f"\n{'arch':12s} {'real':>6s} {'spec':>6s} {'gap':>7s}")
    for arch, spec in SPEC_PARAMS.items():
        real = count_parameters(build_model(_model_cfg(arch)))
        print(f"{arch:12s} {real:6d} {spec:6d} {100 * (real / spec - 1):+6.1f}%")
        assert abs(real / spec - 1) < 0.20


@pytest.mark.parametrize("arch", ARCHS)
def test_same_seed_same_network(arch: str) -> None:
    x = torch.randn(4, 22, 5)
    outputs = []
    for _ in range(2):
        set_seed(0)
        model = build_model(_model_cfg(arch)).train()  # train mode: dropout draws as well
        outputs.append(model(x))
    assert torch.equal(outputs[0], outputs[1])
    set_seed(1)
    assert not torch.equal(build_model(_model_cfg(arch)).train()(x), outputs[0])


@pytest.mark.parametrize("arch", ARCHS)
def test_dropout_is_wired_and_switched_off_at_zero(arch: str) -> None:
    """Dropout at its natural place in every network: dropout 0 -> train mode = eval mode;
    dropout 0.5 -> they differ."""
    x = torch.randn(16, 22, 5)
    set_seed(0)
    model = build_model(_model_cfg(arch, dropout=0.0))
    assert torch.allclose(model.train()(x), model.eval()(x), atol=1e-6)
    set_seed(0)
    model = build_model(_model_cfg(arch, dropout=0.5))
    assert not torch.allclose(model.train()(x), model.eval()(x), atol=1e-6)


def test_unknown_architecture_is_refused() -> None:
    with pytest.raises(ValueError):
        build_model(_model_cfg("resnet"))


@pytest.mark.slow
@pytest.mark.parametrize("arch", ARCHS)
def test_network_memorises_256_examples(arch: str) -> None:
    """Random inputs, random targets: a working network can learn them by heart."""
    set_seed(0)
    x, z = torch.randn(256, 22, 5), torch.randn(256)
    model = build_model(_model_cfg(arch, dropout=0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(600):
        optimizer.zero_grad()
        loss = ((model(x) - z) ** 2).mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05  # the variance of z is about 1
