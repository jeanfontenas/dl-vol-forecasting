"""The environment runs the project: Python 3.12 and PyTorch on the CPU."""

from __future__ import annotations

import sys

import torch


def test_python_is_3_12() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_tensors_live_on_cpu() -> None:
    assert torch.zeros(1).device.type == "cpu"


def test_gru_forward_and_backward_on_cpu() -> None:
    """A batch of the reference shape (256, 22, 5) goes through a GRU and back."""
    torch.manual_seed(0)
    gru = torch.nn.GRU(input_size=5, hidden_size=32, batch_first=True)
    head = torch.nn.Linear(32, 1)
    x = torch.randn(256, 22, 5)

    out, _ = gru(x)                      # out: (256, 22, 32), one state per day
    z = head(out[:, -1]).squeeze(-1)     # last hidden state -> one forecast per sample
    assert z.shape == (256,)

    z.pow(2).mean().backward()
    for p in [*gru.parameters(), *head.parameters()]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
