"""The 5 networks (mlp, cnn, lstm, gru, transformer), with one dropout value for all.

Every network maps x of shape (B, L, F) - B examples, L days, F features,
oldest day first - to z_hat of shape (B,), the forecast of the normalised
target. A network is a class that inherits from nn.Module: __init__ declares
its layers, forward says how they are chained; PyTorch then finds the
parameters and computes the gradients by itself.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from volforecast.config import Config
from volforecast.features import INFO_SETS

# Widths fixed in advance, the same in every configuration (not studied)
MLP_SIZES = (64, 32)
CNN_FILTERS, CNN_KERNEL, CNN_DILATIONS = 16, 3, (1, 2, 4, 8)
TRANSFORMER_D, TRANSFORMER_HEADS, TRANSFORMER_FF = 32, 2, 64


class MLP(nn.Module):
    """Flatten L*F -> 64 -> 32 -> 1, ReLU, dropout after each hidden layer."""

    def __init__(self, window: int, n_features: int, dropout: float) -> None:
        super().__init__()  # runs nn.Module's own set-up first
        layers: list[nn.Module] = [nn.Flatten()]
        width = window * n_features
        for size in MLP_SIZES:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)  # applies the layers one after the other

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CausalConv(nn.Module):
    """Conv1d padded on the left only: the output at day s sees days <= s."""

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, channels, L)
        return self.conv(F.pad(x, (self.left_pad, 0)))


class TDNN(nn.Module):
    """cnn: 4 causal dilated convolutions (receptive field 31 days), flatten, linear."""

    def __init__(self, window: int, n_features: int, dropout: float) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        channels = n_features
        for dilation in CNN_DILATIONS:
            blocks += [CausalConv(channels, CNN_FILTERS, CNN_KERNEL, dilation), nn.ReLU()]
            channels = CNN_FILTERS
        self.conv = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)  # dropout before the final linear layer
        self.head = nn.Linear(CNN_FILTERS * window, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2))  # Conv1d wants (B, channels, time)
        return self.head(self.dropout(h.flatten(1))).squeeze(-1)


class RecurrentNet(nn.Module):
    """lstm or gru: 1 layer, last hidden state, dropout, Linear(hidden -> 1)."""

    CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}

    def __init__(self, cell: str, n_features: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.rnn = self.CELLS[cell](n_features, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)  # nn.GRU's own dropout only acts between stacked layers
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.rnn(x)  # (B, L, hidden): the hidden state after each day
        return self.head(self.dropout(states[:, -1])).squeeze(-1)


class SinusoidalEncoding(nn.Module):
    """Adds the fixed sine/cosine position code of Vaswani et al. (2017); no parameter."""

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        code = torch.zeros(max_len, d_model)
        code[:, 0::2] = torch.sin(position * freq)
        code[:, 1::2] = torch.cos(position * freq)
        self.register_buffer("code", code)  # a buffer: saved with the model, never trained

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.code[: x.shape[1]]


class TransformerNet(nn.Module):
    """Projection F -> 32, positions, 1 encoder layer (2 heads, ff 64), last position, linear."""

    def __init__(self, window: int, n_features: int, dropout: float) -> None:
        super().__init__()
        self.proj = nn.Linear(n_features, TRANSFORMER_D)
        self.positions = SinusoidalEncoding(TRANSFORMER_D, window)
        # dropout always passed explicitly (PyTorch's default is 0.1); no causal
        # mask is needed, since every day of the window is <= t
        self.encoder = nn.TransformerEncoderLayer(TRANSFORMER_D, TRANSFORMER_HEADS, TRANSFORMER_FF,
                                                  dropout=dropout, batch_first=True)
        self.head = nn.Linear(TRANSFORMER_D, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.positions(self.proj(x)))
        return self.head(h[:, -1]).squeeze(-1)


def build_model(model_cfg: Config) -> nn.Module:
    """The network described by the `model` section of a configuration."""
    arch, window, dropout = model_cfg["arch"], model_cfg["window"], model_cfg["dropout"]
    n_features = len(INFO_SETS[model_cfg["info"]])
    if arch == "mlp":
        return MLP(window, n_features, dropout)
    if arch == "cnn":
        return TDNN(window, n_features, dropout)
    if arch in RecurrentNet.CELLS:
        return RecurrentNet(arch, n_features, model_cfg["hidden"], dropout)
    if arch == "transformer":
        return TransformerNet(window, n_features, dropout)
    raise ValueError(f"unknown architecture {arch!r}")


def count_parameters(model: nn.Module) -> int:
    """Number of trained parameters (buffers such as the position code excluded)."""
    return sum(p.numel() for p in model.parameters())
