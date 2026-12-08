"""Network of the paper (Section 3.2.1): 4 hidden layers of 30 ELU units, linear output (88 implied vols)."""

import torch
import torch.nn as nn


class VolSurfaceNet(nn.Module):
    def __init__(self, n_params: int = 11, n_outputs: int = 88, hidden: int = 30, n_hidden_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(n_params, hidden), nn.ELU()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ELU()]
        layers += [nn.Linear(hidden, n_outputs)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
