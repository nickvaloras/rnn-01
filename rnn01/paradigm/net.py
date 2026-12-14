from __future__ import annotations

import torch.nn as nn

from .task import IN_DIM, N_CLS


class PairGRU(nn.Module):
    """GRU that reads trials step by step and answers with a signed displacement."""

    def __init__(self, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Linear(IN_DIM, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, N_CLS)

    def forward(self, x, h0=None):
        H, hT = self.gru(self.inp(x), h0)
        return self.out(H), H, hT
