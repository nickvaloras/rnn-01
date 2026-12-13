from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import N_ACTIONS


class WalkerGRU(nn.Module):
    """GRU that sees (action_t, obs_t) and predicts obs_{t+1}.

    Hidden-state noise (sigma) is injected after every update during training,
    which (with an activity penalty and weight decay) favours compact, robust codes.
    """

    def __init__(self, n_obs: int = 16, hidden: int = 64, sigma: float = 0.0):
        super().__init__()
        self.n_obs, self.hidden, self.sigma = n_obs, hidden, sigma
        self.cell = nn.GRUCell(N_ACTIONS + n_obs, hidden)
        self.readout = nn.Linear(hidden, n_obs)

    def forward(self, act, obs, noise: bool | None = None):
        """act: [B,T], obs: [B,T+1] (only obs[:, :T] is fed). Returns logits [B,T,n_obs], hiddens [B,T,H]."""
        noise = self.training if noise is None else noise
        B, T = act.shape
        x = torch.cat([F.one_hot(act, N_ACTIONS), F.one_hot(obs[:, :T], self.n_obs)], -1).float()
        h = x.new_zeros(B, self.hidden)
        hs = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            if noise and self.sigma > 0:
                h = h + self.sigma * torch.randn_like(h)
            hs.append(h)
        H = torch.stack(hs, 1)
        return self.readout(H), H
