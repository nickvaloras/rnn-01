"""Random walks on graphs with per-episode shuffled observations.

Shared action vocabulary (5): 0=left/west, 1=right/east, 2=up/north/parent, 3=down/south, 4=stay.
Each world exposes a subset of moves to the random-walk policy (plus stay); a move
that would leave the graph (a wall) leaves the agent in place.

  line  : nodes 0..L-1, left/right, walls at both ends
  ring  : nodes 0..L-1, left/right wrap around (no anchors at all)
  tree  : complete binary tree of depth D (2^(D+1)-1 nodes); left/right = children, up = parent
  grid  : W x H lattice; left/right/up/down

Every episode the nodes receive distinct symbols drawn at random from `n_obs` symbols,
so observation identity never carries information about position across episodes.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

LEFT, RIGHT, UP, DOWN, STAY = 0, 1, 2, 3, 4
N_ACTIONS = 5
POLICY_ACTIONS = {"line": [LEFT, RIGHT, STAY], "ring": [LEFT, RIGHT, STAY],
                  "tree": [LEFT, RIGHT, UP, STAY], "grid": [LEFT, RIGHT, UP, DOWN, STAY]}


@lru_cache(None)
def world(kind: str, size):
    """Return (transition table [n,5] int, layout xy [n,2] float)."""
    if kind in ("line", "ring"):
        L = int(size); n = L
        T = np.tile(np.arange(n)[:, None], (1, N_ACTIONS))
        idx = np.arange(n)
        if kind == "line":
            T[:, LEFT] = np.maximum(idx - 1, 0); T[:, RIGHT] = np.minimum(idx + 1, n - 1)
            xy = np.stack([idx, np.zeros(n)], 1).astype(float)
        else:
            T[:, LEFT] = (idx - 1) % n; T[:, RIGHT] = (idx + 1) % n
            a = 2 * np.pi * idx / n; xy = np.stack([np.sin(a), np.cos(a)], 1)
    elif kind == "tree":
        D = int(size); n = 2 ** (D + 1) - 1
        T = np.tile(np.arange(n)[:, None], (1, N_ACTIONS))
        xy = np.zeros((n, 2))
        for i in range(n):
            l, r = 2 * i + 1, 2 * i + 2
            if l < n: T[i, LEFT] = l
            if r < n: T[i, RIGHT] = r
            if i > 0: T[i, UP] = (i - 1) // 2
            depth = int(np.floor(np.log2(i + 1))); k = i - (2 ** depth - 1)
            xy[i] = ((k + 0.5) / 2 ** depth, -depth)
    elif kind == "grid":
        W, H = size; n = W * H
        T = np.tile(np.arange(n)[:, None], (1, N_ACTIONS))
        xy = np.zeros((n, 2))
        for i in range(n):
            x, y = i % W, i // W
            xy[i] = (x, y)
            if x > 0: T[i, LEFT] = i - 1
            if x < W - 1: T[i, RIGHT] = i + 1
            if y > 0: T[i, DOWN] = i - W
            if y < H - 1: T[i, UP] = i + W
    else:
        raise ValueError(kind)
    T.setflags(write=False)
    return T, xy


def n_nodes(kind, size):
    return world(kind, tuple(size) if isinstance(size, list) else size)[0].shape[0]


def geodesic(kind, size):
    T, _ = world(kind, tuple(size) if isinstance(size, list) else size)
    n = T.shape[0]
    D = np.full((n, n), np.inf); np.fill_diagonal(D, 0)
    for i in range(n):
        frontier, d = [i], 0
        while frontier:
            d += 1; nxt = []
            for u in frontier:
                for v in T[u]:
                    if D[i, v] == np.inf: D[i, v] = d; nxt.append(v)
            frontier = nxt
    return D


def as_specs(world_kind, sizes):
    """('line', [8,9]) -> [('line',8),('line',9)];  ('mix', [['line',10],['ring',10]]) -> list of tuples."""
    if world_kind == "mix":
        return [(k, tuple(s) if isinstance(s, list) else s) for k, s in sizes]
    return [(world_kind, tuple(s) if isinstance(s, list) else s) for s in sizes]


def sample_batch(rng: np.random.Generator, batch: int, specs, n_steps: int, n_obs: int):
    """specs: list of (kind, size). Returns dict of tensors.

    act[t]: action at step t (pos[t] -> pos[t+1]); obs[t]: symbol at pos[t];
    revisit[t]: pos[t+1] was already seen at some step <= t (target is predictable).
    world_id: index into specs.
    """
    wid = rng.integers(0, len(specs), size=batch)
    Tb = np.zeros((batch, n_obs, N_ACTIONS), dtype=np.int64)
    allowed = np.zeros((batch, N_ACTIONS), dtype=bool)
    nn_ = np.zeros(batch, dtype=np.int64)
    for j, (k, s) in enumerate(specs):
        T, _ = world(k, s)
        assert T.shape[0] <= n_obs, f"{k}{s}: need >= {T.shape[0]} symbols"
        m = wid == j
        Tb[m, :T.shape[0]] = T
        allowed[m] = np.isin(np.arange(N_ACTIONS), POLICY_ACTIONS[k])
        nn_[m] = T.shape[0]
    # sample actions uniformly from each world's allowed set
    act = np.argmax(rng.random((batch, n_steps, N_ACTIONS)) * allowed[:, None, :], -1)
    pos = np.empty((batch, n_steps + 1), dtype=np.int64)
    pos[:, 0] = (rng.random(batch) * nn_).astype(np.int64)
    ar = np.arange(batch)
    for t in range(n_steps):
        pos[:, t + 1] = Tb[ar, pos[:, t], act[:, t]]
    perm = np.argsort(rng.random((batch, n_obs)), axis=1)
    obs = np.take_along_axis(perm, pos, axis=1)
    seen = np.zeros((batch, n_obs), dtype=bool)
    seen[ar, pos[:, 0]] = True
    revisit = np.zeros((batch, n_steps), dtype=bool)
    for t in range(n_steps):
        revisit[:, t] = seen[ar, pos[:, t + 1]]
        seen[ar, pos[:, t + 1]] = True
    return dict(act=torch.from_numpy(act), obs=torch.from_numpy(obs), pos=torch.from_numpy(pos),
                L=torch.from_numpy(nn_), world_id=torch.from_numpy(wid), revisit=torch.from_numpy(revisit))
