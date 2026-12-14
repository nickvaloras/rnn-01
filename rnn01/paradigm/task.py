"""Episodes for the in-context RNN: an environment is learned *within* one episode.

Every episode draws fresh symbols for the items (16-symbol vocabulary), so nothing
about a particular item carries over; only how-to-learn-a-structure can (the prior,
in the weights). An episode is a list of trials.

  training trial : query (a, b) -> K ponder steps (pair still on screen) -> feedback step
  test trial     : query (a, b) -> K ponder steps, no feedback

The network answers at the query step and at every ponder step (signed displacement,
one of 2*DMAX+1 classes). Being scored at every step rewards answering early when it
can, so the number of steps it needs to become confident is an RT proxy.

Episode kinds used for meta-training ("lifetime / earlier environments"):
  dense  line or ring, every pair taught once (like Env 1)
  sparse line, adjacent pairs taught in R shuffled blocks (like Env 2/3/4), tested on
         random untaught pairs
Env 4 is assembled explicitly in `env4_episode` (phase 1 line, test, phase 2 reveal, test).
"""
from __future__ import annotations

import numpy as np
import torch

from .design import adjacent_pairs, all_pairs, displacement

N_OBS = 16
DMAX = 14
N_CLS = 2 * DMAX + 1
K_PONDER = 4
IN_DIM = 2 * N_OBS + N_CLS + 3   # a, b, feedback, flags[query, ponder, feedback]


class Builder:
    """Accumulates one episode as step rows."""

    def __init__(self, n, rng):
        self.n = n
        self.sym = rng.choice(N_OBS, n, replace=False)
        self.x, self.y, self.w, self.tag = [], [], [], []

    def _row(self, a, b, fb=None, flag=0):
        v = np.zeros(IN_DIM, np.float32)
        v[self.sym[a]] = 1
        v[N_OBS + self.sym[b]] = 1
        if fb is not None:
            v[2 * N_OBS + fb + DMAX] = 1
        v[2 * N_OBS + N_CLS + flag] = 1
        return v

    def trial(self, a, b, d, feedback=True, weight=1.0, tag=None):
        for k in range(K_PONDER + 1):
            self.x.append(self._row(a, b, flag=0 if k == 0 else 1))
            self.y.append(d + DMAX); self.w.append(weight); self.tag.append(tag)
        if feedback:
            self.x.append(self._row(a, b, fb=d, flag=2))
            self.y.append(0); self.w.append(0.0); self.tag.append(None)


def _orient(rng, i, j):
    return (i, j) if rng.random() < 0.5 else (j, i)


def teach(B, rng, pairs, kind, reps, first_w=0.25, seen=None):
    seen = set() if seen is None else seen
    for _ in range(reps):
        for idx in rng.permutation(len(pairs)):
            a, b = _orient(rng, *pairs[idx])
            key = frozenset((a, b))
            B.trial(a, b, displacement(a, b, B.n, kind), True, 1.0 if key in seen else first_w)
            seen.add(key)
    return seen


def meta_episode(rng, spec, n_test=8):
    """spec = (kind, n, regime) with regime 'dense' | 'sparse'."""
    kind, n, regime = spec
    B = Builder(n, rng)
    if regime == "dense":
        pairs = all_pairs(n)
        teach(B, rng, pairs, kind, reps=1)
        test = [pairs[i] for i in rng.choice(len(pairs), min(n_test, len(pairs)), replace=False)]
    else:
        pairs = [tuple(sorted(p)) for p in adjacent_pairs(n, kind)]
        teach(B, rng, pairs, kind, reps=3)
        untaught = [p for p in all_pairs(n) if p not in set(pairs)]
        test = [untaught[i] for i in rng.choice(len(untaught), min(n_test, len(untaught)), replace=False)]
    for i, j in test:
        a, b = _orient(rng, i, j)
        B.trial(a, b, displacement(a, b, n, kind), feedback=False, weight=2.0)
    return B


def collate(builders):
    T = max(len(b.x) for b in builders)
    X = np.zeros((len(builders), T, IN_DIM), np.float32)
    Y = np.zeros((len(builders), T), np.int64)
    W = np.zeros((len(builders), T), np.float32)
    for i, b in enumerate(builders):
        L = len(b.x)
        X[i, :L] = np.stack(b.x); Y[i, :L] = b.y; W[i, :L] = b.w
    return torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(W)


def sample_batch(rng, batch, mixture):
    """mixture: list of (weight, spec)."""
    w = np.array([m[0] for m in mixture], float); w /= w.sum()
    idx = rng.choice(len(mixture), batch, p=w)
    return collate([meta_episode(rng, mixture[i][1]) for i in idx])


def env4_episode(rng, env_p1, env_p2, reps1=3, reps2=3):
    """Env 4 as the participant meets it. Tags mark test trials: ('p1'|'p2', a, b)."""
    n = env_p1.n
    B = Builder(n, rng)
    seen = teach(B, rng, env_p1.taught, "line", reps1)
    marks = {"p1_end": None}
    for a, b in env_p1.test:
        B.trial(a, b, displacement(a, b, n, "line"), feedback=False, tag=("p1", a, b))
    marks["p1_end"] = len(B.x)
    teach(B, rng, env_p2.taught, "ring", reps2, seen=seen)
    marks["p2_train_end"] = len(B.x)
    for a, b in env_p2.test:
        B.trial(a, b, displacement(a, b, n, "ring"), feedback=False, tag=("p2", a, b))
    return B, marks


def line_episode(rng, env, reps=3):
    """Env 2/3-style episode with its curated Hamiltonian test."""
    B = Builder(env.n, rng)
    teach(B, rng, env.taught, env.kind, 1 if len(env.taught) > env.n else reps)
    for a, b in env.test:
        B.trial(a, b, env.rel(a, b), feedback=False, tag=("t", a, b))
    return B
