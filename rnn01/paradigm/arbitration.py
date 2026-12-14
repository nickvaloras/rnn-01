"""An explicit two-system model of the paradigm: memory (chaining) vs structure (a map).

Each simulated participant can answer an untaught relation (a, b) in two ways.

  MEMORY  retrieve stored pairs and chain them: RT = t0 + tau * hops, and every hop
          can fail (p_link), so accuracy = p_link ** hops. No set-up cost.
  MAP     place items on an internal line and read the relation off it. Set-up cost
          C_build = c_item * n * (1 - s) (s = strength of a line *schema* carried over
          from earlier environments). Reading is a noisy comparison, so close items
          are slow and error-prone: RT = t0_map + beta / d, accuracy = Phi(d / sigma_map)
          (the symbolic distance effect).

Cost arbitration. Before committing in an environment the participant weighs the
expected cost of each system over the Q = q_per_item * (n-1) inference queries it expects:

  cost_mem = Q * E_d[ RT_mem(d) + lam * err_mem(d) ]
  cost_map = C_build + Q * E_d[ RT_map(d) + lam * err_map(d) ]
  P(map)   = sigmoid( (cost_mem - cost_map) / (temp * Q) )

Schema learning. Using a map in a line environment strengthens the line schema
(s <- s + eta (1 - s)); merely seeing a line (memory) strengthens it a little (eta_seen).

Structural revision (Env 4, Phase 2). The two ends are revealed to be neighbours.
  chainer: adds one more stored pair; shortest chains now wrap, so ring answers come free.
  map user: the line map predicts the ends are n-1 apart; the feedback says 1. Either
     PATCH (keep the line map, store the end pair as an exception: wrapped queries
     answered as on a line, i.e. wrong) or REMAP (rebuild as a ring at cost
     c_item * n * (1 - s_ring)); chosen by the same cost comparison.
All times are in ms. Parameters are guesses chosen to give plausible RTs (1-3 s) and
a memory->map switch near n ~ 7 for a naive participant; the *shape* of the predictions,
not the numbers, is the point.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import norm

from .design import Env, adjacent_pairs, displacement, paradigm


@dataclass
class Params:
    t0: float = 900.0          # memory: base RT
    tau: float = 320.0         # memory: ms per chained link
    p_link: float = 0.96       # memory: per-link reliability
    t0_map: float = 1000.0     # map: base RT
    beta: float = 900.0        # map: distance-effect amplitude (RT = t0_map + beta / d)
    sigma_map: float = 0.55    # map: positional noise (items)
    lam: float = 2500.0        # cost of an error, in ms
    c_item: float = 1800.0     # map build cost per item at zero schema
    q_per_item: float = 2.0    # inference queries expected per item (Q = q_per_item * (n-1))
    temp: float = 150.0        # arbitration softness (ms per query)
    s0: float = 0.10           # line schema before Env 1
    eta: float = 0.45          # schema gain after using a map on a line
    eta_seen: float = 0.08     # schema gain after solving a line from memory
    s_ring: float = 0.15       # ring schema (lifetime prior; nothing in the study trains it)
    rt_sd: float = 0.25        # lognormal RT noise


def query_distances(n):
    """Hop distances of all untaught (non-adjacent) pairs on a line of n items."""
    return np.array([j - i for i in range(n) for j in range(i + 2, n)], float)


def rt_mem(d, P):   return P.t0 + P.tau * d
def acc_mem(d, P):  return P.p_link ** d
def rt_map(d, P):   return P.t0_map + P.beta / d
def acc_map(d, P):  return norm.cdf(d / P.sigma_map)


def costs(n, s, P, dense=False):
    d = np.ones(1) if dense else query_distances(n)
    if d.size == 0:
        d = np.ones(1)
    Q = P.q_per_item * (n - 1)
    mem = Q * np.mean(rt_mem(d, P) + P.lam * (1 - acc_mem(d, P)))
    mp = P.c_item * n * (1 - s) + Q * np.mean(rt_map(d, P) + P.lam * (1 - acc_map(d, P)))
    return mem, mp


def p_map(n, s, P, dense=False):
    mem, mp = costs(n, s, P, dense)
    Q = P.q_per_item * (n - 1)
    return 1 / (1 + np.exp(-np.clip((mem - mp) / (P.temp * Q), -50, 50)))


def sample_params(rng, k, P=Params()):
    """A population of k participants with individual differences."""
    out = []
    for _ in range(k):
        out.append(replace(
            P,
            tau=max(120, rng.normal(P.tau, 80)),
            p_link=float(np.clip(rng.normal(P.p_link, 0.02), 0.85, 0.995)),
            beta=max(200, rng.normal(P.beta, 200)),
            sigma_map=max(0.25, rng.normal(P.sigma_map, 0.12)),
            lam=max(500, rng.normal(P.lam, 600)),
            c_item=max(500, P.c_item * rng.lognormal(0, 0.35)),
            s0=float(np.clip(rng.normal(P.s0, 0.06), 0, 0.6)),
        ))
    return out


def run_sequence(P, ns, rng, dense_first=True):
    """Walk one participant through line environments of sizes ns (first is dense Env 1).
    Returns per-env (s_before, P(map), used_map) and the final schema."""
    s = P.s0
    hist = []
    for k, n in enumerate(ns):
        dense = dense_first and k == 0
        pm = p_map(n, s, P, dense)
        used = rng.random() < pm
        hist.append((s, pm, used))
        s = s + (P.eta if used else P.eta_seen) * (1 - s)
    return hist, s


def simulate_test(P, env: Env, strategy, rng, reps=1, line_map=True):
    """Sample RTs/accuracy on the env's Hamiltonian test for a strategy.
    strategy: 'memory' | 'map' | 'patch' | 'remap'."""
    rows = []
    n = env.n
    for _ in range(reps):
        for a, b in env.test:
            d_line = abs(b - a)
            d_true = abs(env.rel(a, b))
            if strategy == "memory":
                d, rt, acc = d_true, rt_mem(d_true, P), acc_mem(d_true, P)
            elif strategy in ("map", "remap"):
                d, rt, acc = d_true, rt_map(d_true, P), acc_map(d_true, P)
            elif strategy == "patch":  # line map; wrapped queries answered as on a line
                rt = rt_map(d_line, P)
                acc = acc_map(d_line, P) if d_line == d_true else 0.0
                d = d_true
            rt = rt * rng.lognormal(0, P.rt_sd)
            rows.append(dict(a=a, b=b, d_line=d_line, d_true=d_true, rt=rt, correct=rng.random() < acc,
                             p_correct=acc, strategy=strategy))
    return rows


def revision_choice(P, s_line, n=9):
    """At the Phase-2 reveal: probability a map user REMAPS (vs PATCHES)."""
    env = paradigm()[4]
    wrapped = [abs(b - a) != abs(env.rel(a, b)) for a, b in env.test]
    frac_wrap = np.mean(wrapped)
    Q = P.q_per_item * (n - 1)
    patch_cost = Q * frac_wrap * P.lam                       # wrapped queries answered wrong
    remap_cost = P.c_item * n * (1 - P.s_ring)
    surprise = 1.0                                              # PE: predicted n-1, observed 1 -- same for all
    x = (patch_cost * surprise - remap_cost) / (P.temp * Q)
    return 1 / (1 + np.exp(-x))


def slope_classifier_accuracy(n, P=Params(), reps=1, k=4000, seed=0):
    """How well does the Hamiltonian test of an n-item line tell a chainer from a map user,
    classifying each simulated participant by the sign of their RT~distance slope."""
    from .design import make_env
    rng = np.random.default_rng(seed)
    env = make_env("x", n)
    pop = sample_params(rng, k, P)
    ok = 0
    for i, p in enumerate(pop):
        strat = "memory" if i % 2 == 0 else "map"
        rows = simulate_test(p, env, strat, rng, reps)
        d = np.array([r["d_line"] for r in rows], float)
        rt = np.log([r["rt"] for r in rows])
        sl = np.polyfit(d, rt, 1)[0] if d.std() > 0 else rng.normal()
        ok += (sl > 0) == (strat == "memory")
    return ok / k
