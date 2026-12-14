"""The four-environment paradigm, as data.

Every environment is a set of n items on a hidden 1-D structure. The participant
(or network) is *taught* some pairwise relations with feedback and *tested* on
others without feedback. The relation of an ordered pair (a, b) is the signed
shortest-path displacement from a to b (line: b - a; ring: wrapped, |d| <= n//2).

  Env 1  n=9   line   taught: all 36 pairs          (baseline; teaches the task)
  Env 2  n=5   line   taught: adjacent pairs only    (small; memory should suffice)
  Env 3  n=N3  line   taught: adjacent pairs only    (large; a map should pay off)
  Env 4  n=9   line -> ring: adjacent pairs, then Phase 2 adds the (first, last) pair

Tests are one-pass Hamiltonian paths: a route that visits every item once, so each
of the n-1 test relations links two consecutive stops. Only untaught pairs are
allowed. Paths are curated (exhaustive search) to spread inferential distance as
widely as possible, so RT-vs-distance slopes can separate chaining (RT rises with
distance) from map use (RT falls with distance: the symbolic distance effect).
For Env 4 the search also wants pairs whose line and ring distances disagree.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


def displacement(a, b, n, kind="line"):
    d = b - a
    if kind == "ring":
        d = (d + n // 2) % n - n // 2
    return d


def adjacent_pairs(n, kind="line"):
    p = [(i, i + 1) for i in range(n - 1)]
    if kind == "ring":
        p.append((n - 1, 0))
    return p


def all_pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


@dataclass
class Env:
    name: str
    n: int
    kind: str                       # structure the feedback follows: line | ring
    taught: list                    # unordered pairs (i<j) taught with feedback
    test: list = field(default_factory=list)   # ordered pairs (a, b) along the Hamiltonian route
    route: list = field(default_factory=list)  # item order of the route

    def rel(self, a, b):
        return displacement(a, b, self.n, self.kind)


def _score(route, n, ring_too):
    d = np.array([abs(b - a) for a, b in zip(route, route[1:])])
    s = len(set(d)) * 10 + d.std() * 3            # many distinct distances, wide spread
    if ring_too:
        r = np.minimum(d, n - d)
        cross = (d != r).sum()                     # pairs whose shortest ring path wraps
        s += 4 * min(cross, 3) + len(set(zip(d, r))) * 2
        c = np.corrcoef(d, r)[0, 1] if r.std() > 0 else 1.0
        s -= 5 * abs(c)
    return s


@lru_cache(None)
def curated_route(n: int, ring_too: bool = False, seed: int = 0):
    """Best Hamiltonian route over untaught pairs (non-adjacent; and not (0,n-1) if ring_too)."""
    banned = {frozenset(p) for p in adjacent_pairs(n, "ring" if ring_too else "line")}
    best, best_s = None, -1e9
    rng = np.random.default_rng(seed)
    if n <= 10:
        cands = itertools.permutations(range(n))
    else:  # random search for big n
        cands = (tuple(rng.permutation(n)) for _ in range(300_000))
    for route in cands:
        if route[0] > route[-1]:
            continue  # reversal symmetry
        if any(frozenset((a, b)) in banned for a, b in zip(route, route[1:])):
            continue
        s = _score(route, n, ring_too)
        if s > best_s:
            best, best_s = route, s
    return [int(x) for x in best]


def make_env(name, n, kind="line", dense=False, ring_too=False):
    taught = all_pairs(n) if dense else [tuple(sorted(p)) for p in adjacent_pairs(n, kind)]
    route = curated_route(n, ring_too)
    return Env(name, n, kind, taught, list(zip(route, route[1:])), route)


def paradigm(n2=5, n3=12):
    """The four environments. Env 4 is returned twice: Phase 1 (line) and Phase 2 (ring revealed)."""
    e1 = make_env("Env 1", 9, dense=True)
    e2 = make_env("Env 2", n2)
    e3 = make_env("Env 3", n3)
    e4 = make_env("Env 4 · phase 1", 9, ring_too=True)
    e4b = Env("Env 4 · phase 2", 9, "ring", e4.taught + [(0, 8)], e4.test, e4.route)
    return [e1, e2, e3, e4, e4b]


if __name__ == "__main__":
    for e in paradigm():
        d = [abs(b - a) for a, b in e.test]
        print(f"{e.name:16s} n={e.n:2d} route={e.route}  line d={d}  rel={[e.rel(a, b) for a, b in e.test]}")
