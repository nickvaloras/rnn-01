"""Probe a meta-trained PairGRU on Env 2/3/4 as a participant meets them.

Branch probes: at chosen moments in an episode (after each training block) we freeze
the network's state and ask it about *every* ordered pair, without letting the probe
leak into the episode. For each query we record, per ponder step, the probability of
the correct answer, of the 'line' answer, and the max probability (confidence).

RT proxy ('settling time'): sum over the K+1 answer steps of (1 - confidence),
i.e. how long the network spends unsure. High = slow.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .design import all_pairs, displacement, paradigm, make_env
from .net import PairGRU
from .task import DMAX, K_PONDER, Builder, teach

torch.set_grad_enabled(False)


def load(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    m = PairGRU(cfg["hidden"]); m.load_state_dict(torch.load(run / "model.pt", weights_only=True)); m.eval()
    return m, cfg


def branch(model, h, syms, n):
    """h: [E,H] states, syms: [E,n]. Returns dict of arrays [E, n, n, K+1] for p_line, p_ring, conf, and argmax."""
    E = h.shape[0]
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    P = len(pairs)
    b = Builder(n, np.random.default_rng(0))
    X = np.zeros((E, P, K_PONDER + 1, b._row(0, 1).size), np.float32)
    for e in range(E):
        b.sym = syms[e]
        for p, (a, c) in enumerate(pairs):
            for k in range(K_PONDER + 1):
                X[e, p, k] = b._row(a, c, flag=0 if k == 0 else 1)
    X = torch.from_numpy(X.reshape(E * P, K_PONDER + 1, -1))
    h0 = h.repeat_interleave(P, 0)[None]
    lo, Hq, _ = model(X, h0)
    pr = torch.softmax(lo, -1).numpy().reshape(E, P, K_PONDER + 1, -1)
    Hq = Hq[:, -1].numpy().reshape(E, P, -1)
    out = {k: np.full((E, n, n, K_PONDER + 1), np.nan) for k in ("p_line", "p_ring", "conf")}
    out["H"] = np.zeros((E, n, n, Hq.shape[-1]), np.float32)
    for p, (a, c) in enumerate(pairs):
        dl, dr = displacement(a, c, n, "line"), displacement(a, c, n, "ring")
        out["p_line"][:, a, c] = pr[:, p, :, dl + DMAX]
        out["p_ring"][:, a, c] = pr[:, p, :, dr + DMAX]
        out["conf"][:, a, c] = pr[:, p].max(-1)
        out["H"][:, a, c] = Hq[:, p]
    return out


def run_blocks(model, env_blocks, n, E, seed):
    """env_blocks: list of (pairs, kind). Returns per-block-end branch probes and syms."""
    rng = np.random.default_rng(seed)
    builders, bounds = [], []
    for e in range(E):
        B = Builder(n, rng); seen = set(); bd = []
        for pairs, kind in env_blocks:
            teach(B, rng, pairs, kind, 1, seen=seen); bd.append(len(B.x))
        builders.append(B); bounds.append(bd)
    T = max(len(b.x) for b in builders)
    X = np.zeros((E, T, builders[0].x[0].size), np.float32)
    for e, B in enumerate(builders):
        X[e, :len(B.x)] = np.stack(B.x)
    _, H, _ = model(torch.from_numpy(X))
    syms = np.stack([b.sym for b in builders])
    probes = []
    for k in range(len(env_blocks)):
        idx = torch.tensor([bd[k] - 1 for bd in bounds])
        h = H[torch.arange(E), idx]
        probes.append(branch(model, h, syms, n))
    return probes


def summarize(pr, env_line, kind="line"):
    """Accuracy / RT by distance over untaught pairs, using the answer at the last ponder step."""
    n = env_line.n
    taught = {frozenset(p) for p in env_line.taught}
    rows = []
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            dl = abs(b - a); dr = abs(displacement(a, b, n, "ring"))
            pc = pr["p_ring" if kind == "ring" else "p_line"][:, a, b]
            rows.append(dict(a=a, b=b, d_line=dl, d_ring=dr, taught=frozenset((a, b)) in taught,
                             acc=float((pc[:, -1] > 0.5).mean()), p=float(pc[:, -1].mean()),
                             p_line=float(pr["p_line"][:, a, b, -1].mean()),
                             p_ring=float(pr["p_ring"][:, a, b, -1].mean()),
                             rt=float((1 - pr["conf"][:, a, b]).sum(-1).mean()),
                             rt_sd=float((1 - pr["conf"][:, a, b]).sum(-1).std())))
    return rows


def item_codes(pr):
    """Item code = mean query state over partners (both roles), centred. [E, n, H]."""
    H = pr["H"]; n = H.shape[1]
    mask = ~np.eye(n, dtype=bool)
    code = np.stack([(H[:, i, mask[i]].mean(1) + H[:, mask[:, i], i].mean(1)) / 2 for i in range(n)], 1)
    return code - code.mean(1, keepdims=True)


def evaluate_run(run, E=48, seed=123):
    model, cfg = load(run)
    envs = paradigm(cfg.get("n2", 5), cfg.get("n3", 12))
    e4, e4b = envs[3], envs[4]
    res = {"config": cfg}
    adj = e4.taught
    blocks = [(adj, "line")] * 3 + [(e4b.taught, "ring")] * 3
    probes = run_blocks(model, blocks, 9, E, seed)
    res["env4"] = [summarize(p, e4, "line" if k < 3 else "ring") for k, p in enumerate(probes)]
    codes = [item_codes(p) for p in probes]
    for name, env in (("env2", envs[1]), ("env3", envs[2]), ("env1", envs[0])):
        reps = 1 if len(env.taught) > env.n else 3
        pr = run_blocks(model, [(env.taught, "line")] * reps, env.n, E, seed + 1)[-1]
        res[name] = summarize(pr, env)
    return res, codes, model


if __name__ == "__main__":
    import argparse, pickle
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); a = ap.parse_args()
    for r in a.runs:
        res, codes, _ = evaluate_run(r)
        (Path(r) / "eval.json").write_text(json.dumps(res, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)))
        np.save(Path(r) / "codes.npy", np.stack(codes))
        p1 = [x for x in res["env4"][2] if not x["taught"]]
        print(r, "env4 p1 untaught acc", np.mean([x["acc"] for x in p1]).round(3))
