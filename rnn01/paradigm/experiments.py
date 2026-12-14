"""Run simulated-participant experiments and save compact results.

  python -m rnn01.paradigm.experiments --out runs/participants

Designs (sizes of the sparse line environments between Env 1 and Env 4):
  none, [5], [12], [5, 12], [12, 5], plus a 'no Env 1' control, and an Env 3 size sweep.
"""
from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .participants import PCfg, run_design

KEEP = ("train_acc", "acc_taught", "acc_untaught", "test_acc", "test_rt", "correct", "rt",
        "pred_line", "pred_ring", "p_line", "p_ring", "d_line", "d_ring", "untaught", "pairs", "emb", "test_idx")

DESIGNS = {"Env 1 → 4": [], "Env 1 → 2(5) → 4": [5], "Env 1 → 3(12) → 4": [12], "Env 1 → 2(5) → 3(12) → 4": [5, 12],
           "Env 1 → 2(12) → 3(5) → 4": [12, 5]}
SWEEP = [5, 6, 7, 8, 10, 12, 15]


def job(args):
    name, design, seed, lr_emb, skip_env1 = args
    torch.set_num_threads(1)
    cfg = PCfg(P=48, seed=seed, lr_emb=lr_emb)
    blocks = dict(dense=0 if skip_env1 else 30, sparse=30, env4=8, phase2=30)
    res = run_design(design, cfg, blocks)
    slim = {env: [{k: v for k, v in r.items() if k in KEEP} for r in recs] for env, recs in res.items()}
    return (name, seed, lr_emb), slim


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=4); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in range(a.seeds):
        for name, d in DESIGNS.items():
            jobs.append((name, d, s, 0.1, False))
        jobs.append(("no Env 1 → 2(5) → 3(12) → 4", [5, 12], s, 0.1, True))
        for n in SWEEP:
            jobs.append((f"sweep n={n}", [n], s, 0.1, False))
        for le in (0.03, 0.3, 1.0):  # individual differences: fast binding = memory-prone
            jobs.append(("Env 1 → 2(5) → 3(12) → 4", [5, 12], s, le, False))
    t = time.time()
    results = {}
    with Pool(a.workers) as p:
        for key, slim in p.imap_unordered(job, jobs):
            results[key] = slim
            print(f"{key} done ({time.time()-t:.0f}s)", flush=True)
    with open(out / "results.pkl", "wb") as f:
        pickle.dump(results, f)


if __name__ == "__main__":
    main()
