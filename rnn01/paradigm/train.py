"""Meta-train a PairGRU under one 'prior' curriculum. Resumable.

Curricula (weights over episode kinds) stand for what a participant brings to Env 4:
  E1        dense 9-item lines (Env 1-like) only
  E1+E2     + sparse small lines (n=5)
  E1+E3     + sparse large lines (n=N3)
  E1+E2+E3  + both
All include dense rings (odd n, 20%) as a generic 'circles exist' lifetime prior,
except the *-noring variant. Nothing in meta-training ever changes structure mid-episode,
so the Env 4 Phase-2 reveal is always novel.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .design import paradigm
from .net import PairGRU
from .task import env4_episode, collate, meta_episode, sample_batch

RINGS = [(0.05, ("ring", n, "dense")) for n in (5, 7, 9, 11)]


def curriculum(name, n2=5, n3=12):
    E1 = ("line", 9, "dense"); E2 = ("line", n2, "sparse"); E3 = ("line", n3, "sparse")
    base = {"E1": [(1, E1)], "E1+E2": [(.5, E1), (.5, E2)], "E1+E3": [(.5, E1), (.5, E3)],
            "E1+E2+E3": [(.34, E1), (.33, E2), (.33, E3)]}
    noring = name.endswith("-noring")
    mix = [(w * 0.8 if not noring else w, s) for w, s in base[name.replace("-noring", "")]]
    return mix if noring else mix + RINGS


@torch.no_grad()
def quick_eval(model, rng, mix, n=128):
    model.eval()
    out = {}
    for w, spec in mix:
        bs = [meta_episode(rng, spec) for _ in range(n)]
        X, Y, W = collate(bs)
        lo, _, _ = model(X)
        test = W == 2.0
        out["/".join(map(str, spec))] = (lo.argmax(-1)[test] == Y[test]).float().mean().item()
    envs = paradigm()
    bs = [env4_episode(rng, envs[3], envs[4])[0] for _ in range(n)]
    X, Y, _ = collate(bs)
    lo, _, _ = model(X)
    for ph in ("p1", "p2"):
        m = torch.zeros_like(Y, dtype=torch.bool)
        for i, b in enumerate(bs):
            for t, tg in enumerate(b.tag):
                if tg and tg[0] == ph:
                    m[i, t] = True
        out[f"env4_{ph}"] = (lo.argmax(-1)[m] == Y[m]).float().mean().item()
    model.train()
    return out


def train(out, curr="E1+E2+E3", seed=0, iters=8000, batch=64, hidden=128, lr=2e-3, n2=5, n3=12, threads=1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        return
    torch.set_num_threads(threads)
    cfg = dict(curr=curr, seed=seed, iters=iters, batch=batch, hidden=hidden, lr=lr, n2=n2, n3=n3)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.manual_seed(seed)
    mix = curriculum(curr, n2, n3)
    model = PairGRU(hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters)) + 0.02)
    rng = np.random.default_rng(seed); erng = np.random.default_rng(999 + seed)
    start = 0
    ck = out / "checkpoint.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        rng.bit_generator.state = s["rng"]; start = s["step"]
    log = open(out / "metrics.jsonl", "a"); t0 = time.time()
    for step in range(start, iters + 1):
        if step % 500 == 0 or step == iters:
            rec = dict(step=step, elapsed=time.time() - t0, **quick_eval(model, erng, mix))
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(curr, seed, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        if step == iters:
            break
        X, Y, W = sample_batch(rng, batch, mix)
        lo, _, _ = model(X)
        loss = (F.cross_entropy(lo.transpose(1, 2), Y, reduction="none") * W).sum() / W.sum()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 500 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=rng.bit_generator.state, step=step + 1), ck)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    ck.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True); p.add_argument("--curr", default="E1+E2+E3")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--iters", type=int, default=8000)
    p.add_argument("--n3", type=int, default=12); p.add_argument("--n2", type=int, default=5)
    a = p.parse_args()
    train(a.out, a.curr, a.seed, a.iters, n2=a.n2, n3=a.n3)
