"""Simulated participants: one small recurrent network per person, learning trial by trial.

This is the in-weights counterpart of the paradigm. Each simulated participant owns
  * a fresh embedding for the items of each environment (fast learning rate: new stimuli), and
  * a shared recurrent 'core' that turns two item embeddings into a relational answer
    (slow learning rate: what carries over between environments, i.e. the prior).
Every trial is one gradient step on feedback, exactly as a participant gets feedback on
taught pairs. The core receives the pair for K+1 'ponder' steps and is scored at every
step (anytime loss), so the time it spends unsure is an RT proxy.

Many participants are simulated in parallel (independent weights, batched).

Measures per environment, probed after every block without learning:
  acc on taught / untaught pairs, accuracy and RT proxy by inferential distance,
  ring-vs-line answers (Env 4 phase 2), and item embedding geometry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .design import Env, displacement, paradigm, make_env

N_CLS = 2   # response: is b to the left (0) or right (1) of a (on a ring: the shorter way round)


@dataclass
class PCfg:
    P: int = 48            # participants
    d_emb: int = 8
    hidden: int = 64
    K: int = 4             # ponder steps (answers at K+1 steps)
    lr_emb: float = 0.1
    lr_core: float = 0.001
    wd_core: float = 1e-4
    emb_init: float = 0.3
    replay: int = 10       # offline replay steps over the block's pairs after each block (consolidation)
    seed: int = 0


def _init(shape, fan_in, g):
    return (torch.randn(*shape, generator=g) / math.sqrt(fan_in)).requires_grad_()


class Population:
    def __init__(self, cfg: PCfg):
        self.cfg = c = cfg
        g = torch.Generator().manual_seed(c.seed)
        self.g = g
        P, d, H = c.P, c.d_emb, c.hidden
        self.U = _init((P, 2 * d, H), 2 * d, g)
        self.W = (0.9 * torch.linalg.qr(torch.randn(P, H, H, generator=g))[0]).requires_grad_()
        self.b = torch.zeros(P, 1, H, requires_grad=True)
        self.O = _init((P, H, N_CLS), H, g)
        self.ob = torch.zeros(P, 1, N_CLS, requires_grad=True)
        self.core = [self.U, self.W, self.b, self.O, self.ob]
        self.copt = torch.optim.Adam(self.core, lr=c.lr_core, weight_decay=c.wd_core)

    def new_items(self, n):
        self.E = (self.cfg.emb_init * torch.randn(self.cfg.P, n, self.cfg.d_emb, generator=self.g)).requires_grad_()
        self.eopt = torch.optim.SGD([self.E], lr=self.cfg.lr_emb)

    def forward(self, a, b):
        """a, b: LongTensor [P, M] item indices. Returns logits [P, M, K+1, C], hidden [P, M, H]."""
        P, M = a.shape
        ea = torch.gather(self.E, 1, a[..., None].expand(-1, -1, self.E.shape[-1]))
        eb = torch.gather(self.E, 1, b[..., None].expand(-1, -1, self.E.shape[-1]))
        x = torch.bmm(torch.cat([ea, eb], -1), self.U) + self.b
        h = torch.zeros(P, M, self.cfg.hidden)
        outs = []
        for _ in range(self.cfg.K + 1):
            h = torch.tanh(torch.bmm(h, self.W) + x)
            outs.append(torch.bmm(h, self.O) + self.ob)
        return torch.stack(outs, 2), h

    def train_trial(self, a, b, y):
        lo, _ = self.forward(a[:, None], b[:, None])
        loss = F.cross_entropy(lo.reshape(-1, N_CLS), y[:, None, None].expand(-1, 1, self.cfg.K + 1).reshape(-1),
                               reduction="sum") / (self.cfg.K + 1)
        self.eopt.zero_grad(set_to_none=True); self.copt.zero_grad(set_to_none=True)
        loss.backward()
        self.eopt.step(); self.copt.step()
        with torch.no_grad():
            return lo[:, 0, -1].argmax(-1) == y

    def replay(self, env, kind):
        n = env.n
        pairs = [p for q in env.taught for p in (q, q[::-1])]
        a = torch.tensor([p[0] for p in pairs]).expand(self.cfg.P, -1)
        b = torch.tensor([p[1] for p in pairs]).expand(self.cfg.P, -1)
        y = torch.tensor([int(displacement(p[0], p[1], n, kind) > 0) for p in pairs]).repeat(self.cfg.P)
        for _ in range(self.cfg.replay):
            lo, _ = self.forward(a, b)
            loss = F.cross_entropy(lo.reshape(-1, self.cfg.K + 1, N_CLS).transpose(1, 2),
                                   y[:, None].expand(-1, self.cfg.K + 1), reduction="sum") / ((self.cfg.K + 1) * len(pairs))
            self.eopt.zero_grad(set_to_none=True); self.copt.zero_grad(set_to_none=True)
            loss.backward(); self.eopt.step(); self.copt.step()

    @torch.no_grad()
    def probe(self, n):
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        a = torch.tensor([p[0] for p in pairs]).expand(self.cfg.P, -1)
        b = torch.tensor([p[1] for p in pairs]).expand(self.cfg.P, -1)
        lo, h = self.forward(a, b)
        pr = torch.softmax(lo, -1)
        return pairs, pr.numpy(), h.numpy()


def run_env(pop: Population, env: Env, blocks: int, rng, fresh=True, kind=None, log_probe=True, criterion=None):
    """Train on env.taught for `blocks` shuffled blocks (both orders random). Returns per-block records.
    With criterion=c, `blocks` is a maximum: stop once 90% of participants get >= c of taught pairs right."""
    kind = kind or env.kind
    n = env.n
    if fresh:
        pop.new_items(n)
    P = pop.cfg.P
    recs = []
    taught = env.taught
    for blk in range(blocks):
        orders = np.stack([rng.permutation(len(taught)) for _ in range(P)], 1)  # [T, P]
        flips = rng.random((len(taught), P)) < 0.5
        corr = []
        for t in range(len(taught)):
            pr = [taught[i] for i in orders[t]]
            a = np.array([q[1] if f else q[0] for q, f in zip(pr, flips[t])])
            b = np.array([q[0] if f else q[1] for q, f in zip(pr, flips[t])])
            y = np.array([displacement(x, z, n, kind) > 0 for x, z in zip(a, b)]).astype(np.int64)
            corr.append(pop.train_trial(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(y)).numpy())
        if pop.cfg.replay:
            pop.replay(env, kind)
        rec = dict(block=blk, train_acc=np.mean(corr, 0))   # [P]
        if log_probe or blk == blocks - 1:
            rec.update(probe_metrics(pop, env, kind))
        recs.append(rec)
        if criterion and (rec["acc_taught"] >= criterion).mean() >= 0.9:
            break
    return recs


def probe_metrics(pop, env, kind):
    n = env.n
    pairs, pr, h = pop.probe(n)
    taught = {frozenset(p) for p in env.taught}
    yl = np.array([int(displacement(a, b, n, "line") > 0) for a, b in pairs])
    yr = np.array([int(displacement(a, b, n, "ring") > 0) for a, b in pairs])
    y = yr if kind == "ring" else yl
    idx = np.arange(len(pairs))
    final = pr[:, :, -1]                       # [P, M, C]
    pred = final.argmax(-1)
    correct = pred == y[None]
    conf = pr.max(-1)                          # [P, M, K+1]
    rt = (1 - conf).sum(-1)                    # [P, M]
    untaught = np.array([frozenset(p) not in taught for p in pairs])
    d_line = np.array([abs(b - a) for a, b in pairs]); d_ring = np.array([abs(displacement(a, b, n, "ring")) for a, b in pairs])
    out = dict(acc_taught=correct[:, ~untaught].mean(1), acc_untaught=correct[:, untaught].mean(1) if untaught.any() else np.full(pop.cfg.P, np.nan),
               correct=correct, rt=rt, p_line=final[:, idx, yl], p_ring=final[:, idx, yr],
               pred_line=pred == yl[None], pred_ring=pred == yr[None],
               d_line=d_line, d_ring=d_ring, untaught=untaught, pairs=pairs,
               emb=pop.E.detach().numpy().copy())
    test_idx = [pairs.index((a, b)) for a, b in env.test]
    out["test_acc"] = correct[:, test_idx].mean(1)
    out["test_rt"] = rt[:, test_idx]
    out["test_idx"] = test_idx
    return out


def run_design(design, cfg: PCfg, blocks=dict(dense=30, sparse=30, env4=8, phase2=30), criterion=0.95):
    """design: list of line-env sizes before Env 4, e.g. [] or [5] or [5, 12] (Env 1 always first).
    Returns dict env_name -> list of block records."""
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    pop = Population(cfg)
    envs = paradigm()
    out = {}
    out["Env 1"] = run_env(pop, envs[0], blocks["dense"], rng, criterion=criterion)
    for k, n in enumerate(design):
        e = make_env(f"Env {k+2}", n)
        out[f"Env {k+2} (n={n})"] = run_env(pop, e, blocks["sparse"], rng, criterion=criterion)
    e4, e4b = envs[3], envs[4]
    out["Env 4 · phase 1"] = run_env(pop, e4, blocks["env4"], rng)
    out["Env 4 · phase 2"] = run_env(pop, e4b, blocks["phase2"], rng, fresh=False, kind="ring")
    return out
