"""Train one WalkerGRU run. Resumable: re-running the same out_dir continues from last checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import as_specs, sample_batch
from .model import WalkerGRU


@dataclass
class Config:
    name: str = "default"
    seed: int = 0
    hidden: int = 64
    n_obs: int = 16
    world: str = "line"          # line | ring | tree | grid | mix
    sizes: list = field(default_factory=lambda: [8, 9, 10, 11, 12])  # lengths / depths / [W,H] / [[kind,size],...]
    init_from: str = ""          # path to a model.pt to fine-tune from (transfer experiments)
    n_steps: int = 100
    batch: int = 128
    iters: int = 6000
    lr: float = 3e-3
    weight_decay: float = 1e-4
    sigma: float = 0.05          # hidden-state noise
    l2_act: float = 1e-3         # activity penalty on mean h^2
    eval_every: int = 250
    ckpt_every: int = 500
    n_snapshots: int = 40        # log-spaced weight snapshots for the "forming" animation
    threads: int = 1

    @property
    def specs(self):
        return as_specs(self.world, self.sizes)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def snapshot_steps(iters, n):
    s = np.unique(np.round(np.geomspace(1, iters, n)).astype(int))
    return set([0] + s.tolist())


@torch.no_grad()
def evaluate(model, rng, cfg, specs, n_batches=4):
    model.eval()
    correct = total = mc = mt = 0
    loss_sum = 0.0
    for _ in range(n_batches):
        b = sample_batch(rng, 256, specs, cfg.n_steps, cfg.n_obs)
        logits, _ = model(b["act"], b["obs"], noise=False)
        tgt = b["obs"][:, 1:]
        m = b["revisit"]
        pred = logits.argmax(-1)
        mv = m & (b["pos"][:, 1:] != b["pos"][:, :-1])
        correct += (pred[m] == tgt[m]).sum().item()
        total += m.sum().item()
        mc += (pred[mv] == tgt[mv]).sum().item(); mt += mv.sum().item()
        loss_sum += F.cross_entropy(logits[m], tgt[m], reduction="sum").item()
    model.train()
    return correct / total, loss_sum / total, mc / max(mt, 1)


def train(cfg: Config, out_dir: Path, log=print):
    out_dir = Path(out_dir)
    (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE").exists():
        log(f"[{cfg.name}] already done, skipping")
        return
    torch.set_num_threads(cfg.threads)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    torch.manual_seed(cfg.seed)
    model = WalkerGRU(cfg.n_obs, cfg.hidden, cfg.sigma)
    if cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(i, cfg.iters) / cfg.iters)) + 0.02)
    rng = np.random.default_rng(cfg.seed)
    eval_rng = np.random.default_rng(10_000 + cfg.seed)
    start = 0
    ck = out_dir / "checkpoint.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        rng.bit_generator.state = s["rng"]; torch.set_rng_state(s["torch_rng"])
        start = s["step"]
        log(f"[{cfg.name}] resuming at step {start}")
    snaps = snapshot_steps(cfg.iters, cfg.n_snapshots)
    mlog = open(out_dir / "metrics.jsonl", "a")
    t0 = time.time()
    for step in range(start, cfg.iters + 1):
        if step in snaps:
            torch.save(model.state_dict(), out_dir / "snapshots" / f"step_{step:07d}.pt")
        if step % cfg.eval_every == 0 or step == cfg.iters:
            acc, vloss, macc = evaluate(model, eval_rng, cfg, cfg.specs)
            rec = dict(step=step, revisit_acc=acc, moved_revisit_acc=macc, val_loss=vloss, elapsed=time.time() - t0)
            mlog.write(json.dumps(rec) + "\n"); mlog.flush()
            log(f"[{cfg.name}] step {step:6d}  revisit acc {acc:.3f}  moved {macc:.3f}  loss {vloss:.3f}  ({time.time()-t0:.0f}s)")
        if step == cfg.iters:
            break
        b = sample_batch(rng, cfg.batch, cfg.specs, cfg.n_steps, cfg.n_obs)
        logits, H = model(b["act"], b["obs"])
        m = b["revisit"]
        loss = F.cross_entropy(logits[m], b["obs"][:, 1:][m]) + cfg.l2_act * H.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % cfg.ckpt_every == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), step=step + 1), ck)
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    if ck.exists():
        ck.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], help="overrides like hidden=32 sigma=0.1")
    a = p.parse_args()
    d = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            d[k] = json.loads(v)
        except json.JSONDecodeError:
            d[k] = v
    train(Config.from_dict(d), Path(a.out))


if __name__ == "__main__":
    main()
