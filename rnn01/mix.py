"""One network, four worlds. Can it tell where it is, and when does it realise?

    python -m rnn01.mix --run runs/mix/seed0 --out figures/mix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import analysis as A
from . import style as S
from .figures import load, untrained
from .structures import CANON, WCOL, WORLDS, node_centroids, rsa

FOOT = "rnn-01 · a single GRU trained on random walks drawn from all four worlds, never told which"


def collect_all(model, n_per=300, seed=50):
    ds = {w: A.collect(model, [(w, CANON[w])], n_episodes=n_per, seed=seed + k) for k, w in enumerate(WORLDS)}
    return ds


def world_probe(ds_tr, ds_te):
    """Train a 4-way linear probe for 'which world' on all time steps; report accuracy per time step."""
    def stack(ds):
        X = np.concatenate([d["H"] for d in ds.values()]); y = np.concatenate([np.full(len(d["H"]), k) for k, d in enumerate(ds.values())])
        return X, y
    Xtr, ytr = stack(ds_tr); Xte, yte = stack(ds_te)
    N, T, H = Xtr.shape
    sc = StandardScaler().fit(Xtr.reshape(-1, H))
    clf = LogisticRegression(max_iter=500).fit(sc.transform(Xtr[:, ::4].reshape(-1, H)), np.repeat(ytr, Xtr[:, ::4].shape[1]))
    P = clf.predict(sc.transform(Xte.reshape(-1, H))).reshape(len(Xte), T)
    by_t = {w: (P[yte == k] == k).mean(0) for k, w in enumerate(WORLDS)}
    conf = np.array([[(P[yte == i][:, 50:] == j).mean() for j in range(4)] for i in range(4)])
    return by_t, conf


def fig_realisation(by_t, by_t_u, conf, out):
    fig = plt.figure(figsize=(15, 6.2))
    ax = fig.add_axes([0.06, 0.14, 0.56, 0.6])
    for w in WORLDS:
        y = by_t[w]
        S.glow_line(ax, np.arange(len(y)), y, WCOL[w], lw=2, layers=5, spread=3)
        off = {"tree": 0.035, "grid": -0.035}.get(w, 0)
        ax.text(len(y) + 1, y[-1] + off, w, color=WCOL[w], va="center", fontsize=10, fontweight="bold")
    ax.plot(np.mean([by_t_u[w] for w in WORLDS], 0), color=S.GRAY, lw=1.2, ls=(0, (3, 2)))
    ax.text(60, np.mean([by_t_u[w][60] for w in WORLDS]) - 0.05, "untrained network, same probe (mean)", color=S.TEXT2, fontsize=8.5)
    ax.axhline(0.25, color=S.GRAY, ls=(0, (2, 3)), lw=1); ax.text(80, 0.27, "chance", color=S.TEXT2, fontsize=8)
    ax.set_ylim(0, 1.02); ax.set_xlim(0, 108); ax.set_xlabel("time step in episode"); ax.set_ylabel("P(probe names the right world)")
    ax.set_title("When does it know which world it is in?")
    ax2 = fig.add_axes([0.70, 0.14, 0.27, 0.6])
    from .sweep_figures import SEQ
    ax2.imshow(conf, cmap=SEQ, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax2.text(j, i, f"{conf[i, j]:.0%}", ha="center", va="center", color=S.BG if conf[i, j] > 0.62 else S.TEXT,
                     fontsize=9, fontweight="bold")
    ax2.set_xticks(range(4)); ax2.set_xticklabels(WORLDS); ax2.set_yticks(range(4)); ax2.set_yticklabels(WORLDS)
    for t, w in zip(ax2.get_xticklabels(), WORLDS): t.set_color(WCOL[w])
    for t, w in zip(ax2.get_yticklabels(), WORLDS): t.set_color(WCOL[w])
    ax2.set_xlabel("probe says"); ax2.set_ylabel("true world"); ax2.grid(False); ax2.set_title("confusions (steps ≥ 50)", fontsize=10)
    S.headline(fig, "The moment of recognition",
               "A linear probe reads 'which world am I in?' from the hidden state at every step. Nothing about the world's identity is "
               "ever given; the network must infer it from how actions and observations hang together. Tree and grid are recognised within "
               "~10 steps. Line and ring stay confusable: a line only reveals itself at a wall, a ring only when the walk closes a loop.")
    S.footer(fig, FOOT)
    fig.savefig(out / "m1_world_recognition.png"); plt.close(fig)


def fig_galaxies(ds, out):
    X = np.concatenate([d["H"][:, 40:].reshape(-1, d["H"].shape[-1]) for d in ds.values()])
    lab = np.concatenate([np.full(d["H"][:, 40:].shape[0] * d["H"][:, 40:].shape[1], k) for k, d in enumerate(ds.values())])
    mu, V, var = A.pca(X, 3)
    P = (X - mu) @ V.T
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_axes([0, 0.02, 1, 0.84], projection="3d"); S.dark3d(ax)
    rng = np.random.default_rng(0)
    for k, w in enumerate(WORLDS):
        idx = np.where(lab == k)[0]; idx = rng.choice(idx, min(5000, len(idx)), replace=False)
        ax.scatter(P[idx, 0], P[idx, 1], P[idx, 2], s=2, alpha=0.12, color=WCOL[w], lw=0, depthshade=False)
        c = P[lab == k].mean(0)
        dz = {"line": 1.2, "ring": -1.2}.get(w, 0.6)
        ax.text(c[0], c[1], c[2] + dz, f"  {w}", color=WCOL[w], fontsize=14, fontweight="bold")
    ax.set_xlabel(f"PC1 {var[0]:.0%}", color=S.TEXT2, fontsize=8); ax.set_ylabel(f"PC2 {var[1]:.0%}", color=S.TEXT2, fontsize=8)
    ax.set_zlabel(f"PC3 {var[2]:.0%}", color=S.TEXT2, fontsize=8); ax.view_init(elev=18, azim=-50)
    ax.set_box_aspect(None, zoom=1.3)
    S.headline(fig, "Four galaxies in one mind",
               "Hidden states of the single mixed network (steps ≥ 40), coloured by which world the walk was in (top three principal components). "
               "Tree and grid get their own regions; line and ring share one galaxy, the hypothesis we started with, now seen inside a single mind.")
    S.footer(fig, FOOT)
    fig.savefig(out / "m2_four_galaxies.png"); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--out", default="figures/mix")
    a = p.parse_args()
    S.apply(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, cfg = load(Path(a.run)); u = untrained(cfg)
    tr, te = collect_all(m, seed=50), collect_all(m, seed=90)
    by_t, conf = world_probe(tr, te)
    by_t_u, _ = world_probe(collect_all(u, seed=50), collect_all(u, seed=90))
    fig_realisation(by_t, by_t_u, conf, out)
    fig_galaxies(te, out)
    summ = {"acc": {w: float(A.accuracy_breakdown(te[w])["moved_revisit_acc"]) for w in WORLDS},
            "rsa": {w: float(rsa(node_centroids(te[w], w)[0], w)) for w in WORLDS},
            "world_probe_final": {w: float(by_t[w][-10:].mean()) for w in WORLDS},
            "world_probe_t50%": {w: int(np.argmax(by_t[w] >= 0.5 * (1 + by_t[w][-10:].mean())) if (by_t[w] >= 0.5).any() else -1) for w in WORLDS}}
    (out / "summary.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
