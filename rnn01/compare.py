"""Side-by-side necklaces for regularisation pressure levels on the line.

    python -m rnn01.compare --runs runs/line_pressure/seed0_pressurenone runs/structures/seed0_worldline_pressuremed \
        runs/line_pressure/seed0_pressurehigh --labels none med high --out figures/phase1_line
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import analysis as A
from . import style as S
from .figures import load, untrained


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True); p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    S.apply(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = 10
    n = len(a.runs)
    fig = plt.figure(figsize=(5 * n, 6.4))
    rows = {}
    for i, (rd, lab) in enumerate(zip(a.runs, a.labels)):
        m, cfg = load(Path(rd))
        d = A.collect(m, [("line", L)], 500, seed=3); du = A.collect(untrained(cfg), [("line", L)], 500, seed=3)
        pr = A.probe_suite(d, du, n_shuffles=10)
        acc = A.accuracy_breakdown(d)["moved_revisit_acc"]
        C, X, y = A.centroids(d); mu, V, var = A.pca(C, 2)
        P, Pc = (X - mu) @ V.T, (C - mu) @ V.T
        act = float(np.sqrt((d["H"] ** 2).mean()))
        ax = fig.add_axes([0.02 + i / n, 0.22, 1 / n - 0.04, 0.52]); ax.axis("off")
        sub = np.random.default_rng(0).choice(len(P), 5000, replace=False)
        ax.scatter(P[sub, 0], P[sub, 1], c=S.POS_CMAP(y[sub] / (L - 1)), s=2, alpha=0.12, lw=0)
        S.glow_line(ax, Pc[:, 0], Pc[:, 1], "#cfe4ff", lw=1.2, layers=4, spread=2, alpha=0.06)
        for k in range(L):
            S.glow_scatter(ax, [Pc[k, 0]], [Pc[k, 1]], S.POS_CMAP(k / (L - 1)), s=45, layers=4)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"pressure: {lab}", color=S.TEXT, fontsize=13)
        fig.text(0.02 + i / n + (1 / n - 0.04) / 2, 0.15,
                 f"moved-revisit acc {acc:.0%}\nordinal probe R² {pr['trained_ord_r2']:.2f} (control {pr['trained_ord_r2_control']:.2f})\n"
                 f"PC1 share of bead variance {var[0]:.0%}   ·   RMS activity {act:.2f}",
                 ha="center", va="top", color=S.TEXT2, fontsize=9.5, linespacing=1.6)
        rows[lab] = dict(acc=float(acc), ord_r2=float(pr["trained_ord_r2"]), pc1=float(var[0]), rms=act,
                         cls=float(pr["trained_cls_acc"]))
    S.headline(fig, "Pressure is not what makes the necklace",
               "Same line task, three regularisation levels (hidden noise + activity penalty + weight decay). Each panel: PCA of that network's own states. "
               "The ordered 1-D code appears even with no pressure at all; high pressure costs accuracy, and activity rises rather than falls "
               "(the network shouts over its own noise). Under high pressure the necklace starts to fold.")
    S.footer(fig, "rnn-01 · line, length 10, seed 0")
    fig.savefig(out / "08_pressure.png"); plt.close(fig)
    (out / "pressure_summary.json").write_text(json.dumps(rows, indent=2)); print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
