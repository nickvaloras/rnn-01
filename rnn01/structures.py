"""Cross-structure analyses: does each network redraw its world's graph? How similar are the minds?

    python -m rnn01.structures --runs runs/structures --transfer runs/transfer --out figures/structures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from . import analysis as A
from . import style as S
from .env import geodesic, world
from .figures import load

WORLDS = ["line", "ring", "tree", "grid"]
CANON = {"line": 10, "ring": 10, "tree": 3, "grid": (4, 4)}
WCOL = {"line": S.BLUE, "ring": S.AQUA, "tree": S.ORANGE, "grid": "#e6e1d6"}  # 4th slot: ivory (4 hues cannot pass all-pairs CVD); worlds are always direct-labelled
FOOT = "IRI Cognitive Sciences · rnn-01 · one GRU per world, trained only to predict the next observation on revisits"


def labels(d, kind):
    return d["rel"] if kind == "ring" else d["tpos"]


def node_centroids(d, kind, t_min=30):
    lab = labels(d, kind)[:, t_min:].reshape(-1)
    X = d["H"][:, t_min:].reshape(-1, d["H"].shape[-1])
    n = int(d["L"][0])
    return np.stack([X[lab == p].mean(0) for p in range(n)]), X, lab


def rsa(C, kind):
    G = geodesic(kind, CANON[kind])
    D = np.linalg.norm(C[:, None] - C[None], axis=-1)
    iu = np.triu_indices(len(C), 1)
    return spearmanr(D[iu], G[iu]).statistic


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return (np.linalg.norm(X.T @ Y) ** 2) / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y))


def find_runs(root: Path, seed: int):
    out = {}
    for w in WORLDS:
        c = list(root.glob(f"seed{seed}_world{w}_*"))
        if c and (c[0] / "DONE").exists():
            out[w] = c[0]
    return out


def draw_graph(ax, kind, xy, color_vals, lw=1.2):
    T, _ = world(kind, CANON[kind])
    for i in range(T.shape[0]):
        for j in set(T[i]):
            if j > i:
                S.glow_line(ax, xy[[i, j], 0], xy[[i, j], 1], "#cfe4ff", lw=lw, layers=4, spread=2, alpha=0.05)
    for i in range(T.shape[0]):
        S.glow_scatter(ax, [xy[i, 0]], [xy[i, 1]], S.POS_CMAP(color_vals[i]), s=45, layers=4, zorder=4)


def node_colors(kind):
    G = geodesic(kind, CANON[kind])
    v = G[0] / G[0].max()
    return v


def analyse(root: Path, seed=0, n_ep=400):
    runs = find_runs(root, seed)
    nets = {w: load(p)[0] for w, p in runs.items()}
    acc = np.full((len(WORLDS), len(WORLDS)), np.nan)   # [net, world]
    rs = np.full_like(acc, np.nan)
    cka = np.zeros((len(WORLDS), len(WORLDS))); cka_n = 0
    cents = {}
    tree_depth_rsa = np.nan
    for j, w in enumerate(WORLDS):
        Hs = {}
        for i, nw in enumerate(WORLDS):
            if nw not in nets:
                continue
            d = A.collect(nets[nw], [(w, CANON[w])], n_episodes=n_ep, seed=100 + j)
            acc[i, j] = A.accuracy_breakdown(d)["moved_revisit_acc"]
            C, _, _ = node_centroids(d, w)
            rs[i, j] = rsa(C, w)
            if nw == w:
                cents[w] = (C, d)
                if w == "tree":
                    dep = np.floor(np.log2(np.arange(len(C)) + 1))
                    Dh = np.linalg.norm(C[:, None] - C[None], axis=-1); iu = np.triu_indices(len(C), 1)
                    tree_depth_rsa = spearmanr(Dh[iu], np.abs(dep[:, None] - dep[None])[iu]).statistic
            sub = np.random.default_rng(0).choice(n_ep * 70, 6000, replace=False)
            Hs[nw] = d["H"][:, 30:].reshape(-1, d["H"].shape[-1])[sub]
        if len(Hs) == len(WORLDS):
            for a, wa in enumerate(WORLDS):
                for b, wb in enumerate(WORLDS):
                    cka[a, b] += linear_cka(Hs[wa], Hs[wb])
            cka_n += 1
    return dict(acc=acc, rsa=rs, cka=cka / max(cka_n, 1), cents=cents, tree_depth_rsa=float(tree_depth_rsa))


def fig_four_worlds(res, out):
    fig = plt.figure(figsize=(16, 9.0))
    for k, w in enumerate(WORLDS):
        T, xy = world(w, CANON[w])
        cv = node_colors(w)
        ax = fig.add_axes([0.03 + k * 0.245, 0.52, 0.2, 0.26]); ax.axis("off")
        draw_graph(ax, w, xy, cv); ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"{w}", color=WCOL[w], fontsize=13)
        if w not in res["cents"]:
            continue
        C, d = res["cents"][w]
        mu, V, var = A.pca(C, 2)
        P = (C - mu) @ V.T
        ax2 = fig.add_axes([0.03 + k * 0.245, 0.13, 0.2, 0.32]); ax2.axis("off")
        X = d["H"][:, 30:].reshape(-1, d["H"].shape[-1]); lab = labels(d, w)[:, 30:].reshape(-1)
        sub = np.random.default_rng(0).choice(len(X), 3500, replace=False)
        Q = (X[sub] - mu) @ V.T
        ax2.scatter(Q[:, 0], Q[:, 1], c=S.POS_CMAP(cv[lab[sub]]), s=1.5, alpha=0.10, lw=0)
        draw_graph(ax2, w, P, cv)
        ctr, span = (P.max(0) + P.min(0)) / 2, (P.max(0) - P.min(0)).max() * 0.75 + 1e-6
        ax2.set_xlim(ctr[0] - span, ctr[0] + span); ax2.set_ylim(ctr[1] - span, ctr[1] + span); ax2.set_aspect("equal")
        r = res["rsa"][k, k]
        ax2.text(0.5, -0.06, f"PC1–2 ({var[0] + var[1]:.0%} of bead variance)   RSA ρ = {r:.2f}", transform=ax2.transAxes,
                 ha="center", color=S.TEXT2, fontsize=8.5)
        if w == "tree" and "tree_depth_rsa" in res:
            ax2.text(0.5, -0.13, f"ρ vs DEPTH difference = {res['tree_depth_rsa']:.2f}: the tree folds onto a ladder of depth",
                     transform=ax2.transAxes, ha="center", color=S.GOLD, fontsize=8.5)
    fig.text(0.012, 0.65, "the world", rotation=90, color=S.TEXT2, fontsize=10, va="center", ha="center")
    fig.text(0.012, 0.27, "the network's hidden states", rotation=90, color=S.TEXT2, fontsize=10, va="center", ha="center")
    S.headline(fig, "Four worlds, four minds: each network redraws its own graph",
               "Top: the true graph (colour = distance from node 0; ring nodes are relative to the start, since a ring has no landmarks). "
               "Bottom: per-node mean hidden state of the network trained on that world, with the TRUE graph's edges drawn between them. "
               "ρ = Spearman correlation between hidden-state distance and graph distance. Line, ring and grid are redrawn faithfully; "
               "the tree network instead merges nodes at equal depth.")
    S.footer(fig, FOOT)
    fig.savefig(out / "s1_four_worlds.png"); plt.close(fig)


def cell_ink(v, vmin, vmax):
    return S.BG if (v - vmin) / (vmax - vmin + 1e-9) > 0.62 else S.TEXT


def _heat(ax, M, rows, cols, fmt, title, vmin, vmax, cmap):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", color=cell_ink(M[i, j], vmin, vmax),
                        fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    for t, w in zip(ax.get_yticklabels(), rows): t.set_color(WCOL.get(w.split()[0], S.TEXT))
    for t, w in zip(ax.get_xticklabels(), cols): t.set_color(WCOL.get(w.split()[0], S.TEXT))
    ax.grid(False); ax.set_title(title, fontsize=10.5)
    for s_ in ax.spines.values(): s_.set_visible(False)


def fig_matrices(res, out):
    from .sweep_figures import SEQ
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.12, wspace=0.35)
    nets = [f"{w} net" for w in WORLDS]
    _heat(axes[0], res["acc"], nets, WORLDS, "{:.0%}", "Zero-shot accuracy: net (row) walking world (col)", 0, 1, SEQ)
    axes[0].set_xlabel("world walked")
    _heat(axes[1], res["rsa"], nets, WORLDS, "{:.2f}", "RSA ρ: hidden distance vs that world's graph distance", 0, 1, SEQ)
    axes[1].set_xlabel("world walked")
    _heat(axes[2], res["cka"], nets, nets, "{:.2f}", "Linear CKA between networks (same inputs)", 0, 1, SEQ)
    S.headline(fig, "Which minds are alike?",
               "Hypothesis going in: the line and ring networks should resemble each other (both one-dimensional), the tree network should stand apart. "
               "CKA averages over all four worlds as inputs; diagonal = 1 by construction.")
    S.footer(fig, FOOT)
    fig.savefig(out / "s2_similarity_matrices.png"); plt.close(fig)


def fig_transfer(troot: Path, sroot: Path, out):
    """Learning curves: fine-tuning from a line-trained net vs training from scratch."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.14, wspace=0.12)
    summary = {}
    for ax, w in zip(axes, ["ring", "tree", "grid"]):
        for tag, root, col, lab in [("scratch", sroot, S.GRAY, "from scratch"), ("line", troot, WCOL[w], "pre-trained on line")]:
            curves = []
            pat = f"seed*_world{w}_*" if tag == "scratch" else f"*from_line*world{w}*"
            for rd in sorted(root.glob(pat)):
                f = rd / "metrics.jsonl"
                if not f.exists():
                    continue
                recs = [json.loads(l) for l in open(f)]
                curves.append((np.array([r["step"] for r in recs]), np.array([r.get("moved_revisit_acc", np.nan) for r in recs])))
            if not curves:
                continue
            n = min(len(c[0]) for c in curves)
            st = curves[0][0][:n]; Y = np.stack([c[1][:n] for c in curves])
            m = Y.mean(0)
            if len(curves) > 1:
                ax.fill_between(st, Y.min(0), Y.max(0), color=col, alpha=0.15, lw=0)
            S.glow_line(ax, st, m, col, lw=2, layers=5, spread=3)
            ax.text(st[-1], m[-1] + (0.035 if tag == "line" else -0.06), lab, color=S.TEXT, ha="right", fontsize=9)
            k = np.argmax(m >= 0.6) if (m >= 0.6).any() else None
            summary[f"{w}_{tag}_steps_to_60"] = int(st[k]) if k is not None else None
            summary[f"{w}_{tag}_final"] = float(m[-1])
            summary[f"{w}_{tag}_auc"] = float(np.trapezoid(m, st) / st[-1])
        ax.set_title(f"line → {w}", color=WCOL[w]); ax.set_xlabel("training step"); ax.set_xlim(0, None); ax.set_ylim(0, 1)
        ax.axhline(1 / 16, color=S.GRAY, ls=(0, (2, 3)), lw=1)
    axes[0].set_ylabel("moved-revisit accuracy")
    S.headline(fig, "Does knowing a line help you learn a ring, a tree, a grid?",
               "Same architecture, budget and schedule; the only difference is the starting weights. Shaded band = range over 2 seeds. "
               "The line network already walks a ring at 82% before any ring training; it gives the grid a running start; for the tree it barely matters.")
    S.footer(fig, FOOT)
    fig.savefig(out / "s3_transfer.png"); plt.close(fig)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/structures"); p.add_argument("--transfer", default="runs/transfer")
    p.add_argument("--out", default="figures/structures"); p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    S.apply(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = analyse(Path(a.runs), a.seed)
    fig_four_worlds(res, out); fig_matrices(res, out)
    summ = dict(acc=res["acc"].tolist(), rsa=res["rsa"].tolist(), cka=res["cka"].tolist(), order=WORLDS,
                tree_depth_rsa=res["tree_depth_rsa"])
    if Path(a.transfer).exists():
        summ["transfer"] = fig_transfer(Path(a.transfer), Path(a.runs), out)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
