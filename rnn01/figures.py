"""Figures for one trained run (and the sweep). Usage:
    python -m rnn01.figures --run runs/<name> --out figures/<name>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection

from . import analysis as A
from . import style as S
from .model import WalkerGRU

FOOT = "IRI Cognitive Sciences · rnn-01 Phase 1 · GRU on random walks over a line, observations reshuffled every episode"


def load(run_dir, which="model.pt"):
    cfg = json.loads((run_dir / "config.json").read_text())
    m = WalkerGRU(cfg["n_obs"], cfg["hidden"], cfg["sigma"])
    m.load_state_dict(torch.load(run_dir / which if "/" not in str(which) else which, weights_only=True))
    return m.eval(), cfg


def specs_of(cfg):
    from .env import as_specs
    return as_specs(cfg.get("world", "line"), cfg.get("sizes", cfg.get("train_lengths")))


def untrained(cfg):
    torch.manual_seed(cfg["seed"])
    return WalkerGRU(cfg["n_obs"], cfg["hidden"], cfg["sigma"]).eval()


# ----------------------------------------------------------------------------- 1. learning curve
def fig_learning(run_dir, out, cfg):
    snaps = sorted((run_dir / "snapshots").glob("step_*.pt"))
    steps, rows = [], []
    for f in snaps:
        m, _ = load(run_dir, f)
        d = A.collect(m, specs_of(cfg), n_episodes=256, seed=7)
        rows.append(A.accuracy_breakdown(d)); steps.append(int(f.stem.split("_")[1]))
    steps = np.maximum(np.array(steps), 1)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.08, right=0.80, top=0.80, bottom=0.13)
    series = [("moved_revisit_acc", S.BLUE, "moved, then\nreturned (needs a map)"),
              ("stay_acc", S.AQUA, "stayed / hit wall\n(copy last symbol)"),
              ("first_visit_acc", S.GRAY, "first visits\n(not trained on)")]
    for k, c, lab in series:
        y = np.array([r[k] for r in rows])
        S.glow_line(ax, steps, y, c, lw=2.2 if k == "moved_revisit_acc" else 1.6, layers=6, spread=3)
        ax.text(steps[-1] * 1.12, y[-1], lab, color=S.TEXT, va="center", fontsize=9)
        ax.scatter([steps[-1]], [y[-1]], color=c, s=40, zorder=5)
    ax.axhline(A.CHANCE, color=S.GRAY, ls=(0, (2, 3)), lw=1)
    ax.text(1.2, A.CHANCE + 0.015, "chance 1/16", color=S.TEXT2, fontsize=8)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlim(1, steps[-1])
    ax.set_xlabel("training step (log)"); ax.set_ylabel("next-observation accuracy")
    final = rows[-1]
    S.headline(fig, "Learning to predict a world it has never been told about",
               f"After training, returning to a node it left is predicted {final['moved_revisit_acc']:.0%} of the time "
               f"(chance {A.CHANCE:.0%}). Train lengths {min(cfg['sizes'])}–{max(cfg['sizes'])}.")
    S.footer(fig, FOOT)
    fig.savefig(out / "01_learning_curve.png"); plt.close(fig)
    return steps, rows


# ----------------------------------------------------------------------------- 2. necklace hero
def fig_necklace(d, out, L, tag="10"):
    C, X, y = A.centroids(d)
    mu, V, var = A.pca(C)
    P, Pc = (X - mu) @ V.T, (C - mu) @ V.T
    fig = plt.figure(figsize=(12, 8.5))
    ax = fig.add_axes([0.0, 0.02, 0.78, 0.86], projection="3d"); S.dark3d(ax)
    sub = np.random.default_rng(0).choice(len(P), min(9000, len(P)), replace=False)
    cols = S.POS_CMAP(y[sub] / (L - 1))
    ax.scatter(P[sub, 0], P[sub, 1], P[sub, 2], c=cols, s=2.5, alpha=0.10, lw=0, depthshade=False)
    S.glow_line(ax, Pc[:, 0], Pc[:, 1], "#cfe4ff", z=Pc[:, 2], lw=1.2, layers=6, spread=3, alpha=0.05)
    for p in range(L):
        c = S.POS_CMAP(p / (L - 1))
        S.glow_scatter(ax, Pc[p:p + 1, 0], Pc[p:p + 1, 1], c, s=90, z=Pc[p:p + 1, 2], depthshade=False)
        ax.text(Pc[p, 0], Pc[p, 1], Pc[p, 2] + 0.07 * np.ptp(Pc[:, 2]) + 0.05, str(p), color=S.TEXT, fontsize=9,
                ha="center", fontweight="bold")
    ax.set_xlabel(f"PC1 {var[0]:.0%}", color=S.TEXT2, fontsize=8); ax.set_ylabel(f"PC2 {var[1]:.0%}", color=S.TEXT2, fontsize=8)
    ax.set_zlabel(f"PC3 {var[2]:.0%}", color=S.TEXT2, fontsize=8)
    lo, hi = np.percentile(P[sub], 1, 0), np.percentile(P[sub], 99, 0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(None, zoom=1.15)
    ax.view_init(elev=22, azim=-58)
    # side panel: the world itself
    ax2 = fig.add_axes([0.78, 0.30, 0.19, 0.42]); ax2.axis("off")
    ax2.set_xlim(-1, 1); ax2.set_ylim(-1, L)
    ax2.plot([0, 0], [0, L - 1], color=S.GRID, lw=2)
    for p in range(L):
        S.glow_scatter(ax2, [0], [p], S.POS_CMAP(p / (L - 1)), s=60)
        ax2.text(0.25, p, f"node {p}", va="center", color=S.TEXT2, fontsize=8)
    ax2.text(-0.9, L - 0.2, "the world\n(a line of\n%d nodes)" % L, color=S.TEXT, fontsize=9, va="top")
    S.headline(fig, "The necklace: a line, rediscovered in hidden-state space",
               f"Each faint point is one moment of one walk; each bead is the average state at a node (length {L}). "
               f"Beads are strung in world order, though no position label was ever given.")
    S.footer(fig, FOOT)
    fig.savefig(out / f"02_necklace_L{tag}.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 3. glowing trajectory
def fig_trajectory(d, out, L):
    C, X, y = A.centroids(d)
    mu, V, var = A.pca(C, 2)
    eps = np.where(d["L"] == L)[0]
    ep = eps[np.argmax([len(np.unique(d["pos"][e])) - abs(d["first_bump"][e] - 15) * 0.1 for e in eps])]
    H = (d["H"][ep] - mu) @ V.T
    T = len(H)
    fig = plt.figure(figsize=(12, 8.5))
    ax = fig.add_axes([0.06, 0.40, 0.62, 0.46]); ax.grid(False)
    Pc = (C - mu) @ V.T
    for p in range(L):
        ax.scatter(*Pc[p], s=900, color=S.POS_CMAP(p / (L - 1)), alpha=0.16, lw=0)
        ax.text(*Pc[p], str(p), color=S.TEXT, fontsize=9, ha="center", va="center", fontweight="bold")
    seg = np.stack([H[:-1], H[1:]], 1)
    t = np.linspace(0, 1, T - 1)
    for w, a in [(9, 0.03), (6, 0.05), (3.5, 0.1)]:
        ax.add_collection(LineCollection(seg, colors=S.TIME_CMAP(t), linewidths=w, alpha=a, capstyle="round"))
    ax.add_collection(LineCollection(seg, colors=S.TIME_CMAP(t), linewidths=1.3, capstyle="round"))
    ax.scatter(*H[0], s=60, color=S.TEXT, zorder=5); ax.annotate("start", H[0], xytext=(8, 8), textcoords="offset points", color=S.TEXT, fontsize=9)
    fb = d["first_bump"][ep]
    if fb < T:
        ax.scatter(*H[fb], s=140, facecolor="none", edgecolor=S.GOLD, lw=1.8, zorder=6)
        ax.annotate("first wall bump", H[fb], xytext=(12, -16), textcoords="offset points", color=S.GOLD, fontsize=9)
    ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title("hidden state, projected onto the necklace plane (PC1–PC2)", fontsize=9, color=S.TEXT2, fontweight="normal")
    # right: walk in world
    ax3 = fig.add_axes([0.75, 0.40, 0.22, 0.46])
    tt = np.arange(T + 1)
    pts = np.stack([d["pos"][ep], tt], 1)
    ax3.add_collection(LineCollection(np.stack([pts[:-1], pts[1:]], 1), colors=S.TIME_CMAP(np.linspace(0, 1, T)), lw=1.6))
    ax3.set_xlim(-0.5, L - 0.5); ax3.set_ylim(T, 0); ax3.set_xlabel("node"); ax3.set_ylabel("time step")
    ax3.set_title("the walk in the world", fontsize=9, color=S.TEXT2, fontweight="normal")
    ax3.set_xticks(range(L))
    # bottom: spacetime of true vs decoded position
    ax4 = fig.add_axes([0.06, 0.08, 0.91, 0.18])
    clf, sc = d["_clf"], d["_sc"]
    dec = clf.predict(sc.transform(d["H"][ep]))
    ax4.step(np.arange(T), d["tpos"][ep], where="mid", color=S.GRAY, lw=4, alpha=0.6, label="true node")
    ax4.scatter(np.arange(T), dec, c=S.TIME_CMAP(np.linspace(0, 1, T)), s=14, zorder=5, label="decoded by linear probe")
    if fb < T:
        ax4.axvline(fb, color=S.GOLD, lw=1, ls=(0, (2, 2))); ax4.text(fb + 1, L - 1, "wall found", color=S.GOLD, fontsize=8, va="top")
    ax4.set_xlim(-1, T); ax4.set_ylim(-0.8, L - 0.2); ax4.set_ylabel("node"); ax4.set_xlabel("time step")
    ax4.legend(loc="lower right", ncol=2, fontsize=8, bbox_to_anchor=(1, 1.0))
    S.headline(fig, "One walk, traced in thought",
               "Colour is time (ember → white). Before touching a wall the network can only know where it is relative to its start; after, "
               "the state swings along the necklace. Bottom: a linear probe's reading of the node. Note the slide after step 85, far from any "
               "wall: the decoded position drifts, yet revisit predictions stay good, because remembering needs relative, not absolute, position.")
    S.footer(fig, FOOT)
    fig.savefig(out / "03_trajectory.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 4. probes vs controls
def fig_probes(pr, out, L):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.74, bottom=0.14, wspace=0.42)
    ax = axes[0]
    vals = [("trained GRU", pr["trained_cls_acc"], S.BLUE, pr["trained_cls_within1"]),
            ("untrained GRU\n(same architecture)", pr["untrained_cls_acc"], S.GRAY, pr["untrained_cls_within1"]),
            ("chance", pr["chance_cls"], "#3a3f4c", pr["chance_within1"])]
    for i, (lab, v, c, w1) in enumerate(vals):
        ax.barh(i, w1, color=S.blend(c, a=0.35), height=0.5)
        ax.text(w1 + 0.015, i + 0.18, f"within ±1 node: {w1:.0%}", va="center", color=S.TEXT2, fontsize=8.5)
        ax.barh(i, v, color=c, height=0.5)
        if c == S.BLUE:
            for k in range(1, 6): ax.barh(i, v, color=c, height=0.5 + 0.06 * k, alpha=0.05)
        ax.text(v + 0.015, i - 0.08, f"{v:.0%}", va="center", color=S.TEXT, fontweight="bold")
    ax.set_yticks(range(3)); ax.set_yticklabels([v[0] for v in vals]); ax.invert_yaxis(); ax.set_xlim(0, 1.35)
    ax.grid(axis="y", visible=False); ax.set_xlabel("held-out probe accuracy: exact node (solid), within one node (pale)")
    ax.set_title("Which node am I at?  (linear classifier)")
    ax = axes[1]
    groups = [("trained GRU", "trained"), ("untrained GRU", "untrained")]
    for i, (lab, k) in enumerate(groups):
        r2, cr, csd = pr[f"{k}_ord_r2"], pr[f"{k}_ord_r2_control"], pr[f"{k}_ord_r2_control_sd"]
        ax.plot([cr, r2], [i, i], color=S.GRID, lw=3, solid_capstyle="round")
        S.glow_scatter(ax, [r2], [i], S.BLUE, s=110)
        ax.errorbar(cr, i, xerr=csd, fmt="o", color=S.ORANGE, ms=9, capsize=0, elinewidth=1.5)
        ax.text(r2, i - 0.22, f"true order  R²={r2:.2f}", color=S.TEXT, ha="center", fontsize=9)
        ax.text(cr, i + 0.30, f"control  {cr:.2f}", color=S.TEXT2, ha="center", fontsize=9)
        ax.text(max(r2, cr) + 0.06, i, f"selectivity\n{r2 - cr:+.2f}", color=S.GOLD, va="center", fontsize=9)
    ax.set_yticks(range(2)); ax.set_yticklabels([g[0] for g in groups]); ax.set_ylim(1.6, -0.6)
    ax.set_xlim(min(-0.05, ax.get_xlim()[0]), 1.25); ax.grid(axis="y", visible=False)
    ax.set_xlabel("held-out R² of a single linear readout")
    ax.set_title("Is the code ordered like the line?  (1-D regression)")
    S.headline(fig, "Position is linearly readable, and ordered, only after learning",
               f"Probes trained on half the episodes (length {L}, steps ≥30), tested on the other half. Control task "
               "(Hewitt & Liang 2019): same probe, node labels randomly permuted, so only true order rewards a 1-D readout.")
    S.footer(fig, FOOT)
    fig.savefig(out / "04_probes_vs_controls.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 5. wall discovery
def fig_wall(d, out, L, chance):
    by_t, win, al, since, by_since = A.decoding_over_time(d, d["_clf"], d["_sc"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.13, wspace=0.25)
    ax = axes[0]
    ax.fill_between(win[win < 0], 0, 1, color="#141822", lw=0)
    S.glow_line(ax, win, al, S.BLUE, lw=2.2)
    ax.axvline(0, color=S.GOLD, lw=1.2); ax.text(0.8, 0.04, "first wall bump", color=S.GOLD, fontsize=9)
    ax.text(-24, 0.93, "dead reckoning only:\nposition known relative to start", color=S.TEXT2, fontsize=8.5, va="top")
    ax.axhline(chance, color=S.GRAY, ls=(0, (2, 3)), lw=1); ax.text(30, chance + 0.02, "chance", color=S.TEXT2, fontsize=8)
    ax.set_ylim(0, 1); ax.set_xlabel("steps relative to first wall contact"); ax.set_ylabel("probe accuracy (absolute node)")
    ax.set_title("The moment the world gets an anchor")
    ax = axes[1]
    S.glow_line(ax, since, by_since, S.AQUA, lw=2, layers=5, spread=3)
    mk = d["revisit"] & d["moved"]
    rev = np.array([d["correct"][mk & (d["since_bump"] == k)].mean() if (mk & (d["since_bump"] == k)).sum() > 20 else np.nan for k in since])
    S.glow_line(ax, since, rev, S.BLUE, lw=2, layers=5, spread=3)
    ax.text(since[-1], np.nanmean(rev[-5:]) + 0.05, "network's own revisit accuracy", color=S.BLUE, ha="right", fontsize=9)
    ax.text(since[-1], np.nanmean(by_since[-5:]) + 0.06, "probe: absolute node", color=S.AQUA, ha="right", fontsize=9)
    ax.axhline(chance, color=S.GRAY, ls=(0, (2, 3)), lw=1)
    ax.set_ylim(0, 1); ax.set_xlabel("steps since the MOST RECENT wall contact"); ax.set_title("…and fades as the walker drifts from it")
    S.headline(fig, "Absolute position snaps into place when a wall is touched, then blurs",
               "The only clue to where you are on a line is its ends. Linear decoding of the node jumps right after a wall bump and decays with "
               "every step away from the wall: an anchor-plus-path-integration code whose certainty leaks. Caveat: being near a wall also makes a node easier "
               "to decode (end beads are the most distinct), so part of the decay is distance-from-wall itself. Yet the network's revisit predictions barely "
               "suffer: memory runs on relative position.")
    S.footer(fig, FOOT)
    fig.savefig(out / "05_wall_discovery.png"); plt.close(fig)


# ----------------------------------------------------------------------------- 6. generalization
def fig_generalization(model, cfg, out):
    lengths = [6, 8, 10, 12, 15]
    train = set(cfg["sizes"])
    accs, ds = [], []
    for L in lengths:
        d = A.collect(model, [("line", L)], n_episodes=400, seed=11)
        accs.append(A.accuracy_breakdown(d)["moved_revisit_acc"]); ds.append(d)
    fig = plt.figure(figsize=(14, 6.2))
    for i, (L, d) in enumerate(zip(lengths, ds)):
        ax = fig.add_axes([0.03 + i * 0.193, 0.42, 0.18, 0.34]); ax.axis("off")
        C, X, y = A.centroids(d); mu, V, _ = A.pca(C, 2)
        P, Pc = (X - mu) @ V.T, (C - mu) @ V.T
        sub = np.random.default_rng(1).choice(len(P), min(4000, len(P)), replace=False)
        ax.scatter(P[sub, 0], P[sub, 1], c=S.POS_CMAP(y[sub] / (L - 1)), s=2, alpha=0.12, lw=0)
        S.glow_line(ax, Pc[:, 0], Pc[:, 1], "#cfe4ff", lw=1, layers=4, spread=2, alpha=0.06)
        for p in range(L):
            S.glow_scatter(ax, [Pc[p, 0]], [Pc[p, 1]], S.POS_CMAP(p / (L - 1)), s=35, layers=4)
        held = L not in train
        ax.set_title(f"length {L}" + ("   held out" if held else ""), color=S.GOLD if held else S.TEXT, fontsize=11)
        ax.set_aspect("equal", adjustable="datalim")
    ax = fig.add_axes([0.07, 0.10, 0.88, 0.22])
    for i, (L, a) in enumerate(zip(lengths, accs)):
        held = L not in train
        ax.bar(i, a, color=S.GOLD if held else S.BLUE, width=0.55)
        ax.text(i, a + 0.03, f"{a:.0%}", ha="center", color=S.TEXT, fontweight="bold")
    ax.axhline(A.CHANCE, color=S.GRAY, ls=(0, (2, 3)), lw=1); ax.text(4.35, A.CHANCE + 0.02, "chance", color=S.TEXT2, fontsize=8)
    ax.set_xticks(range(len(lengths))); ax.set_xticklabels([f"L={L}" for L in lengths]); ax.set_ylim(0, 1.15)
    ax.set_ylabel("moved-revisit\naccuracy"); ax.grid(axis="x", visible=False)
    S.headline(fig, "Lines it has never walked",
               "Trained only on lengths %d–%d. Gold = never seen in training. Each panel: hidden states (points) and per-node means (beads), own PCA."
               % (min(train), max(train)))
    S.footer(fig, FOOT)
    fig.savefig(out / "06_generalization.png"); plt.close(fig)
    return dict(zip([f"L{L}" for L in lengths], accs))


# ----------------------------------------------------------------------------- 7. necklace forming (animation)
def anim_forming(run_dir, cfg, out, L=10, fps=12):
    from PIL import Image
    snaps = sorted((run_dir / "snapshots").glob("step_*.pt"))
    final, _ = load(run_dir)
    dF = A.collect(final, [("line", L)], n_episodes=200, seed=5)
    CF, _, _ = A.centroids(dF); mu, V, _ = A.pca(CF, 3)
    target = (CF - mu) @ V.T
    clouds = []
    for f in snaps:
        m, _ = load(run_dir, f)
        d = A.collect(m, [("line", L)], n_episodes=200, seed=5)
        C, X, y = A.centroids(d)
        mu_s, V_s, _ = A.pca(C, 3)
        T = A.procrustes_align((C - mu_s) @ V_s.T, target)
        acc = A.accuracy_breakdown(d)["moved_revisit_acc"]
        sub = np.random.default_rng(0).choice(len(X), 2500, replace=False)
        clouds.append((int(f.stem.split("_")[1]), T((C - mu_s) @ V_s.T), T((X[sub] - mu_s) @ V_s.T), y[sub], acc))
    lim = np.abs(target).max() * 0.95
    # interpolate between snapshots for smoothness, slow rotation
    frames = []
    n_inter = 4
    seq = []
    for i in range(len(clouds) - 1):
        for k in range(n_inter):
            a = k / n_inter
            s0, s1 = clouds[i], clouds[i + 1]
            seq.append((s0[0] if a < 0.5 else s1[0], (1 - a) * s0[1] + a * s1[1], (1 - a) * s0[2] + a * s1[2], s0[3], (1 - a) * s0[4] + a * s1[4]))
    seq += [clouds[-1]] * 24
    tmp = out / "_frames"; tmp.mkdir(exist_ok=True)
    for fi, (step, C, P, y, acc) in enumerate(seq):
        fig = plt.figure(figsize=(8, 8), dpi=100)
        ax = fig.add_axes([0, 0.02, 1, 0.86], projection="3d"); S.dark3d(ax)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=S.POS_CMAP(y / (L - 1)), s=3, alpha=0.18, lw=0, depthshade=False)
        S.glow_line(ax, C[:, 0], C[:, 1], "#cfe4ff", z=C[:, 2], lw=1.2, layers=5, spread=3, alpha=0.06)
        for p in range(L):
            S.glow_scatter(ax, C[p:p + 1, 0], C[p:p + 1, 1], S.POS_CMAP(p / (L - 1)), s=70, layers=4, z=C[p:p + 1, 2], depthshade=False)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect(None, zoom=1.25)
        ax.view_init(elev=20, azim=-60 + fi * 0.8)
        fig.text(0.05, 0.95, "The necklace forms", fontsize=18, fontweight="bold", color=S.TEXT, va="top")
        fig.text(0.05, 0.905, f"training step {step:>6,d}     moved-revisit accuracy {acc:5.1%}", fontsize=11, color=S.TEXT2, va="top", family="DejaVu Sans Mono")
        bar = fig.add_axes([0.05, 0.035, 0.9, 0.008]); bar.axis("off")
        bar.barh(0, 1, color=S.GRID, height=1); bar.barh(0, np.log1p(step) / np.log1p(cfg["iters"]), color=S.GOLD, height=1); bar.set_xlim(0, 1)
        fig.savefig(tmp / f"f{fi:04d}.png", facecolor=S.BG); plt.close(fig)
        frames.append(tmp / f"f{fi:04d}.png")
    import subprocess, shutil
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "f%04d.png"),
                        "-pix_fmt", "yuv420p", "-vf", "scale=800:800", str(out / "07_necklace_forming.mp4")], check=False)
    imgs = [Image.open(f).convert("RGB").resize((480, 480), Image.LANCZOS) for f in frames]
    imgs = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for im in imgs]
    imgs[0].save(out / "07_necklace_forming.gif", save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    for f in frames: f.unlink()
    tmp.rmdir()


def run_all(run_dir: Path, out: Path, animate=True):
    S.apply()
    out.mkdir(parents=True, exist_ok=True)
    model, cfg = load(run_dir)
    L = 10
    d = A.collect(model, [("line", L)], n_episodes=600, seed=3)
    du = A.collect(untrained(cfg), [("line", L)], n_episodes=600, seed=3)
    pr = A.probe_suite(d, du)
    d["_clf"], d["_sc"] = pr.pop("_clf"), pr.pop("_scaler")
    _, rows = fig_learning(run_dir, out, cfg)
    fig_necklace(d, out, L)
    fig_trajectory(d, out, L)
    fig_probes(pr, out, L)
    fig_wall(d, out, L, pr["chance_cls"])
    gen = fig_generalization(model, cfg, out)
    if animate:
        anim_forming(run_dir, cfg, out, L)
    summary = {**{k: float(v) for k, v in A.accuracy_breakdown(A.collect(model, specs_of(cfg), 600, seed=9)).items()},
               **{k: float(v) for k, v in pr.items()}, **{f"gen_{k}": float(v) for k, v in gen.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--out", required=True)
    p.add_argument("--no-anim", action="store_true")
    a = p.parse_args()
    print(json.dumps(run_all(Path(a.run), Path(a.out), not a.no_anim), indent=2))


if __name__ == "__main__":
    main()
