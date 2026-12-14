"""Figures for the paradigm and the explicit arbitration model.  python -m rnn01.paradigm.arb_figures --out DIR"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .. import style as S
from .arbitration import (Params, p_map, revision_choice, run_sequence, sample_params, simulate_test,
                          slope_classifier_accuracy)
from .design import make_env, paradigm

MEM, MAP, REMAP, PATCH = S.ORANGE, S.BLUE, S.AQUA, "#b06ee8"
DIST_CMAP = LinearSegmentedColormap.from_list("d", ["#5a1d06", "#c4501a", "#e76624", "#f2b84b", "#fff4d6"])
FOOT = "Explicit two-system model (rnn01/paradigm/arbitration.py). Parameters are illustrative; shapes, not numbers, are the prediction."


def _env_panel(ax, env, ring=False, title=""):
    n = env.n
    if ring:
        ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        xy = np.stack([np.cos(ang), np.sin(ang)], 1) * 1.0
    else:
        xy = np.stack([np.linspace(-1.3, 1.3, n), np.full(n, -0.55)], 1)
    for i, j in env.taught:
        if len(env.taught) > n + 1 and abs(i - j) > 1:
            continue
        c = S.GOLD if (ring and {i, j} == {0, n - 1}) else S.TEXT2
        S.glow_line(ax, xy[[i, j], 0], xy[[i, j], 1], c, lw=1.6 if c == S.GOLD else 1.0, layers=5,
                    spread=3, alpha=0.08 if c == S.GOLD else 0.03)
    if len(env.taught) > n + 1:  # dense: draw all taught pairs as faint arcs below
        for i, j in env.taught:
            if abs(i - j) > 1:
                t = np.linspace(0, np.pi, 40); cx = (xy[i, 0] + xy[j, 0]) / 2; r = abs(xy[j, 0] - xy[i, 0]) / 2
                ax.plot(cx + r * np.cos(t), xy[i, 1] - 0.35 * r * np.sin(t), color=S.TEXT2, lw=0.5, alpha=0.35)
    dmax = 8
    for k, (a, b) in enumerate(env.test):
        d = abs(env.rel(a, b))
        col = DIST_CMAP(0.15 + 0.85 * (d - 1) / (dmax - 1))
        p, q = xy[a], xy[b]
        mid = (p + q) / 2
        if ring:
            ctrl = mid * 0.25
        else:
            ctrl = mid + np.array([0, 0.25 + 0.32 * abs(q[0] - p[0])])
        t = np.linspace(0, 1, 50)[:, None]
        curve = (1 - t) ** 2 * p + 2 * (1 - t) * t * ctrl + t ** 2 * q
        S.glow_line(ax, curve[:, 0], curve[:, 1], col, lw=1.4, layers=5, spread=3, alpha=0.06)
        ax.text(*(curve[25] + (np.array([0, 0.07]) if not ring else curve[25] * 0.12)), str(k + 1),
                fontsize=6.5, color=S.TEXT2, ha="center", va="center")
    S.glow_scatter(ax, xy[:, 0], xy[:, 1], S.POS_CMAP(np.linspace(0.15, 1, n)), s=34, zorder=5)
    for i in range(n):
        off = xy[i] * 0.17 if ring else np.array([0, -0.17])
        ax.text(*(xy[i] + off), chr(65 + i), fontsize=7.5, color=S.TEXT, ha="center", va="center")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlim(-1.55, 1.55); ax.set_ylim(-1.35, 1.45); ax.set_aspect("equal"); ax.axis("off")


def fig_paradigm(out, n3=12):
    envs = paradigm(5, n3)
    fig = plt.figure(figsize=(16, 5.6))
    S.headline(fig, "Four worlds, one hidden ruler",
               "Grey: relations taught with feedback (Env 1 shows every pair). Arcs: the one-pass Hamiltonian test, numbered in order, "
               "coloured by inferential distance (dark = near, light = far). Curated by exhaustive search for the widest spread of distances; "
               "in Env 4 half of the test pairs change distance when the gold link closes the ring.")
    titles = ["Env 1 · 9 items · all pairs", "Env 2 · 5 items · adjacent only", f"Env 3 · {n3} items · adjacent only",
              "Env 4 · phase 1 · looks like a line", "Env 4 · phase 2 · the ends touch"]
    for k, (e, t) in enumerate(zip(envs, titles)):
        ax = fig.add_axes([0.01 + k * 0.197, 0.08, 0.19, 0.7])
        _env_panel(ax, e, ring=(k == 4), title=t)
        d = [abs(e.rel(a, b)) for a, b in e.test]
        ax.text(0, -1.3, "test distances  " + " ".join(map(str, d)), fontsize=7, color=S.TEXT2, ha="center")
    S.footer(fig, "Item letters are positions on the hidden structure; participants (and networks) see arbitrary stimuli, reshuffled per environment.")
    fig.savefig(out / "p1_paradigm.png"); plt.close(fig)


def fig_signatures(out, rng):
    P = Params()
    envs = paradigm()
    e4, e4b = envs[3], envs[4]
    fig = plt.figure(figsize=(15, 6.2))
    S.headline(fig, "Two ways to answer, two opposite fingerprints",
               "Left: on a line, chaining pays per link (RT rises with distance); a map pays for closeness (RT falls: the symbolic distance effect). "
               "Right: when Env 4's ends are revealed to touch, the four wrapped test pairs move in opposite directions: chainers get faster "
               "(shorter chains), map users who rebuild a ring get slower (the pair is now close), patchers keep the line and get them wrong.")
    ax = fig.add_axes([0.05, 0.12, 0.36, 0.6])
    d = np.arange(1, 12)
    pop = sample_params(rng, 400, P)
    for strat, f, col, lab in (("memory", lambda d, p: p.t0 + p.tau * d, MEM, "memory · chaining"),
                               ("map", lambda d, p: p.t0_map + p.beta / d, MAP, "structure · map")):
        R = np.array([[f(x, p) for x in d] for p in pop]) / 1000
        lo, hi = np.percentile(R, [10, 90], 0)
        ax.fill_between(d, lo, hi, color=col, alpha=0.13, lw=0)
        S.glow_line(ax, d, np.median(R, 0), col)
        ax.text(11.2, np.median(R, 0)[-1], lab, color=S.TEXT, fontsize=9, va="center")
    ax.set_xlabel("inferential distance (links between the two items)"); ax.set_ylabel("predicted RT (s)")
    ax.set_xlim(1, 14.5); ax.set_title("Hamiltonian test on a line")
    ax.axvspan(1.6, 4.4, color=S.GRID, alpha=0.5, lw=0)
    ax.text(3, ax.get_ylim()[1] * 0.97, "all Env 2 (n=5)\ntest distances", fontsize=7.5, color=S.TEXT2, ha="center", va="top")

    ax = fig.add_axes([0.5, 0.12, 0.47, 0.6])
    labels = [f"{chr(65+a)}–{chr(65+b)}" for a, b in e4.test]
    x = np.arange(len(labels))
    wrapped = np.array([abs(b - a) != abs(e4b.rel(a, b)) for a, b in e4.test])
    for xi in x[wrapped]:
        ax.axvspan(xi - 0.45, xi + 0.45, color=S.GOLD, alpha=0.07, lw=0)
    rows = {}
    for strat, env, s2 in (("memory", e4, "memory"), ("map", e4, "remap"), ("map", e4, "patch")):
        r1 = np.array([[simulate_test(p, e4, strat, rng)[i]["rt"] for i in range(8)] for p in pop[:300]])
        r2 = np.array([[simulate_test(p, e4b, s2, rng)[i]["rt"] for i in range(8)] for p in pop[:300]])
        a2 = np.array([[simulate_test(p, e4b, s2, rng)[i]["p_correct"] for i in range(8)] for p in pop[:300]])
        rows[s2] = (np.median(r2 - r1, 0) / 1000, a2.mean(0))
    w = 0.26
    for k, (s2, col, lab) in enumerate((("memory", MEM, "chainer"), ("remap", REMAP, "map → rebuilt ring"),
                                         ("patch", PATCH, "map → patched line"))):
        dv, acc = rows[s2]
        ax.bar(x + (k - 1) * w, dv, w * 0.86, color=col, label=lab, zorder=3)
        for xi, a_, v in zip(x + (k - 1) * w, acc, dv):
            if a_ < 0.5:
                ax.text(xi, v + (0.03 if v >= 0 else -0.03), "✗", color=S.TEXT, fontsize=9, ha="center",
                        va="bottom" if v >= 0 else "top")
    ax.axhline(0, color=S.TEXT2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{l}\n{abs(b-a)}→{abs(e4b.rel(a,b))}" for l, (a, b) in zip(labels, e4.test)], fontsize=8)
    ax.set_ylabel("RT change, phase 2 − phase 1 (s)")
    ax.set_title("Env 4 test pairs (line distance → ring distance)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.text(x[wrapped].mean(), ax.get_ylim()[1] * 0.92, "wrapped pairs: the diagnostic ones", color=S.GOLD,
            fontsize=8.5, ha="center")
    S.footer(fig, FOOT + "  ✗ = predicted wrong (line answer).")
    fig.savefig(out / "p2_signatures.png"); plt.close(fig)


def fig_landscape(out, rng):
    P = Params()
    ns = np.arange(3, 17); ss = np.linspace(0, 0.9, 61)
    Z = np.array([[p_map(n, s, P) for n in ns] for s in ss])
    fig = plt.figure(figsize=(14, 6.6))
    S.headline(fig, "Cost arbitration: where memory stops paying",
               "Colour: probability a participant commits to a map, given the environment's size and the line schema they bring. "
               "White line: the switch point (50%). Paths: the average participant's schema walking through Env 1 → 2 → 3 → 4 "
               "under three designs. A small Env 2 sits in memory territory and barely moves the schema; a large Env 3 forces a map and pushes the schema up, "
               "so Env 4 starts deep in map territory.")
    ax = fig.add_axes([0.06, 0.11, 0.55, 0.62])
    cmap = LinearSegmentedColormap.from_list("pm", [S.blend(MEM, a=0.55), "#2a1a14", S.BG, "#13233a", S.blend(MAP, a=0.85)])
    im = ax.pcolormesh(ns, ss, Z, cmap=cmap, vmin=0, vmax=1, shading="nearest")
    ax.contour(ns, ss, Z, levels=[0.5], colors=[S.TEXT], linewidths=1.2)
    ax.grid(False)
    designs = [((5, 12), S.GOLD, "Env 2 = 5, Env 3 = 12"), ((12, 5), "#ff8fb1", "Env 2 = 12, Env 3 = 5"),
               ((5, 5), S.TEXT2, "Env 2 = 5, Env 3 = 5")]
    pop = sample_params(rng, 3000, P)
    summary = {}
    for (n2, n3), col, lab in designs:
        seq = [9, n2, n3, 9]
        S_ = np.zeros((len(pop), 4)); U = np.zeros((len(pop), 4))
        for i, p in enumerate(pop):
            h, _ = run_sequence(p, seq, rng)
            S_[i] = [x[0] for x in h]; U[i] = [x[2] for x in h]
        sm = S_.mean(0)
        xs = np.array(seq, float) + {S.GOLD: 0, "#ff8fb1": 0.12, S.TEXT2: -0.12}[col]
        S.glow_line(ax, xs, sm, col, lw=1.6, layers=5, spread=3)
        S.glow_scatter(ax, xs, sm, col, s=40, zorder=6)
        for k, nm in enumerate(["1", "2", "3", "4"]):
            ax.text(xs[k] + 0.18, sm[k] + 0.012, nm, color=col, fontsize=8, fontweight="bold")
        summary[lab] = dict(schema=sm.round(3).tolist(), p_map=U.mean(0).round(3).tolist())
    ax.set_xlabel("items in the environment (n)"); ax.set_ylabel("line schema carried in (s)")
    ax.set_title("P(map)")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)
    cb.ax.tick_params(colors=S.TEXT2, labelsize=7)

    ax2 = fig.add_axes([0.71, 0.11, 0.27, 0.62])
    labs = list(summary)
    cols = [S.GOLD, "#ff8fb1", S.TEXT2]
    for k, (lab, col) in enumerate(zip(labs, cols)):
        pm = summary[lab]["p_map"]
        ax2.plot([1, 2, 3, 4], pm, "o-", color=col, lw=2, ms=7, label=lab)
    ax2.set_xticks([1, 2, 3, 4]); ax2.set_xticklabels(["Env 1", "Env 2", "Env 3", "Env 4"])
    ax2.set_ylim(-0.03, 1.03); ax2.set_ylabel("share of participants using a map")
    ax2.set_title("Who uses a map, by environment"); ax2.legend(fontsize=8, loc="center left")
    S.footer(fig, FOOT)
    fig.savefig(out / "p3_landscape.png"); plt.close(fig)
    return summary


def fig_design(out, rng):
    P = Params()
    n2s = np.arange(3, 10); n3s = np.arange(6, 17)
    pop = sample_params(rng, 800, P)
    G = np.zeros((len(n2s), len(n3s))); G3 = np.zeros_like(G)
    for i, n2 in enumerate(n2s):
        for j, n3 in enumerate(n3s):
            s_list = []
            for p in pop:
                h, s = run_sequence(p, [9, n2, n3], rng)
                s_list.append(p_map(9, s, p))
            G[i, j] = np.mean(s_list)
    nn = np.arange(5, 16)
    acc1 = [slope_classifier_accuracy(n, P, 1, 1500, 1) for n in nn]
    acc2 = [slope_classifier_accuracy(n, P, 2, 1500, 2) for n in nn]
    fig = plt.figure(figsize=(14, 6.4))
    S.headline(fig, "Designing Env 2 and Env 3",
               "Left: share of participants predicted to start Env 4 with a map, for every (Env 2, Env 3) size pair. "
               "Right: can one Hamiltonian pass tell a chainer from a map user? Each simulated participant is classified by the sign of their "
               "RT-vs-distance slope. At n = 5 the test only spans distances 2–4, so a single pass misclassifies about one in five.")
    ax = fig.add_axes([0.06, 0.11, 0.45, 0.62])
    cmap = LinearSegmentedColormap.from_list("b", [S.BG, "#13233a", "#1757ac", "#338ced", "#9dc8f7"])
    im = ax.pcolormesh(n3s, n2s, G, cmap=cmap, vmin=G.min(), vmax=1, shading="nearest"); ax.grid(False)
    for i, n2 in enumerate(n2s):
        for j, n3 in enumerate(n3s):
            ax.text(n3, n2, f"{G[i,j]*100:.0f}", ha="center", va="center", fontsize=6.5,
                    color=S.TEXT)
    ax.add_patch(plt.Rectangle((12 - 0.5, 5 - 0.5), 1, 1, fill=False, ec=S.GOLD, lw=2))
    ax.text(12, 5.62, "proposed", color=S.GOLD, fontsize=7.5, ha="center", va="bottom", fontweight="bold")
    ax.set_xlabel("Env 3 size"); ax.set_ylabel("Env 2 size"); ax.set_title("P(map at the start of Env 4), %")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False)

    ax2 = fig.add_axes([0.62, 0.11, 0.35, 0.62])
    S.glow_line(ax2, nn, np.array(acc1) * 100, S.TEXT2, lw=1.8, layers=4)
    S.glow_line(ax2, nn, np.array(acc2) * 100, S.GOLD, lw=1.8, layers=4)
    ax2.text(nn[-1] + 0.2, acc1[-1] * 100, "1 pass", color=S.TEXT, fontsize=8.5, va="center")
    ax2.text(nn[-1] + 0.2, acc2[-1] * 100, "2 passes", color=S.TEXT, fontsize=8.5, va="center")
    ax2.axvline(5, color=S.GRID, lw=6, alpha=0.6, zorder=0)
    ax2.set_xlim(4.5, 17.5); ax2.set_ylim(70, 100)
    ax2.set_xlabel("items (n); test = n−1 pairs"); ax2.set_ylabel("strategy correctly classified (%)")
    ax2.set_title("Diagnosticity of the Hamiltonian test")
    S.footer(fig, FOOT)
    fig.savefig(out / "p4_design.png"); plt.close(fig)
    return dict(n2=n2s.tolist(), n3=n3s.tolist(), p_map_env4=G.round(3).tolist(),
                diag_n=nn.tolist(), diag_1pass=np.round(acc1, 3).tolist(), diag_2pass=np.round(acc2, 3).tolist())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S.apply(); rng = np.random.default_rng(0)
    fig_paradigm(out)
    fig_signatures(out, rng)
    summ = dict(landscape=fig_landscape(out, rng), design=fig_design(out, rng),
                p_remap=float(np.mean([revision_choice(p, 0.5) for p in sample_params(rng, 2000)])),
                routes={e.name: e.route for e in paradigm()})
    (out / "arbitration_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ["landscape"], indent=0), summ["p_remap"], summ["design"]["diag_1pass"])


if __name__ == "__main__":
    main()
