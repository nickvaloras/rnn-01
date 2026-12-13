"""Sweep-level figures: seed-averaged heatmaps (one row per world) + every-run strip plot."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import style as S

SEQ = LinearSegmentedColormap.from_list("seq", ["#141a28", "#0f4a96", "#1b64be", "#338ced", "#9dc8f7", "#e3f0ff"])
ORDER = ["none", "low", "med", "high"]


def _cell(rows, k, **match):
    v = [r.get(k) for r in rows if all((r.get(a) if r.get(a) is not None else "-") == b for a, b in match.items())]
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return np.mean(v) if v else np.nan


def sweep_figures(out: Path, rows, spec):
    S.apply()
    fd = Path(out) / "figures"; fd.mkdir(exist_ok=True)
    for r in rows:
        r.setdefault("world", "line"); r["pressure"] = r.get("pressure") or "-"
    worlds = [w for w in ["line", "ring", "tree", "grid", "mix"] if any(r["world"] == w for r in rows)]
    pres = [p for p in ORDER if any(r["pressure"] == p for r in rows)] or ["-"]
    hid = sorted({r["hidden"] for r in rows})
    metrics = [("moved_revisit_acc", "moved-revisit accuracy", "{:.0%}", (0, 1))]
    if "line" in worlds:
        metrics += [("trained_selectivity", "line probe selectivity (R² true − control)", "{:.2f}", None),
                    ("gen_L15", "line: held-out length 15", "{:.0%}", (0, 1))]
    panels = [(w, m) for w in worlds for m in metrics[:1]] + ([("line", m) for m in metrics[1:]] if "line" in worlds else [])
    nc = min(4, len(panels)); nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.8 * nr + 1.4), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=1 - 1.5 / (3.8 * nr + 1.4), bottom=0.08, wspace=0.4, hspace=0.55)
    for ax, (w, (k, lab, fmt, lim)) in zip(axes.flat, panels):
        M = np.array([[_cell(rows, k, world=w, hidden=h, pressure=p) for p in pres] for h in hid])
        vmin, vmax = lim if lim else (np.nanmin(M), np.nanmax(M))
        ax.imshow(M, cmap=SEQ, aspect="auto", vmin=vmin, vmax=vmax)
        for i in range(len(hid)):
            for j in range(len(pres)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", color=S.TEXT, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(pres))); ax.set_xticklabels(pres); ax.set_yticks(range(len(hid))); ax.set_yticklabels(hid)
        ax.set_xlabel("pressure"); ax.set_ylabel("hidden units"); ax.grid(False); ax.set_title(f"{w}: {lab}", fontsize=10)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    n_seeds = len({r["seed"] for r in rows})
    S.headline(fig, "Sweep: capacity × pressure", f"Each cell = mean over up to {n_seeds} seed(s). {len(rows)} finished runs.")
    fig.savefig(fd / "sweep_heatmaps.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.14)
    rng = np.random.default_rng(0)
    groups = [(w, p) for w in worlds for p in pres]
    for g, (w, p) in enumerate(groups):
        for i, h in enumerate(hid):
            v = [r["moved_revisit_acc"] for r in rows if r["hidden"] == h and r["pressure"] == p and r["world"] == w]
            x = g + (i - (len(hid) - 1) / 2) * 0.18 + rng.uniform(-0.03, 0.03, len(v))
            S.glow_scatter(ax, x, v, SEQ(0.35 + 0.6 * i / max(1, len(hid) - 1)), s=24, layers=3)
    for i, h in enumerate(hid):
        ax.scatter([], [], color=SEQ(0.35 + 0.6 * i / max(1, len(hid) - 1)), label=f"{h} units")
    ax.legend(loc="lower left", ncol=len(hid))
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f"{w}\n{p}" for w, p in groups], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("moved-revisit accuracy"); ax.grid(axis="x", visible=False)
    ax.axhline(1 / 16, color=S.GRAY, ls=(0, (2, 3)), lw=1)
    S.headline(fig, "Every run, every seed", "One dot per trained network.")
    fig.savefig(fd / "sweep_strip.png"); plt.close(fig)
