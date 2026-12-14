"""Figures for the simulated-participant networks.  python -m rnn01.paradigm.net_figures --res runs/participants/results.pkl --out DIR"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import style as S
from .design import paradigm

DES = {"Env 1 → 4": ("Env 1 → 4", S.TEXT2), "Env 1 → 2(5) → 4": ("+ Env 2 (n=5)", S.AQUA),
       "Env 1 → 3(12) → 4": ("+ Env 3 (n=12)", S.ORANGE), "Env 1 → 2(5) → 3(12) → 4": ("+ Env 2 (5) + Env 3 (12)", S.BLUE)}
P1, P2 = "Env 4 · phase 1", "Env 4 · phase 2"
FOOT = ("Simulated participants (rnn01/paradigm/participants.py): one small recurrent network each, learning trial by trial with feedback; "
        "4 × 48 networks per design. Response = direction (b left/right of a; on the ring, the shorter way). RT proxy = time spent unsure over 5 ponder steps.")


def recs(R, name, env, le=0.1):
    return [R[k][env] for k in sorted(R) if k[0] == name and k[2] == le]


def stack(rs, blk, key):
    return np.concatenate([r[blk][key] if blk < len(r) else r[-1][key] for r in rs])


def fig_prior(R, out):
    e4 = paradigm()[3]
    fig = plt.figure(figsize=(16, 6.4))
    S.headline(fig, "What the earlier worlds do to Env 4 (networks)",
               "Left: inference on untaught Env 4 pairs, block by block. Middle: the RT proxy falls with distance in every group, a symbolic distance "
               "effect: the networks answer from a map, not by chaining. Right: the size of a single intervening sparse line. Small worlds are free; "
               "a large one costs near-pair accuracy in Env 4 and, below, makes the ring revision more destructive.")
    ax = fig.add_axes([0.04, 0.12, 0.28, 0.58])
    for name, (lab, col) in DES.items():
        rs = recs(R, name, P1)
        y = [stack(rs, b, "acc_untaught").mean() for b in range(8)]
        S.glow_line(ax, np.arange(1, 9), y, col, lw=1.8, layers=4)[0].set_label(lab)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0.8, 8.2); ax.set_ylim(0.5, 1.0); ax.set_xlabel("Env 4 training block"); ax.set_ylabel("untaught-pair accuracy")
    ax.set_title("Inference in Env 4")
    ax.axhline(0.5, color=S.GRAY, lw=0.8, ls=":")

    ax = fig.add_axes([0.38, 0.12, 0.26, 0.58])
    for name, (lab, col) in DES.items():
        rs = recs(R, name, P1)
        r0 = rs[0][-1]; dl, un = r0["d_line"], r0["untaught"]
        rt = stack(rs, 7, "rt")
        y = [rt[:, (dl == d) & un].mean() for d in range(2, 9)]
        ax.plot(range(2, 9), y, "o-", color=col, ms=5, lw=1.8)
    ax.set_xlabel("inferential distance"); ax.set_ylabel("RT proxy (steps unsure)"); ax.set_title("Symbolic distance effect, end of phase 1")

    ax = fig.add_axes([0.71, 0.12, 0.26, 0.58])
    ns = [5, 6, 7, 8, 10, 12, 15]
    near, far, rev = [], [], []
    for n in ns:
        rs = recs(R, f"sweep n={n}", P1)
        r0 = rs[0][-1]; dl, un = r0["d_line"], r0["untaught"]
        c = stack(rs, 7, "correct")
        near.append(c[:, (dl <= 3) & un].mean()); far.append(c[:, (dl >= 6) & un].mean())
        p2 = recs(R, f"sweep n={n}", P2)
        wr = r0["d_line"] != r0["d_ring"]
        rev.append(stack(p2, 29, "pred_ring")[:, ~wr & un].mean())
    base = recs(R, "Env 1 → 4", P1); r0 = base[0][-1]
    c = stack(base, 7, "correct"); dl, un = r0["d_line"], r0["untaught"]
    ax.axhline(c[:, (dl <= 3) & un].mean(), color=S.GRAY, lw=0.8, ls=":")
    S.glow_line(ax, ns, far, S.BLUE, lw=1.8, layers=4); S.glow_line(ax, ns, near, S.ORANGE, lw=1.8, layers=4)
    S.glow_line(ax, ns, rev, S.AQUA, lw=1.8, layers=4)
    for y, lab in ((far, "Env 4 far pairs (d ≥ 6)"), (near, "Env 4 near pairs (d ≤ 3)"), (rev, "phase 2: unwrapped pairs kept")):
        ax.text(15.3, y[-1], lab, color=S.TEXT, fontsize=7.5, va="center")
    ax.text(5, c[:, (dl <= 3) & un].mean() + 0.01, "no intervening world", color=S.TEXT2, fontsize=7)
    ax.set_xlim(4.5, 22); ax.set_ylim(0.5, 1.02); ax.set_xlabel("size of the intervening sparse line (Env 1 → n → 4)")
    ax.set_ylabel("accuracy"); ax.set_title("Dose–response: one intervening world")
    S.footer(fig, FOOT)
    fig.savefig(out / "r1_prior.png"); plt.close(fig)
    return dict(sweep_n=ns, near=np.round(near, 3).tolist(), far=np.round(far, 3).tolist(), p2_unwrapped_kept=np.round(rev, 3).tolist())


def fig_revision(R, out):
    e4, e4b = paradigm()[3:5]
    fig = plt.figure(figsize=(16, 6.4))
    S.headline(fig, "Revision is slow, partial, and costs more after a big line",
               "Phase 2 adds one fact: the ends touch. Solid: wrapped pairs answered the ring way (the revision). Dashed: unwrapped pairs still right "
               "(collateral damage). Networks first learn the new A–I fact as an exception, then slowly flip the pairs nearest to it; after a large Env 3 "
               "they start sooner but tear the rest of the map. Right: Env 4 test pairs. Wrapped pairs get slower, unwrapped faster: the map-user fingerprint, not the chainer's.")
    ax = fig.add_axes([0.04, 0.12, 0.4, 0.58])
    summ = {}
    for name, (lab, col) in DES.items():
        rs = recs(R, name, P2)
        r0 = rs[0][0]; wr = r0["d_line"] != r0["d_ring"]; un = r0["untaught"]
        y = [stack(rs, b, "pred_ring")[:, wr & un].mean() for b in range(30)]
        z = [stack(rs, b, "pred_ring")[:, ~wr & un].mean() for b in range(30)]
        x = np.arange(1, 31)
        S.glow_line(ax, x, y, col, lw=1.8, layers=4)[0].set_label(lab); ax.plot(x, z, color=col, lw=1.2, ls="--", alpha=0.9)
        summ[lab] = dict(wrapped_ring=round(y[-1], 3), unwrapped=round(z[-1], 3))
    ax.legend(fontsize=8, loc="center right")
    ax.set_xlim(0, 31); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("phase 2 block (adjacent pairs + the new A–I pair)"); ax.set_ylabel("share of answers")
    ax.set_title("Wrapped pairs answered as a ring (solid) · unwrapped pairs still right (dashed)")

    ax = fig.add_axes([0.52, 0.12, 0.45, 0.58])
    labels = [f"{chr(65+a)}–{chr(65+b)}\n{abs(b-a)}→{abs(e4b.rel(a,b))}" for a, b in e4.test]
    x = np.arange(8)
    wrapped = np.array([abs(b - a) != abs(e4b.rel(a, b)) for a, b in e4.test])
    for xi in x[wrapped]:
        ax.axvspan(xi - 0.45, xi + 0.45, color=S.GOLD, alpha=0.07, lw=0)
    w = 0.2
    for k, (name, (lab, col)) in enumerate(DES.items()):
        p1, p2 = recs(R, name, P1), recs(R, name, P2)
        idx = p1[0][-1]["test_idx"]
        d_rt = stack(p2, 29, "rt")[:, idx].mean(0) - stack(p1, 7, "rt")[:, idx].mean(0)
        ring = stack(p2, 29, "pred_ring")[:, idx].mean(0)
        ax.bar(x + (k - 1.5) * w, d_rt, w * 0.86, color=col, label=lab, zorder=3)
        for xi, v, rg in zip(x + (k - 1.5) * w, d_rt, ring):
            if wrapped[int(round(xi))]:
                ax.text(xi, v + (0.02 if v >= 0 else -0.02), f"{rg*100:.0f}", fontsize=6, color=S.TEXT2, ha="center",
                        va="bottom" if v >= 0 else "top")
    ax.axhline(0, color=S.TEXT2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RT proxy change, phase 2 − phase 1"); ax.legend(fontsize=7.5, loc="upper right")
    ax.set_title("Env 4 test pairs (numbers: % ring answers on wrapped pairs)")
    S.footer(fig, FOOT)
    fig.savefig(out / "r2_revision.png"); plt.close(fig)
    return summ


def _frame(E1, E2):
    """2-D frame: x = best linear read-out of line position from the phase-1 codes;
    y = main direction the codes moved during phase 2, orthogonal to x."""
    n = E1.shape[0]; pos = np.arange(n) - (n - 1) / 2
    X = E1 - E1.mean(0)
    w = np.linalg.lstsq(X, pos, rcond=None)[0]; w /= np.linalg.norm(w)
    D = (E2 - E2.mean(0)) - X
    D = D - np.outer(D @ w, w)
    _, _, Vt = np.linalg.svd(D, full_matrices=False)
    v = Vt[0] - (Vt[0] @ w) * w; v /= np.linalg.norm(v)
    m = E1.mean(0)
    return lambda E: np.stack([(E - m) @ w, (E - m) @ v], 1)


def _p_right(rs, blk, n=9):
    r0 = rs[0][0]; pairs = r0["pairs"]
    pl = stack(rs, blk, "p_line").mean(0)
    M = np.full((n, n), np.nan)
    for (a, b), p in zip(pairs, pl):
        M[a, b] = p if b > a else 1 - p
    return M


def fig_geometry(R, out):
    """Relational matrices (P answer 'right') before/after phase 2, plus embedding stats."""
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("lr", [S.ORANGE, "#5a2a14", "#1a1d24", "#123a6a", S.BLUE])
    fig = plt.figure(figsize=(16, 9))
    S.headline(fig, "The map doesn't bend; the answers do",
               "Each square is a group's answer to 'is the column item right of the row item?' (blue = right, orange = left) for every Env 4 pair. "
               "A line is a clean triangle; a ring flips the far corners (gold boxes: the pairs whose shorter way round wraps). After 30 Phase-2 blocks the "
               "networks flip the corners nearest the new A–I link, from the outside in. The item codes themselves stay a line (A and I end up further "
               "apart, not closer): the revision lives in the read-out, an exception layered on a line map. After a big Env 3 the flip spreads into "
               "the middle of the map, where it does damage.")
    rows = [("Env 1 → 4", "Env 1 → 4"), ("Env 1 → 3(12) → 4", "after Env 3 (n=12)")]
    stats = {}
    from .design import displacement
    wrapped = np.array([[a != b and abs(b - a) != abs(displacement(a, b, 9, "ring")) for b in range(9)] for a in range(9)])
    for r, (name, lab) in enumerate(rows):
        p1, p2 = recs(R, name, P1), recs(R, name, P2)
        mats = [(_p_right(p1, 7), "end of phase 1"), (_p_right(p2, 4), "phase 2 · block 5"), (_p_right(p2, 29), "phase 2 · block 30")]
        ring = np.array([[np.nan if a == b else float(displacement(a, b, 9, "ring") > 0) for b in range(9)] for a in range(9)])
        mats.append((ring, "a true ring"))
        for c, (M, tt) in enumerate(mats):
            ax = fig.add_axes([0.04 + c * 0.235, 0.07 + (1 - r) * 0.41, 0.2, 0.31])
            ax.imshow(M, cmap=cm, vmin=0, vmax=1); ax.grid(False)
            for a in range(9):
                for b in range(9):
                    if wrapped[a, b]:
                        ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=S.GOLD, lw=0.9))
            ax.set_xticks(range(9)); ax.set_yticks(range(9))
            ax.set_xticklabels([chr(65 + i) for i in range(9)], fontsize=7); ax.set_yticklabels([chr(65 + i) for i in range(9)], fontsize=7)
            ax.set_title(f"{lab if c < 3 else 'target'} · {tt}", fontsize=9)
            for sp in ax.spines.values():
                sp.set_visible(False)
        E1 = p1[0][-1]["emb"]; E2 = p2[0][-1]["emb"]
        g1 = np.linalg.norm(E1[:, 0] - E1[:, 8], axis=1); g2 = np.linalg.norm(E2[:, 0] - E2[:, 8], axis=1)
        stats[lab] = dict(A_I_gap_ratio=float(np.median(g2 / g1)))
    S.footer(fig, FOOT)
    fig.savefig(out / "r3_relational_matrices.png"); plt.close(fig)
    return stats


def fig_individual(R, out):
    """Learning-rate individual differences: fast binders memorise."""
    fig = plt.figure(figsize=(9, 6))
    S.headline(fig, "Fast binders memorise",
               "Same design (Env 1 → 2(5) → 3(12) → 4), different item learning rates. Networks that bind new items fastest learn taught pairs "
               "quickest but infer least: a memory-leaning individual difference that the arbitration model treats as a cost parameter.")
    ax = fig.add_axes([0.1, 0.12, 0.85, 0.58])
    les = [0.03, 0.1, 0.3, 1.0]
    for le, col in zip(les, [S.GRAY, S.BLUE, S.AQUA, S.ORANGE]):
        rs = recs(R, "Env 1 → 2(5) → 3(12) → 4", P1, le)
        u = [stack(rs, b, "acc_untaught").mean() for b in range(8)]
        t = [stack(rs, b, "acc_taught").mean() for b in range(8)]
        S.glow_line(ax, np.arange(1, 9), u, col, lw=1.8, layers=4)
        ax.plot(np.arange(1, 9), t, color=col, lw=1.1, ls="--")
        ax.text(8.15, u[-1], f"item rate {le}", color=S.TEXT, fontsize=8, va="center")
    ax.set_xlim(0.8, 10); ax.set_ylim(0.5, 1.01)
    ax.set_xlabel("Env 4 block"); ax.set_ylabel("accuracy (solid: untaught, dashed: taught)")
    S.footer(fig, "Simulated participants; 4 × 48 networks per rate.")
    fig.savefig(out / "r4_individual.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); S.apply()
    R = pickle.load(open(a.res, "rb"))
    summ = dict(prior=fig_prior(R, out), revision=fig_revision(R, out), geometry=fig_geometry(R, out))
    fig_individual(R, out)
    (out / "networks_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
