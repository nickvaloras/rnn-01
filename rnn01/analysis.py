"""Analyses: accuracy breakdowns, linear probes with controls, geometry."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .env import STAY, sample_batch
from .model import WalkerGRU

CHANCE = 1 / 16


@torch.no_grad()
def collect(model: WalkerGRU, specs, n_episodes=512, n_steps=100, seed=123):
    """Run the model on fresh episodes; return numpy arrays.

    H[t] is the state after reading (act[t], obs[t]); it is the state used to
    predict obs[t+1], so we align it with tpos = pos[t+1] (the node being predicted).
    """
    model.eval()
    rng = np.random.default_rng(seed)
    b = sample_batch(rng, n_episodes, specs, n_steps, model.n_obs)
    logits, H = model(b["act"], b["obs"], noise=False)
    d = {k: v.numpy() for k, v in b.items()}
    d["H"] = H.numpy()
    d["pred"] = logits.argmax(-1).numpy()
    d["tpos"] = d["pos"][:, 1:]
    d["correct"] = d["pred"] == d["obs"][:, 1:]
    d["moved"] = d["pos"][:, 1:] != d["pos"][:, :-1]
    # first time a move is blocked by a wall (only then can absolute position on a line be known)
    bump = (d["act"] != STAY) & ~d["moved"]
    # position relative to the start node (the only well-defined frame on a ring)
    d["rel"] = (d["tpos"] - d["pos"][:, :1]) % d["L"][:, None]
    d["first_bump"] = np.where(bump.any(1), bump.argmax(1), n_steps)
    last = np.where(bump, np.arange(n_steps)[None, :], -1)
    last = np.maximum.accumulate(last, axis=1)
    d["since_bump"] = np.where(last >= 0, np.arange(n_steps)[None, :] - last, -1)
    return d


def accuracy_breakdown(d):
    r, c, mv = d["revisit"], d["correct"], d["moved"]
    return dict(
        revisit_acc=c[r].mean(),
        moved_revisit_acc=c[r & mv].mean(),      # the non-trivial part: had to move & remember
        stay_acc=c[r & ~mv].mean(),
        first_visit_acc=c[~r].mean(),
        frac_moved=(r & mv).sum() / r.sum(),
    )


def _split(d, t_min):
    N = d["H"].shape[0]
    tr = np.arange(N) < N // 2
    def flat(mask_ep):
        X = d["H"][mask_ep, t_min:].reshape(-1, d["H"].shape[-1])
        y = d["tpos"][mask_ep, t_min:].reshape(-1)
        return X, y
    return flat(tr), flat(~tr)


def probe_suite(d_trained, d_untrained, t_min=30, n_shuffles=20, seed=0):
    """Linear probes for position on a single line length.

    - classification probe: trained vs untrained network (chance = 1/L)
    - ordinal (ridge-regression) probe: true node order vs a control task in which
      node labels are randomly permuted (Hewitt & Liang 2019 style: same probe, same
      label set, structure removed). Selectivity = R2(true) - R2(control).
    """
    rng = np.random.default_rng(seed)
    out = {}
    for tag, d in [("trained", d_trained), ("untrained", d_untrained)]:
        (Xtr, ytr), (Xte, yte) = _split(d, t_min)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        out[f"{tag}_cls_acc"] = clf.score(Xte, yte)
        out[f"{tag}_cls_within1"] = float((np.abs(clf.predict(Xte) - yte) <= 1).mean())
        r2 = Ridge(alpha=1.0).fit(Xtr, ytr).score(Xte, yte)
        L = int(ytr.max()) + 1
        ctrl = []
        for _ in range(n_shuffles):
            p = rng.permutation(L)
            ctrl.append(Ridge(alpha=1.0).fit(Xtr, p[ytr]).score(Xte, p[yte]))
        out[f"{tag}_ord_r2"] = r2
        out[f"{tag}_ord_r2_control"] = float(np.mean(ctrl))
        out[f"{tag}_ord_r2_control_sd"] = float(np.std(ctrl))
        out[f"{tag}_selectivity"] = r2 - float(np.mean(ctrl))
        if tag == "trained":
            out["_clf"], out["_scaler"] = clf, sc
    L = int(d_trained["tpos"].max()) + 1
    out["chance_cls"] = 1 / L
    out["chance_within1"] = (3 * L - 2) / L**2
    return out


def decoding_over_time(d, clf, sc):
    """Probe accuracy at each step, and aligned to the first wall bump."""
    N, T, Hd = d["H"].shape
    te = np.arange(N) >= N // 2
    pred = clf.predict(sc.transform(d["H"][te].reshape(-1, Hd))).reshape(-1, T)
    ok = pred == d["tpos"][te]
    by_t = ok.mean(0)
    fb = d["first_bump"][te]
    rel = np.arange(T)[None, :] - fb[:, None]
    window = np.arange(-25, 41)
    aligned = np.array([ok[rel == k].mean() if (rel == k).sum() > 20 else np.nan for k in window])
    sb = d["since_bump"][te]
    since = np.arange(0, 41)
    by_since = np.array([ok[sb == k].mean() if (sb == k).sum() > 20 else np.nan for k in since])
    return by_t, window, aligned, since, by_since


def centroids(d, t_min=30):
    X = d["H"][:, t_min:].reshape(-1, d["H"].shape[-1])
    y = d["tpos"][:, t_min:].reshape(-1)
    return np.stack([X[y == p].mean(0) for p in range(int(y.max()) + 1)]), X, y


def pca(X, k=3):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = S**2 / (S**2).sum()
    return mu, Vt[:k], var


def procrustes_align(A, B):
    """Rotate/reflect+scale A (n x k) onto B; returns transform fn."""
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(A0.T @ B0)
    R = U @ Vt
    s = S.sum() / max((A0**2).sum(), 1e-12)
    return lambda X: (X - ma) @ R * s + mb
