"""Config-driven, resumable sweep runner for unattended (overnight) runs.

    python -m rnn01.sweep configs/overnight.yaml

- Expands `grid` (cartesian product) over `base`, one run directory per combination.
- Runs `workers` trainings in parallel (one CPU thread each).
- Re-launching the same command skips finished runs and resumes partial ones from their last checkpoint.
- Everything is logged to <out>/sweep.log; per-run metrics in <out>/<run>/metrics.jsonl.
- When all runs finish, it writes <out>/summary.csv and sweep figures to <out>/figures/.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from .train import Config, train


# named pressure levels: (hidden noise sigma, activity L2, weight decay)
PRESSURE = {
    "none": dict(sigma=0.0, l2_act=0.0, weight_decay=0.0),
    "low": dict(sigma=0.02, l2_act=3e-4, weight_decay=3e-5),
    "med": dict(sigma=0.05, l2_act=1e-3, weight_decay=1e-4),
    "high": dict(sigma=0.12, l2_act=5e-3, weight_decay=3e-4),
}


def expand(spec):
    base, grid = spec.get("base", {}), spec.get("grid", {})
    keys = list(grid)
    runs = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        d = dict(base); d.update(zip(keys, vals))
        if "pressure" in d:
            d.update(PRESSURE[d["pressure"]])
        if "sizes_by_world" in d:
            d["sizes"] = d.pop("sizes_by_world")[d["world"]]
        d["name"] = "_".join(f"{k}{v}" for k, v in zip(keys, vals)) or "run"
        for k, v in list(d.items()):
            if isinstance(v, str) and "{" in v:
                d[k] = v.format(**d)
        runs.append(d)
    return runs


def _worker(d, out):
    log_path = Path(out) / "sweep.log"
    def log(msg):
        with open(log_path, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")
    try:
        train(Config.from_dict(d), Path(out) / d["name"], log=log)
        try:
            summarize_run(Path(out) / d["name"])   # analysis runs in the worker too, so it is parallel
        except Exception:
            log(f"[{d['name']}] summary failed (training is fine)\n" + traceback.format_exc())
        return d["name"], "ok"
    except Exception:
        log(f"[{d['name']}] FAILED\n" + traceback.format_exc())
        return d["name"], "failed"


def summarize_run(rd: Path):
    from . import analysis as A
    from .figures import load, specs_of, untrained
    sj = rd / "summary.json"
    if (rd / "DONE").exists() and not sj.exists():
        m, cfg = load(rd)
        acc = A.accuracy_breakdown(A.collect(m, specs_of(cfg), 400, seed=9))
        pr, gen = {}, {}
        if cfg.get("world", "line") == "line":
            dd = A.collect(m, [("line", 10)], 400, seed=3); du = A.collect(untrained(cfg), [("line", 10)], 400, seed=3)
            pr = A.probe_suite(dd, du, n_shuffles=10); pr.pop("_clf"); pr.pop("_scaler")
            gen = {f"gen_L{L}": A.accuracy_breakdown(A.collect(m, [("line", L)], 300, seed=11))["moved_revisit_acc"] for L in (6, 15)}
        sj.write_text(json.dumps({k: float(v) for k, v in {**acc, **pr, **gen}.items()}, indent=2))
    return sj


def summarize(out: Path, runs):
    rows = []
    for d in runs:
        rd = out / d["name"]
        if not (rd / "DONE").exists():
            continue
        try:
            sj = summarize_run(rd)
        except Exception:
            print(f"summary failed for {d['name']}:\n{traceback.format_exc()}")
            continue
        rows.append({**{k: d.get(k) for k in ("name", "world", "seed", "hidden", "pressure", "sigma", "l2_act", "weight_decay")},
                     **json.loads(sj.read_text())})
    if rows:
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def keep_awake():
    """On Windows, ask the OS not to sleep while this process runs (released automatically on exit)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    spec = yaml.safe_load(open(a.config))
    out = Path(spec.get("out", "runs/sweep")); out.mkdir(parents=True, exist_ok=True)
    runs = expand(spec)
    todo = [d for d in runs if not (out / d["name"] / "DONE").exists()]
    workers = a.workers or spec.get("workers") or max(1, (os.cpu_count() or 2) // 2)
    print(f"{len(runs)} runs in sweep, {len(todo)} to do, {workers} workers -> {out}")
    if a.dry:
        for d in todo: print("  ", d["name"])
        return
    keep_awake()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, d, str(out)) for d in todo]
        for i, f in enumerate(as_completed(futs), 1):
            name, status = f.result()
            print(f"[{i}/{len(todo)}] {name}: {status}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    print("summarizing...")
    rows = summarize(out, runs)
    if rows:
        from .sweep_figures import sweep_figures
        sweep_figures(out, rows, spec)
    print(f"done in {(time.time()-t0)/3600:.2f} h. Results: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
