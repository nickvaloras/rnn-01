# rnn-01 · Structure learning in recurrent networks

*Illyrian Research Institute · Cognitive Sciences*

A GRU walks randomly over a graph and, at each step, sees **(action taken, current observation)** and must predict **the next observation**. Every episode the observation symbols are randomly re-assigned to nodes, so the only thing that persists across episodes is the **structure** of the world. Loss is applied only on *revisits* (first visits are unpredictable). If the network predicts revisits well, it must have built an internal map; we then look at the geometry of that map.

| world | actions used by the walker | anchors |
|---|---|---|
| line (lengths 8–12) | left, right, stay | two walls |
| ring (8–12) | left, right, stay | none (start-relative only) |
| binary tree (depth 2–3) | left-child, right-child, parent, stay | root, leaves |
| grid (3×3 … 4×4) | left, right, up, down, stay | four walls |

All worlds share one 5-symbol action vocabulary and a 16-symbol observation vocabulary.

**Pressure** toward compact codes: hidden-state noise, an L2 activity penalty and weight decay (`none / low / med / high` presets in `rnn01/sweep.py`).

**Headline metric:** *moved-revisit accuracy*: accuracy on steps where the agent **moved** to a node it had already seen. (Staying put or bumping a wall is trivially predictable by copying the last symbol; that's ~1/3 of revisits and is reported separately.) Chance is 1/16.

## Run it

```bash
pip install -r requirements.txt
python -m rnn01.sweep configs/quick.yaml             # 2-minute smoke test
python -m rnn01.train --out runs/one --set world=line iters=10000
python -m rnn01.figures --run runs/one --out figures/one   # Phase-1 figure set + animation
```

### Overnight on Windows (one command, from the repo folder)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_overnight.ps1
```

This creates `.venv` on first use, installs dependencies, and runs `configs/overnight.yaml` (4 worlds × 3 sizes × 4 pressures × 3 seeds = 144 runs), using half the logical CPUs. It asks Windows not to sleep while it runs. **It is resumable**: re-run the same command after a crash, reboot or Ctrl-C; finished runs are skipped and partial runs continue from their last checkpoint. Logs: `runs\overnight.log`, `runs\overnight\sweep.log`; results: `runs\overnight\summary.csv` and `runs\overnight\figures\`.

Options: `-Workers 8` to set parallelism, `-Config configs\other.yaml` for another sweep.

## Analyses

* `rnn01.figures`: Phase-1 (line) figure set: learning curve, the "necklace" (PCA of hidden states), a single glowing trajectory, linear probes vs controls (untrained network; Hewitt & Liang-style permuted-label control task with an ordinal ridge probe), probe accuracy aligned to the first wall bump, generalization to unseen lengths 6 and 15, and an animation of the necklace forming over training.
* `rnn01.structures`: per-world networks: does each net redraw its own graph (RSA with graph geodesic distance), zero-shot accuracy across worlds, CKA between networks, transfer (line-pretrained vs scratch).
* `rnn01.mix`: one network trained on all four worlds: can a linear probe read *which world* it is in, and how fast?

## Layout

```
rnn01/env.py        worlds + random-walk batches (obs reshuffled per episode)
rnn01/model.py      WalkerGRU (GRUCell + hidden noise)
rnn01/train.py      resumable trainer (checkpoints, log-spaced weight snapshots)
rnn01/sweep.py      config-driven parallel sweep runner
rnn01/analysis.py   accuracy breakdowns, probes, PCA, Procrustes
rnn01/figures.py    Phase-1 figures;  structures.py / mix.py  extensions
rnn01/style.py      the dark "observatory" style
configs/            sweep configs (cloud_* were run in the cloud on 4 CPUs)
figures/            committed results
```
