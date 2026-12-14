# rnn-01 · Structure learning in recurrent networks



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

## First results (cloud, 4 CPUs, one night)

All numbers are *moved-revisit accuracy* (chance 6%) unless stated; seed 0, 64 units, "med" pressure, 10k steps.

* **Line:** 89%. Hidden states form an ordered 1-D "necklace" (PC1 = 90% of node-mean variance; ordinal probe R² 0.81 vs 0.14 on the permuted-label control; untrained net 0.36). Generalizes to unseen lengths 6 and 15 (91%, 88%). Absolute position is anchored at wall contact and blurs with distance from the wall (probe 95% → ~25%) while revisit accuracy barely moves (88% → 85%): memory runs on *relative* position. → `figures/phase1_line/`
* **Pressure** is *not* what makes the necklace: it appears with no pressure (91%); high pressure costs accuracy (78%) and folds the necklace.
* **Four worlds:** ring 86%, tree 75%, grid 42% (still learning). Each network redraws its graph (RSA ρ: line 0.85, ring 0.80, grid 0.95), except the tree network, which folds the tree onto its **depth** axis (ρ vs depth difference 0.94; depth decodable at 99%, node at 29%). → `figures/structures/`
* **Line ≈ ring, tree apart** (the starting hypothesis): the line net walks a ring zero-shot at 83% and the ring net walks a line at 80%; the tree net is at 4–5% on both. Fine-tuning from the line gives ring a huge head start, grid a running start, tree almost nothing.
* **One network, four worlds** (128 units, 15k steps): line 95%, ring 93%, tree 77%, grid 54%. A linear probe identifies tree and grid within ~10 steps; line and ring remain confusable and share one region of state space. (Bigger net and budget than the specialists, so not a like-for-like comparison.) → `figures/mix/`

## Four-environment paradigm (line → line → line → line-that-is-a-ring)

`rnn01/paradigm/` models a human relational-learning design: Env 1 (9 items, every pair taught), Env 2 and Env 3 (sparse lines: only adjacent pairs taught, the rest inferred), Env 4 (9 items taught as a line; Phase 2 reveals the two ends are neighbours). Tests are one-pass Hamiltonian routes over untaught pairs, curated by exhaustive search to spread inferential distance (and, for Env 4, to include pairs whose distance changes on the ring). → `figures/paradigm/`

* **Explicit two-system model** (`arbitration.py`): memory (chain stored pairs; RT rises with distance) vs map (pay a build cost that shrinks with a carried-over line schema; RT falls with distance). Cost arbitration predicts a memory→map switch near n≈7 for a naive participant; a large Env 3, not a small Env 2, builds the schema; a 5-item test spans distances 2–4 only and classifies strategy at ~80% vs ≥90% for n≥7. At the ring reveal, wrapped pairs get *faster* for chainers and *slower* for map users who rebuild a ring. (p1–p4)
* **Simulated participants** (`participants.py`, `experiments.py`): one small recurrent network per person (fresh item embeddings per environment, shared slow core), learning trial by trial from feedback on direction judgements; 192 networks per design. All show a symbolic distance effect (map-like). A small Env 2 is neutral; a large intervening line *lowers* Env 4 near-pair accuracy and makes the Phase-2 revision destructive (unwrapped pairs kept: 94% after Env 1→4, 71% after Env 3 = 12, 55% at n = 15). Revision is partial (~35% of wrapped pairs after 30 blocks), spreads outward from the new link, and lives in the read-out: item codes stay a line. Fast item binding trades inference for memorisation. (r1–r4)
* An in-context meta-learning variant (`task.py`, `net.py`, `train.py`, `rnn_eval.py`) is included but did not leave chance in 2.5k steps; not used for results.

```bash
python -m rnn01.paradigm.arb_figures --out figures/paradigm
python -m rnn01.paradigm.experiments --out runs/participants      # ~2 min on 4 cores
python -m rnn01.paradigm.net_figures --res runs/participants/results.pkl --out figures/paradigm
```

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
