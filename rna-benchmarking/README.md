# RNA Secondary-Structure from Sequence — DGRNA probe engine (handoff README)

> **Read this first if you are an agent/engineer picking up this folder.** It describes what
> this project is, exactly where every resource lives, how to run each capability (with the
> real, verified commands), and the honest current state. Accuracy is prioritized over brevity.

---

## 0. TL;DR (what this is)

A **sequence-only** RNA secondary-structure predictor: a **frozen DGRNA** RNA language model
(bidirectional attention-Mamba2, ~100M params) → a **small trained probe head** (~0.85M params)
→ a **nested/greedy decoder**. It predicts base pairs **from sequence alone** — no SHAPE/DMS
chemical-probing data — which is what distinguishes it from the parent UltraFold (a
probing-*directed* physics folder).

- **Deployed pooled base-pair micro-F1 = 0.898** on a decontaminated ArchiveII+RNAStrAlign test set.
- **Effective length limit ≈ 2,048 nt** (DGRNA's trained context). Pairs spanning >2,048 nt are a
  0%-recall dead zone (a proven model/context limit, not a memory limit).
- ⚠️ **The headline 0.898 is inflated by train/test family leakage** (see §7). Honest re-evaluation
  is in progress; do not quote 0.898 as the accuracy without the caveats in §7.

---

## 1. ⚠️ CRITICAL: this folder is NOT self-contained

The ML scripts here import the **parent** UltraFold engine:

```python
# compare_backbones.py (and train_probe*.py, eval_lfo.py via benchmark_real.load_engine):
uf = B.load_engine(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py"))
```

**The runnable unit is the whole parent folder `UltraFold-with-LLms/`**, which contains both this
`rna-benchmarking/` directory and `../src/ultrafold/` (`Ultrafold.py`, `RNAtools.py`, etc.).
If you copy only `rna-benchmarking/`, every training/eval script will crash at `load_engine`.
**→ Copy the entire `UltraFold-with-LLms/` folder.**

Also required and NOT in version control (must travel with the copy or be re-fetched):
- **`.venv/`** — the Python 3.12 virtualenv (torch 2.5.1+cu121, transformers, mamba-ssm, flash-attn,
  datasets, etc.). All commands below use `.venv/bin/python`.
- **`third_party/DGRNA/`** and **`third_party/eva/`** — vendored backbone code (imported via a
  `sys.path` insert in `dgrna_backbone.py` / `eva_backbone.py`).
- **DGRNA checkpoint** at `~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt` (1.29 GB) — the
  frozen backbone weights. Not in this folder; must exist at that path (download from the DGRNA repo,
  https://github.com/TimothyChen225/DGRNA).
- **HuggingFace datasets** `multimolecule/archiveii` and `multimolecule/rnastralign` — loaded via the
  `datasets` library (cached under `~/.cache/huggingface`). Needs network on first use.

---

## 2. Environment (verified)

| Component | Value |
|---|---|
| Python | 3.12.3 (`.venv/bin/python`) |
| Torch | 2.5.1+cu121, **CUDA required** (DGRNA uses mamba-ssm triton kernels + flash-attn) |
| GPU used | NVIDIA RTX 3090, 24 GB (any CUDA GPU with ≥ ~6 GB free works for short/medium) |
| Backbone ckpt | `~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt` (1.29 GB) |
| Data | `multimolecule/archiveii` (41,124 seqs incl. rnastralign after merge) via HF `datasets` |

**DGRNA requires CUDA** — `dgrna_backbone.load_dgrna` raises on CPU. There is no CPU fold path.

---

## 3. The deployed model (architecture)

```
RNA sequence
  → frozen DGRNA embeddings            (L, 768)      dgrna_backbone.make_dgrna_embedder
  → length-routed probe head → logits  (L, L)        run_quick_benchmark.get_dgrna_head
        L ≤ 150  : probe_dgrna.pt              (InstanceNorm band head)
        L  > 150 : probe_dgrna_tiled_partD.pt  (ChannelNorm tiled long-range head)
  → sigmoid → symmetrize
  → decode: pairs_deployed             (nested-DP for L≤600, greedy above; τ=0.1, min_sep=4)
  → base pairs  (+ dot-bracket, L×L 0/1 matrix)
```

- **Deployed inference entry point in THIS folder:** `run_quick_benchmark.run_dgrna_deployed(seq, device, threshold=0.1)` → returns the symmetric L×L 0/1 contact matrix. (See `fold_demo.py` for a working example that also emits pairs + dot-bracket.)
- Per-cell **ChannelNorm** makes the tiled head's tiled inference numerically identical to a full
  forward, so long-range pairs are produced instead of dropped (this is the key long-range trick).
- A separately-packaged, importable version of this model (`from ultrafold.llm import fold`) exists in
  **PR #17** (branch `dgrna-llm-head`), NOT in this folder — see §8.

---

## 4. Repository map (this folder)

### Model / inference
| File | CLI? | Purpose |
|---|---|---|
| `dgrna_backbone.py` | lib | Load frozen DGRNA (bidirectional Mamba2), expose `make_dgrna_embedder(device) -> (embed_fn, 768)`. |
| `run_quick_benchmark.py` | lib | **Deployed inference + decoders.** `run_dgrna_deployed`, `pairs_deployed`/`pairs_nested_dp`/`pairs_greedy`, `matrix_from_pairs`, `get_dgrna_head`. |
| `benchmark_real.py` | lib+CLI | Shared metrics/decoder library (imported everywhere as `B`): `metrics`, `pairs_deployed`, `db_to_pairs`, `tier_of`, `MIN_SEP`, `load_engine`. |
| `fold_demo.py` | script | **Example:** fold 5 short real RNAs → `fold_demo_outputs.json` (sequence/pairs/dot_bracket/matrix). |

### Evaluation
| File | CLI? | Purpose |
|---|---|---|
| `benchmark_deployed.py` | CLI | **THE deployed benchmark (verified).** Length-routed heads + the deployed `pairs_deployed` decoder (nested-DP L≤600, greedy above) over the test split → per-tier / pooled / per-family / long-range span-recall. This is the script that reproduces the reported headline numbers. `--limit N` runs a smoke test on the N longest (xl) sequences. |
| `compare_backbones.py` | CLI | **Backbone-control eval harness.** `ProbeProvider` (tiled inference, loads any head via `--probe-ckpt`), per-tier + per-family + provably-unseen (decontaminated) tables. Decodes with **greedy** (`B.pairs_greedy`), so pooled numbers differ slightly from `benchmark_deployed.py`'s nested-DP. Also defines `ProbeHead`/`ChannelNorm`/`tile_logits`. |
| `eval_lfo.py` | CLI | **Leave-family-out eval** (added this session): scores an LFO head vs. the deployed head on the held-out family's test set. |
| `tiled_experiment.py` | CLI | No-retrain test of the block-tiled head; long-range recall-by-span metrics. |
| `diagnose_context.py` | CLI | Diagnoses the >2048-nt far-recall collapse (context vs. training). |
| `decontamination.py` | lib | Screen train/test overlap vs. bpRNA-1m (15-mer containment ≥ 0.8). |

### Training
| File | CLI? | Purpose |
|---|---|---|
| `train_probe_tiled.py` | CLI | Train the **tiled long-range head** (tile-native). Has `--holdout-family` (leave-family-out) and `--holdout-ids-file` (leave-cluster-out). Produced `probe_dgrna_tiled_partD.pt` and `probe_lfo_16S.pt`. |
| `train_probe.py` | CLI | Train the **short band head**. Has `--holdout-family` (added this session). Produced `probe_dgrna.pt`. |
| `train_lora.py`, `lora_dgrna.py` | CLI/lib | Partial-unfreeze (LoRA) of DGRNA for SRP — **parked** (see `README_SRP_LORA.md`); not part of the deployed model. |

### Baselines (the "field" it's compared against)
| File | Purpose |
|---|---|
| `benchmark_rnastructure.py` | RNAstructure MFE (the physics engine behind SuperFold). |
| `benchmark_eternafold.py` | EternaFold (CONTRAfold-family, learned params). |
| `rinalmo_tuned_benchmark.py`, `rinalmo_tau_ablation.py`, `rinalmo_window_sweep.py` | RiNALMo (650M RNA LM + shipped SS head), tuned. |
| `eva_backbone.py` | EVA (long-context causal RNA LM) backbone loader — a backbone control. |
| `evaluate_models.py`, `mock_dataset.py`, `scratch_train_inventory.py` | helpers (model eval glue, mock data, train-pool reconstruction). |

### Charts
`build_charts.py`, `make_charts_tables.py` — per-model + combined charts/tables from the `results_*.json`.

### Trained weights (`.pt`, ~3.3–3.9 MB each — these are the small HEADS, not the backbone)
| File | Role |
|---|---|
| **`probe_dgrna.pt`** | **DEPLOYED** short band head (L ≤ 150). |
| **`probe_dgrna_tiled_partD.pt`** | **DEPLOYED** tiled long-range head (L > 150) — the best ("Part D"). |
| `probe_dgrna_tiled.pt`, `probe_dgrna_tiled_longread.pt` | earlier tiled iterations (Part B / longread). |
| `probe_rinalmo-base.pt`, `probe_eva-1.4b.pt`, `probe_eva-437m.pt` | backbone-control probes (other frozen backbones, same head). |
| `probe_lfo_16S.pt` | **NEW** 16S leave-family-out head (trained this session; best val tiled micro-F1 = 0.7349). Not yet evaluated on 16S (see §7). |

Each `<weight>.pt.json` sidecar records that head's exact training hyperparameters.

### Docs (read these for the science)
| File | What |
|---|---|
| **`FINALIZED_BENCHMARK.md`** | **Source of truth** for all reported numbers (per-tier, pooled, per-family, long-range recall, backbone-controlled, caveats). |
| **`TODO_from_review.md`** | **The current work list** — required changes from the PR #17 review + Issue #18 (see §8). |
| `RESULTS_longrange_unlock.md` | how the tiled head unlocked long-range pairs (0% → 84%). |
| `RESEARCH_hard_families.md` | analysis of the weak mid-size families (SRP, RNaseP, tmRNA). |
| `README_SRP_LORA.md` | the LoRA partial-unfreeze experiment and why it was parked. |
| `CONTEXT_WINDOW_NOTES.md`, `LORA_PREREGISTRATION.md`, `BENCHMARK_4MODEL_tables.md`, `rna_benchmarking_lab_report.md` | supporting notes/tables. |

### Results
`results_*.json` (32+ files). Key ones that **exist here**: `results_deployed_benchmark.json`
(written by `benchmark_deployed.py`), `results_partD_fullbench.json` (Part-D full benchmark),
`results_compare_backbones*.json` (backbone control + provably-unseen), `results_decontamination.json`
(bpRNA-1m screen), `results_tiled_dgrna_part{B,C,D}.json` (long-range recall by span),
`results_context_diagnosis*.json` (>2048 collapse). `fold_demo_outputs.json` = the 5 example folds.
*(Note: the original `FINALIZED_BENCHMARK.md` §8 cites `v2_bench.py`/`results_v2_bench.json`; those
scratch files are NOT in this folder — `benchmark_deployed.py` is the portable equivalent.)*

---

## 5. How to run each capability

All commands run **from this `rna-benchmarking/` directory** with the venv Python. Set the device to
`cuda`. First run loads DGRNA (~30–60 s) and, if uncached, downloads the HF datasets.

### (a) Fold a sequence → pairs / dot-bracket / matrix  *(verified this session)*
The simplest working example is `fold_demo.py` (folds 5 short RNAs and writes `fold_demo_outputs.json`):
```bash
.venv/bin/python fold_demo.py
```
Minimal programmatic use of the deployed model on your own sequence:
```python
import run_quick_benchmark as R
dev = R.get_device()                                   # cuda
mat = R.run_dgrna_deployed("GCGGAUUUAGCUCAGUUGGG...", dev, threshold=0.1)  # L×L 0/1 matrix
pairs = [(i, j) for i in range(len(mat)) for j in range(i+1, len(mat)) if mat[i, j] == 1]
```
> Memory note: `run_dgrna_deployed` does a **full-map forward** (no tiling), so it can OOM a 24 GB GPU
> above ~2,900 nt. For long RNAs use the tiled path in `compare_backbones.ProbeProvider.contactmap`
> (tiled=True), which bounds memory to O(tile²).

### (b) Run the deployed benchmark — per-tier / pooled / per-family / span-recall  *(VERIFIED this session)*
This is "the benchmark the way it was reported" — length-routed heads + the deployed nested-DP/greedy
decoder over the standard seed-1016 20% split:
```bash
# Smoke test first (N longest/xl seqs; ~seconds; confirms the tiled path works):
.venv/bin/python benchmark_deployed.py --limit 25
# Full benchmark (all 8,224 test seqs; ~tens of minutes on one GPU):
.venv/bin/python benchmark_deployed.py
```
Writes `results_deployed_benchmark.json` and prints the per-tier / pooled / per-family / long-range
span-recall tables. Uses the shipped path exactly: `probe_dgrna.pt` (short) / `probe_dgrna_tiled_partD.pt`
(tiled, long) + `benchmark_real.pairs_deployed`. *(Smoke-tested on 15 xl seqs this session: xl F1≈0.75 on
that subset, span-recall <200/200-1000/>1000 = 0.85/0.61/0.00 — matches the documented signature.)*

### (b2) Backbone-control + provably-unseen eval  *(documented interface)*
```bash
.venv/bin/python compare_backbones.py \
  --providers probe:dgrna --probe-ckpt probe_dgrna_tiled_partD.pt \
  --tiled --norm channel --tau 0.1 --frac 0.20 --seed 1016
```
Reports FULL pooled + **PROVABLY-UNSEEN-per-family** (decontaminated) tables; swap `--providers`/`--probe-ckpt`
to compare backbones (e.g. `probe:rinalmo-base` + `probe_rinalmo-base.pt`). Writes `results_compare_backbones*.json`.
Decodes with **greedy** (not nested-DP), so its pooled number is slightly below `benchmark_deployed.py`'s.
Flags: `--providers` `--probe-ckpt` `--tiled --tile 320 --halo 8` `--norm channel|instance` `--frac` `--seed`
`--tier` `--limit`. *(Documented interface; the harness produced the existing `results_compare_backbones*.json`.)*

### (c) Train a probe head (leave-family-out)  *(train command verified this session)*
Tiled long-range head, holding out a family from TRAIN (this exact command produced `probe_lfo_16S.pt`):
```bash
.venv/bin/python train_probe_tiled.py \
  --holdout-family 16S_rRNA --tiers medium,long,xl \
  --max-embed 2048 --tiles-per-seq 8 --epochs 24 --train-n 2860 --val-n 60 \
  --out probe_lfo_16S.pt
```
Short band head (for short families like 5S/tRNA), with the same holdout flag:
```bash
.venv/bin/python train_probe.py --holdout-family 5S_rRNA --tiers short --out probe_lfo_5S.pt
.venv/bin/python train_probe.py --holdout-family tRNA   --tiers short --out probe_lfo_tRNA.pt
```
Recipe to match the DEPLOYED tiled head (`probe_dgrna_tiled_partD.pt.json`): `--epochs 24
--train-n 2860 --tiles-per-seq 8 --max-embed 2048 --tile 320 --halo 8 --pos-weight 50`. On a 3090,
~10 min/epoch → ~2.5 h for the tiled head; the short head is much faster.

### (d) Leave-family-out eval — the honest number  *(script ready; full run pending, see §7)*
```bash
.venv/bin/python eval_lfo.py \
  --family 16S_rRNA --lfo-ckpt probe_lfo_16S.pt \
  --deployed-ckpt probe_dgrna_tiled_partD.pt \
  --norm channel --tiled --tiers medium,long,xl
```
Scores the LFO head **and** the deployed head on the held-out family's test set (one embedding pass),
prints `DEPLOYED F1` vs `LFO F1` and Δ, saves `results_lfo_<family>.json`. For 5S/tRNA use
`--norm instance --tiers short` (no `--tiled`) with the short deployed head `probe_dgrna.pt`.

### (e) Baselines
```bash
.venv/bin/python benchmark_rnastructure.py     # physics (needs RNAstructure Fold on PATH + DATAPATH)
.venv/bin/python benchmark_eternafold.py       # EternaFold (needs contrafold on PATH)
.venv/bin/python rinalmo_tuned_benchmark.py    # RiNALMo tuned
```

---

## 6. Length limit (important for scope claims)

- **Effective limit ≈ 2,048 nt** = DGRNA's trained context. Within it, pairs are captured; **pairs
  spanning > ~2,048 nt are never recovered** (0% recall — a proven dead zone). Extending the embed
  window to 2,968 nt was tested and is a **no-op**.
- This is a **model/training** limit, **not** a memory limit — more/bigger GPUs do **not** raise it
  (they only add throughput and let the full-map forward run on longer sequences without OOM). All
  accuracy claims should be scoped to **≤ ~2,048 nt**.

---

## 7. ⚠️ Honesty / the number you must not misquote

The **pooled 0.898** headline is **inflated by train/test family leakage**:
- The split is **stratified by family**, so the same families are in train and test — and **only the
  probe head trains** on that split (the physics baselines never train), so a family-regular test set
  inflates *this* method specifically.
- **~80% of the pooled number is a single family, 16S rRNA** (905,562 of ~1.14M pairs; pooled F1 is
  pair-weighted).
- The **honest headline** should be the **provably-unseen subset** (n = 2,712, already computed by
  `compare_backbones.py`'s clean-per-family tables) and a **family-balanced macro-F1**, plus
  **leave-family-out** numbers.

**Current LFO state:** the 16S LFO head (`probe_lfo_16S.pt`) is **trained but not yet evaluated on
16S** (run `eval_lfo.py` per §5d to get the honest 16S number). 5S and tRNA LFO heads are not yet
trained. The full required-changes list is in **`TODO_from_review.md`** (report provably-unseen +
macro-F1, run LFO, wire/document tiling, ship scripts + weight checksums, add decoder unit tests).

Also note: `run_dgrna_deployed` uses a **full-map forward** and does **not** call the tiled path — a
paper/code mismatch flagged in review. Long/xl inference should route through the tiled
`ProbeProvider` (or the `map_tiled` added in the PR #17 module).

---

## 8. Where things stand (project state)

- **Deployed model:** frozen DGRNA + `probe_dgrna.pt` (short) / `probe_dgrna_tiled_partD.pt` (long) +
  `pairs_deployed` decoder. This folder is the research/benchmarking workbench for it.
- **PR #17** (`gsstephenson/UltraFold#17`, branch `dgrna-llm-head`, fork `Ved2006/UltraFold-with-LLms`):
  a cleanly-packaged, importable version of the model lives there as `src/ultrafold/llm/`
  (`backbone.py`/`head.py`/`decode.py`/`predict.py` + `tests/test_llm_decode.py`, 12 passing decoder
  unit tests) — **that packaged module and its tests are in the PR branch, not in this folder.** The PR
  was reviewed: engineering praised, but the leakage issue in §7 must be addressed, and the work is
  moving to a **first-author repo**.
- **Issue #18** (`gsstephenson/UltraFold#18`): the sanctioned next step — feed the model's *calibrated*
  long-range pairing map into UltraFold's probing-directed fold as a **separate soft prior channel**
  (never overwriting measured SHAPE/DMS), validated on an external DMS-MaP benchmark with a
  significance gate.
- **PR #16:** on hold (unsafe: raw attention as hard constraints + overwriting reactivity).

---

## 9. First-run checklist (for an agent)

1. Confirm you have the **whole `UltraFold-with-LLms/`** folder (this dir + `../src/ultrafold/`), the
   **`.venv/`**, **`third_party/`**, and the **DGRNA checkpoint** at the path in §1.
2. Sanity: `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"` → `True`.
3. Smoke test the deployed model: `.venv/bin/python fold_demo.py` (5 folded RNAs → `fold_demo_outputs.json`),
   then the benchmark: `.venv/bin/python benchmark_deployed.py --limit 25` (per-tier tables on xl seqs).
4. Read `FINALIZED_BENCHMARK.md` (the numbers) and `TODO_from_review.md` (the work), keeping §7 in mind.
5. For the honest headline, run the LFO eval (§5d) and the provably-unseen tables (§5b2); for the full
   deployed numbers run `benchmark_deployed.py` with no `--limit` (§5b).
