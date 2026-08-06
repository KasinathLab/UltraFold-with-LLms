# Runbook — leak-free band head (Stage 0 done, training HELD)

**Status:** all non-training prep complete and verified by a dry run. **No training has been launched**
(held pending George's review). This file is the one-command-away launch recipe.

## What Stage 0 changed (all verified)

| # | change | file(s) | verified |
|---|---|---|---|
| 0a | deterministic seeding (`seed_everything`: python/numpy/torch/cuda + deterministic kernels + `CUBLAS_WORKSPACE_CONFIG`) — torch was seeded **nowhere** before, so run-to-run noise was unmeasured | `train_probe.py`, `train_probe_tiled.py` | compiles; seeds on every run |
| 0b | checkpoint norm/seed/decoder/corpus_sha stamped into `<ckpt>.pt.json`; `ProbeProvider` reads the sidecar `norm` and **auto-corrects a mismatched load** (instance vs channel heads have byte-identical keys → silent misload) | `train_probe.py`, `compare_backbones.py` | partD auto-resolved `instance→channel` on load; orig unchanged |
| 0d | persisted the per-sequence Rfam **family+clan** map (21,612 bpRNA + 6,171 ArchiveII) — previously dropped | `_audit_rfam_families.py` → `_audit_rfam_perseq_train.json` | 21,612 labeled |
| 0e | **family/clan-disjoint DEV set** — 417 seqs across 14 held-out Rfam clans, disjoint from the 7 ArchiveII clans; per-id clan-group labels for an exact disjointness assert | `build_dev_split.py` → `dev_clanheldout.json`, `bprna_id2group.json` | straddle assert passes |
| 0f | trainer selects the checkpoint on the **family-disjoint DEV** (`--dev-ids-file`) with **macro-F1** (`--select-metric macro`), decoded with the **shipped** `pairs_deployed`; removes val ids from train and asserts `train_fams ∩ val_fams = {}` | `train_probe.py` | dry run: `train_fams∩val_fams=NONE` |
| 0g | `--dry-run` flag; full split built + asserted with no training | `train_probe.py` | TRAIN 52,135 / VAL 417 / TEST↔TRAIN overlap 0 |

**Deviation from the plan:** the heavy 48,969-id re-cluster (plan Stage 0) was **skipped**. DEV is carved by Rfam
**clan** (stricter than k-mer clusters), and bpRNA was already decontaminated vs TEST+RME by `prep_bprna.py`;
the dry-run decontam step dropped only 44/52,596 near-duplicates and none of the 417 DEV ids, so TEST/DEV are
clean. If George wants cluster-level rather than clan-level DEV, re-run `cluster_ids.py` over the merged pool
first — not required for a leak-free head.

**Residual caveat:** ~6,846 bpRNA sequences never matched Rfam (no family label). They stay in TRAIN and could,
in principle, be unlabeled homologs of a DEV clan. The exact-sequence match covers 75.9% of bpRNA; closing the
rest needs the k-mer re-cluster above. Flagged, not fixed.

## The launch command (when training is authorized)

```bash
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
# fresh RANDOM-INIT band head — never warm-start from probe_dgrna*.pt (those encode the leak)
for s in 0 1 2; do
  ./.venv/bin/python train_probe.py \
    --embedder dgrna --tiers short,medium --max-len 320 \
    --split-file split_clusterdisjoint_thr0.2.json \
    --extra-train-file bprna_rfam_clean.json \
    --dev-ids-file dev_clanheldout.json --select-metric macro \
    --train-n 0 --epochs 8 --lr 1e-3 --pos-weight 30 \
    --seed $s --out probe_dgrna_leakfree_s$s.pt
done
```

- `--train-n 0` = use ALL 52,135 training sequences. `--seed {0,1,2}` = the 3-seed noise floor (report mean±sd;
  nothing below ~2σ is claimable).
- **Wall-clock:** ~47 ms/seq × 52,135 × 8 epochs ≈ **5.5 h per seed** (~16 h for 3 seeds) on the one 3090.
  For a compute-matched quick read, use `--train-n 6000 --epochs 8` (~30 min/seed).
- Drop `--dev-ids-file`/`--select-metric` and you fall back to the old in-pool val (the second leak) — the
  trainer prints a WARNING if you do.

## Honest expectation (pre-registered, from the plan)

A plain leak-free retrain is predicted at **bpRNA-new ≈ 0.45–0.47 macro-F1 — still below the ~0.64 physics
floor.** Fixing the leak makes the number *honest*, not *high*. The physics-channel stage (Stage 3) is what
targets parity; this head is its arm C and its baseline.

## Evaluate a trained head (leakage-free tiers)

```bash
# cross-family (powered): bpRNA-new
./.venv/bin/python _audit_ours_bprnanew.py --ckpt probe_dgrna_leakfree_s0.pt   # vs _audit_physics_bprnanew.json
# experimental set: RME 7 molecules
./.venv/bin/python shape_benchmark/run_bench.py --skip-ultrafold
# always report macro-F1 + the paired delta-to-physics with a bootstrap CI, per the plan's §6
```
