# Finalized plan + forecast — leak-free head, then physics constraints

**Date:** 2026-07-23. This is the execution-ready consolidation. Order chosen by the user:
**(A) plain leak-free head first, then (B) physics constraints.** Read this after /compact to resume.

---

## 0. Where we are (DONE, validated)

**Data + splits (all leak-validated):**
- `split_60_30_10_thr0.2.json` — professor's 60/30/10, cluster-disjoint, family×length-tier stratified,
  containment-repaired. **train 24,933 / test 12,845 / val 3,738.** Includes 429 leakage-free long RNAs.
- `bprna_rfam_clean.json` — 28,458 bpRNA breadth corpus (short tier, band head).
- `long_rnas_clean.json` — 612 leakage-free long RNAs (429 nested-usable: 84 long, 345 xl), max
  nearest-neighbour containment 0.733 < 0.80. Verified sequence-novel (median NN min-containment 0.089).
- `dev_clanheldout.json` — 417-seq **family/clan-disjoint** dev set for honest checkpoint selection.

**Validation tooling (run before every training round):**
- `check_leaks.py <split>` — 4-level overlap audit (id / exact-seq / twin-group / near-dup). Currently PASS.
- `split_distribution_check.py <split>` — MISO/bioRxiv-2026.06.19.733473 method (JS divergence, permutation
  MMD at full + paper-matched power, Wasserstein). PASS at paper's power (JS 0.0006). Documented residual:
  within-family length skew (test 29% xl vs train 19%) — irreducible (giant short 5S/tRNA clusters); NOT leakage.
- `verify_split.py <split>` — 6-point sanity.

**Stage-0 hygiene (DONE):** deterministic seeding in both trainers; checkpoint norm/seed/decoder/corpus_sha
stamped + auto-resolved on load (fixes instance/channel silent-misload); trainer wired with `--split-file`,
`--extra-train-file`, `--dev-ids-file`, `--select-metric macro`, `--dry-run`.

**Honest baseline (measured, cross-family bpRNA-new n=500):** ours 0.380 vs RNAstructure 0.606 / EternaFold 0.636.
Physics ViennaRNA+MEA ≈ 0.645. 3-way oracle ceiling 0.699. The 0.898 was family-leakage — retracted.

---

## 1. ONE remaining wiring step before training (non-training, ~10 lines)

The split references 429 long-RNA ids, but the trainers only load archiveii/rnastralign/bprna. Add
`long_rnas_clean.json` to the row-loading in **`train_probe.py`** AND **`train_probe_tiled.py`** so those
ids resolve (nested-only; family = "long_"+id-prefix; ss = secondary_structure). Long RNAs are long/xl tier,
so they feed the TILED head, not the band head. Then re-run `check_leaks.py` once to confirm still clean.

---

## 2. The plan — execution order

### STAGE A — Plain leak-free head (the user's step 1). ~6 GPU-h (3 seeds).
Fresh RANDOM-INIT heads (never warm-start probe_dgrna*.pt — they encode the leak). Checkpoint selection on
the **family-disjoint dev set** with **macro-F1** (NOT the within-family 60/30/10 val — that would reopen the
second leak).

Band head (short/medium):
```
for s in 0 1 2; do ./.venv/bin/python train_probe.py \
  --embedder dgrna --tiers short,medium --max-len 320 \
  --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
  --dev-ids-file dev_clanheldout.json --select-metric macro \
  --train-n 0 --epochs 8 --seed $s --out probe_dgrna_leakfree_band_s$s.pt; done
```
Tiled head (medium/long/xl — this is where the 429 long RNAs matter):
```
for s in 0 1 2; do ./.venv/bin/python train_probe_tiled.py \
  --embedder dgrna --tiers medium,long,xl \
  --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
  --dev-ids-file dev_clanheldout.json --select-metric macro \
  --seed $s --out probe_dgrna_leakfree_tiled_s$s.pt; done
```
(train_probe_tiled.py may need the same `--dev-ids-file`/`--select-metric` wiring as train_probe.py — check;
if absent, add the identical hook. Also add long-RNA loading per §1.)

**Evaluate (always report cross-family + physics column + tier breakdown):**
```
./.venv/bin/python _audit_ours_bprnanew.py --ckpt <band_or_routed>   # cross-family headline vs physics
./.venv/bin/python shape_benchmark/run_bench.py --skip-ultrafold     # RME 7-molecule panel
./.venv/bin/python split_distribution_check.py split_60_30_10_thr0.2.json  # confirm no regression
```
Deliverable of Stage A: an HONEST head + a measured seed noise floor σ_seed. Nothing below 2σ is claimable.

### STAGE B — Physics decode (the user's "physics constraints", part 1). NO TRAINING. <1 h.
Replace our contact-map decode with MEA over a ViennaRNA McCaskill partition function (`physics_features.py`
exists; ViennaRNA 2.7.2 installed). Report ViennaRNA+MEA and, as an ablation-with-CI, the 3-engine ensemble.
This is the biggest single number-mover and it belongs to physics — say so.

### STAGE C — Physics-as-input channel (physics constraints, part 2). The scientific core. ~13–27 GPU-h.
Feed BPP + canonical/GU masks + distance channel into the pair featurizer; head predicts a zero-init residual.
**Run the 35-min falsifier FIRST** (arm D = LM+physics vs arm A = physics-only, embeddings zeroed, 3 seeds):
if `mean(D − A) ≤ max(0.01, 3σ_seed)` with CI covering 0 → STOP, ship physics-decode + a confidence router.
If it passes, run the full 8-arm attribution matrix (E/A/B/C/D + D-zero/D-embshuf/D-physshuf).

---

## 3. Pre-registered forecast (honest, calibrated LOW on purpose)

**Cross-family = bpRNA-new macro-F1 (the honest headline). Physics floor = 0.636 (EternaFold) / 0.645 (ViennaRNA+MEA).**

| step | cross-family (bpRNA-new) | within-family (60/30/10 test) | 16S-LFO | note |
|---|---|---|---|---|
| current leaky head | 0.380 (honest) | 0.898 (FAKE — retracted) | 0.261 | leakage headline |
| **A: plain leak-free head** | **0.45–0.47** | **0.65–0.80** (label within-family) | ~0.42 | honest, still below physics |
| **B: physics decode** | **~0.66** | — | ~0.43 | all physics, zero training |
| **C: physics channel (arm D)** | **0.64–0.67 (parity)** | — | ~0.42 | LM-attributable Δ ≈ **+0.005 [−0.005,+0.02]** |
| hard ceiling (3-way oracle) | 0.699 | — | — | nothing beats this |

**End state:** ~0.66 cross-family = **parity with thermodynamics**, reached mostly by physics, LM contribution
measurably ~0. Plus a defensible within-family number (~0.70–0.80) reported *beside* it and labelled as such.
**0.89 cross-family is NOT reachable and does not exist in the literature for any method.** The publishable
claim is: *"first frozen RNA-LM head at parity with thermodynamics cross-family, with a pre-registered ablation
proving the LM is not merely copying the physics prior"* — and a rigorous null is an acceptable, expected result.

**Long-tier:** the 429 new long RNAs are small vs the ~2,932 the tiled head had; expect a modest long/xl-tier
improvement, not a step change. The frozen backbone (ctx ~2048) is the deeper ceiling.

---

## 4. Non-negotiable discipline (so we don't re-inflate)

- Every reported number carries: its **tier label** (cross-family vs within-family), a **physics column** on the
  identical sequences, and a **paired Δ-to-physics with a bootstrap CI** — never two independent means.
- Checkpoint selection ONLY on the family/clan-disjoint dev set. Never on the within-family 60/30/10 val.
- Re-run `check_leaks.py` + `split_distribution_check.py` after ANY data change, before training.
- Fresh random init; never warm-start the leaky checkpoints.
- Report ≥3 seeds as mean±sd; nothing below 2σ_seed is a result.
- If Stage C's falsifier is null, publish the null — do not spin it.

---

## 5. Open decisions (confirm before/at execution)

1. **George gate.** User previously held training until George is briefed. "Proceed" is taken as authorization;
   confirm George is briefed before launching Stage A, or say hold.
2. **Which val for the professor's 60/30/10?** Plan uses the *family-disjoint dev set* for checkpoint selection
   (honest) and treats the 60/30/10 val as an additional within-family eval tier. Confirm this matches the
   professor's intent, or he may want the 60/30/10 val used directly (within-family, weaker).
3. **Next long-RNA round:** prioritize NON-rRNA / novel Rfam clans (current 429 are rRNA/RFAM-heavy) to add
   family breadth rather than more rRNA.
