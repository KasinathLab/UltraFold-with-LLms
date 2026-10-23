# RNA secondary-structure research — October 23, 2026

## Current experiment

A direct path now combines SHAPE-guided RNAstructure pairing probabilities with
DGRNA or RiNALMo pair scores. The existing head and early/late SHAPE adapters remain.
The question is whether the neural model can improve a strong physics baseline,
and whether physics is useful inside the head as well as directly at the output.

**Frozen evaluations are complete. Six matched full training runs are in progress.**
This is a dated publication snapshot; [run_snapshot.json](research_snapshot_20261023/run_snapshot.json)
records its verification time and actual observed progress. It is not a live dashboard.

## Frozen comparison: no retraining

All values are structural macro-F1. All neural rows in this table use the new
RNAstructure SHAPE-guided priors. The same original selected checkpoint is used
with and without bypass; the no-bypass rows are not the earlier mixed-engine baselines.

| Method | Validation1,756: RNet | Weeks22: measured SHAPE |
|---|---:|---:|
| DGRNA existing, no bypass | 0.6727 | 0.7862 |
| DGRNA existing + bypass | 0.5966 | 0.8672 |
| RiNALMo existing, no bypass | 0.8483 | 0.7612 |
| RiNALMo existing + bypass | 0.6723 | 0.8678 |
| Direct RNAstructure physics | 0.5300 | 0.8508 |
| SuperFold | 0.5230 | 0.8374 |

**Observed:** bypass improves Weeks22 performance for both existing models and
exceeds direct physics and SuperFold on this panel. The same change reduces
RNet validation performance. This does not establish a general improvement.
The difference between predicted RNet and experimental reactivity may contribute,
but this experiment does not establish the cause.

Weeks22 has already been inspected, helped motivate the design, and has documented
exact/containment training exposure. The internal validation split is not established
family/clan disjoint; foundation-model/RNet training exposure is uncertain.
These are development comparisons, not a blind benchmark or significance claim.

- [Frozen comparison PDF](research_snapshot_20261023/frozen_bypass_comparison.pdf).
- [F1, precision and recall by panel and length tier](research_snapshot_20261023/frozen_bypass_summary.tsv).
- [Per-RNA scores and differences against SuperFold/direct physics](research_snapshot_20261023/frozen_bypass_per_rna.tsv).
- [Compact per-RNA predicted pairs](research_snapshot_20261023/frozen_bypass_predictions.jsonl).
- [Export verification](research_snapshot_20261023/verification.json).

## Architecture and matched retraining

The bypass adds `logit(clamp(physics, 1e-6, 1-1e-6))` to neural logits **after the
late SHAPE adjustment and before sigmoid**. Both terms have fixed unit strength.
A separate physics-only switch returns the original cached matrix directly,
without a neural forward pass, clipping or sigmoid.

For each backbone, the matrix is:

| Version | Physics inside head | Direct bypass | Weights |
|---|---|---|---|
| Existing + bypass | ON | ON | Existing checkpoint, frozen |
| Fresh control | ON | OFF | Fresh training |
| Fresh A | OFF | ON | Fresh training |
| Fresh B | ON | ON | Fresh training |

This gives two frozen bypass evaluations and six full training runs. Existing
no-bypass checkpoints, direct physics and SuperFold are reference conditions.
DGRNA's neural SHAPE encoding stays binary; RiNALMo's stays continuous.
RNAstructure always receives numeric reactivity, including when head physics is OFF.
Its folding-energy parameters stay fixed; this experiment does not learn energies.

Fresh versions share all common initial weights; RiNALMo OFF retains the same
sequence-projection columns. The final head output weights/bias start at zero,
as do SHAPE output adapters. Training updates LoRA, heads and SHAPE adapters,
with foundation weights frozen/eval. It uses unweighted BCE, three epochs, the
original one seed per backbone, learning rates, optimizer, warmup and epoch orders.
No further regularizer is added. Frozen checkpoints retain their original training
history; the fresh control matches the new loss/initialization and physics source.

Data remain **33,356 train / 1,756 validation RNAs** with original labels.
Training/validation use official RNet 2A3; Weeks22 uses measured SHAPE after
validation-only checkpoint selection. All 234 ambiguous/MISSING profiles remain;
only native sidecars map unsupported symbols to N. Invalid/negative native evidence
is missing; wholly missing profiles use successful sequence-only partition.
All 35,112 native profiles passed verification without failed rows or artificial fallbacks.

RNAstructure6.6 uses slope1.8/intercept−0.6, 310.15K, max distance600, cutoff0.001,
and float16 cache. Decoding stays threshold0.5/minimum separation4, nested through
600 nt and greedy above. Long inputs keep 1000/512/end-anchored neural windows:
fuse within each window before sigmoid, average overlapping probabilities, retain
physics outside neural coverage. References keep pseudoknots/noncanonical pairs.

## Verification and execution

- All six real-data three-epoch pilots, checkpoint selection and interrupted-resume checks passed.
- Shared initial weights, independent head/direct flags and delayed upstream gradients passed.
- Frozen bypass OFF reproduced legacy probabilities exactly on a short RNA and
  2,904-nt ecoli23S for both backbones. Physics-only decoding matched the original matrices.
- Finite zero/one probabilities, missing SHAPE, window boundaries, overlap averaging
  and uncovered-physics retention passed.
- Saved weights, AdamW state, row cursor and all RNG states restore exactly in every
  configuration. RiNALMo pilot trajectories were bit identical. DGRNA custom GPU
  kernels show later numerical drift even without interruption; this is recorded
  separately from exact checkpoint restoration. Original failed tests are retained locally.
- The frozen publication covers **10,668 method/RNA records**; source scores were
  independently recomputed and available probability matrices hashed/redecoded.
- Full jobs run serially on the lab RTX3090 in detached tmux; atomic optimizer/RNG
  checkpoints are saved every1000 updates and each epoch. SSH loss does not stop tmux.

[Run code and instructions](physics_bypass_comparison_20261023_v1/README.md),
[approved plan](physics_bypass_comparison_20261023_v1/approved_plan.json),
[launch gate](physics_bypass_comparison_20261023_v1/launch_gate.json), and
[physics verification](physics_bypass_comparison_20261023_v1/physics_verification.json).
The combined six-run PDF and selected-model results remain pending.

## Research since the previous Git update

- [Four methods, three input conditions](four_method_input_comparison_20261006_v1/COMPARISON_REPORT.md):
  sequence only, sequence+RNet, and measured Weeks SHAPE. This includes SuperFold
  and UltraFold, common length tiers, per-RNA scores and the side-by-side PDF.
- [Reusable structure renderer](STRUCTURE_RENDERER.md) and
  [66-page Weeks22 structure comparison](weeks22_structure_comparison_20261006_v1/weeks22_all_inputs.pdf).
  Drawings retain supplied pseudoknot contacts; a nested scaffold is only for layout.
- [Pages3/4 binary/continuous comparison](weeks_pages3_4_encoding_comparison_20261007_v1/README.md).
- [EternaFold/ViennaRNA/RNAstructure with measured SHAPE](shape_guided_physics_weeks22_20261009_v1/COMPARISON_REPORT.md):
  fixed-checkpoint engine swap with matched sequence-physics controls.
- [Physics-only head ablation](physics_only_head_weeks22_20261010_v1/COMPARISON_REPORT.md):
  raw physics F1 0.8508 versus DGRNA head-only0.7605 and RiNALMo head-only0.0022.
  Removing features from heads trained with those features is an out-of-distribution
  diagnostic, not proof of a coding bug.
- The earlier two-run RNAstructure training preparation was deferred before full
  training; the six-run bypass/control experiment is the active successor.

## What this Git publication contains

Source code, static input/protocol identities, verification records, compact
scores/predictions, reports and PDFs are included. Original local run artifacts
remain unchanged. Weights, optimizer state, raw native folders, BPP/probability
matrices and cached RNet arrays remain outside Git.

A clone alone is not sufficient to rerun model inference or training. Restore
externally held datasets, epoch orders, original initializers/checkpoints,
foundation weights, RNet cache, native engines/data tables and pinned dependencies
using the input locks and source hashes. Executed scripts preserve lab-PC paths;
these need adapting on another machine. The structure renderer can read a portable
JSON manifest without model weights; saved Weeks results/panels are also included.

[Publication manifest](PUBLICATION_MANIFEST_20261023.json) hashes only files included
in this update. Original input locks also reference local artifacts intentionally
omitted from Git. The earlier [October6 update](PROJECT_UPDATE_20261006.md) is retained.
