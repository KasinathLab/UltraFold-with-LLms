# SHAPE-guided physics on Weeks22

Evaluation only: the same DGRNA binary LoRA + physics ON and RiNALMo continuous
LoRA + physics ON checkpoints as the original four-method comparison.

## Scope

- All 22 original Weeks RNAs and complete reference pairs.
- EternaFold, ViennaRNA and RNAstructure, each with measured numeric SHAPE.
- Matched sequence-only physics controls for each engine. Measured SHAPE remains
  active in the neural adapters in every condition.
- Six requested model/engine combinations plus six matched controls: 264 saved
  predictions, 132 native physics matrices. No optimizer, training or selection.
- Same short/full-sequence and long 1000-nt/stride512 neural protocol, same
  structural decoder, threshold 0.5 and minimum separation 4.

`protocol.json` freezes engine settings and caveats. RNAstructure uses the
original SuperFold binary, slope 1.8, intercept -0.6 and distance 600; this
full-RNA probability prior is not the full SuperFold window/consensus pipeline.
EternaFold uses PLUS_POTENTIALS parameters in both new modes and kappa 1 with
evidence. ViennaRNA uses Deigan SHAPE with slope 1.8 and intercept -0.6.
All native engines receive numeric evidence; negative/invalid values are
missing. The original neural SHAPE vectors and validity are unchanged.

The EternaFold parameter audit found all 708 shared folding parameters
identical between the standard and PLUS_POTENTIALS files, with 16 additional
SHAPE parameters in the latter. The pilot's sequence-only EternaFold matrices
exactly reproduce the original matrices for SAM-I and ecoli 23S.

## Gate and execution

The pilot checks SAM-I and the longest RNA, ecoli 23S (2904 nt), across all
engines and both physics modes. It verifies matrix validity, confirms SHAPE
changes each matrix and evaluates both fixed models. With the original physics,
the pilot requires exact reproduction of historical TP/FP/FN and all metrics,
agreement with the original inference runner on fresh predicted pairs, and
bit-identical repeated fresh probability maps. Historical pair choices are
recorded separately rather than assumed identical.

The first pilot stopped because DGRNA ecoli23S had 11 different pair choices
despite exactly equal TP/FP/FN and F1. A diagnostic independently confirmed that
the original and new runners agree on fresh pairs and repeated fresh maps are
identical. Historical probabilities differ; their numerical cause has not been
established. The revised gate verifies score reproduction, runner equivalence
and fresh repeatability while retaining the historical difference explicitly.
SHAPE effects use fresh sequence-physics controls, not historical differences.
Original failed logs, status and source are preserved under
`source_revisions/20261010_before_baseline_gate/`.

A subsequent in-process retry also failed the exact historical metric check.
Native CPU physics generation and CUDA model evaluation were then separated
into independent workers, matching the original four-method execution design.
The isolated-worker pilot passed all four exact metric checks, fresh runner
equivalence checks and bit-identical repetition checks. The full comparison
started on 2026-10-10. The historical probability drift remains documented;
process isolation is an execution correction, not a proven explanation of its
numerical cause. The additional failed attempt is preserved in
`source_revisions/20261010_before_worker_isolation/`.

Run from the repository root:

```bash
rna-benchmarking/.venv/bin/python -u \
  rna-benchmarking/shape_guided_physics_weeks22_20261009_v1/experiment.py --pilot
rna-benchmarking/.venv/bin/python -u \
  rna-benchmarking/shape_guided_physics_weeks22_20261009_v1/experiment.py --full
```

The full run requires a successful recorded pilot. A process lock prevents
duplicate workers. Native subprocess failures stop the experiment; they are
never scored as empty predictions. Finished matrices and predictions are
reused only after identity/hash checks. Native attempts are kept separately.

Progress: `status.json`, `physics_progress.json`, `evaluation_progress.json`.
Logs: `pilot.log`, `full.log`, per-engine raw inputs and logs under `native/`.

Detached supervisor: tmux session `rna-shape-physics-20261009-v1`. It waits for
the active pilot, requires a successful gate, then launches the full run.
`supervisor_status.json` records its state. Disconnecting SSH leaves the tmux
supervisor running while the remote host remains on and awake.

Final outputs: `physics_comparison.pdf`, `COMPARISON_REPORT.md`, `comparison.tsv`,
`summary.json`, `all_per_rna.json`, `physics_manifest.json`, `verification.json`.
The verification recomputes all metrics from saved probabilities, re-decodes
all folds and checks the original source/input/checkpoint hashes.

## Evidence classification before evaluation

- Verified: original comparison verification records; exact Weeks membership;
  existing saved checkpoints; executed model and decoder source; original
  long-input window protocol; genuine native engine executables.
- Wrong historical claims: all training physics was EternaFold; the old
  independent-contact decoder was the valid-structure decoder; a full-weight
  scalar physics mixture existed in the active heads.
- Unproven: these fixed checkpoints benefit from SHAPE-guided priors; this
  change reproduces SuperFold; reported transfer is blind or independent of
  family/pretraining exposure.
- Safe to reuse: original sequences, numeric measured profiles, pair labels,
  fixed checkpoints, source snapshots, decoder and neural window protocol.

Original historical outputs, physics matrices, training inputs and weights
are preserved. Any improvement here is an inference result, not evidence of a
model trained on the new physics source.

## Primary engine documentation

- [EternaFold SHAPE evidence](https://github.com/WaymentSteeleLab/EternaFold#shape-directed-secondary-structure-prediction)
- [ViennaRNA SHAPE folding](https://viennarna.readthedocs.io/en/latest/tutorial/RNAfold.html#shape-directed-rna-folding)
- [RNAstructure partition](https://rna.urmc.rochester.edu/Text/partition.html)
- [RNAstructure probability extraction](https://rna.urmc.rochester.edu/Text/ProbabilityPlot.html)
