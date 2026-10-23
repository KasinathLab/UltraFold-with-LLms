# Direct physics bypass: frozen evaluation and matched retraining

## Cases

For each of DGRNA (binary SHAPE) and RiNALMo (continuous SHAPE):

| Case | Head physics | Direct bypass | Weights |
|---|---|---|---|
| Frozen | ON | OFF | Existing selected checkpoint |
| Frozen + bypass | ON | ON | Same checkpoint, unchanged |
| Fresh control | ON | OFF | Fresh training |
| Fresh A | OFF | ON | Fresh training |
| Fresh B | ON | ON | Fresh training |

Directly decoded RNAstructure and existing SuperFold results are references.
RNAstructure's energy parameters are fixed. This experiment does not learn folding energies.

## Wiring

Sequence → backbone + LoRA + early SHAPE → head → late SHAPE → neural logits.
An independent head flag controls whether BPP enters the head.
The bypass adds log(clamp(BPP)) − log(1 − clamp(BPP)) to neural logits, then sigmoid.
Clipping uses 1e-6; both contributions have fixed unit strength.
A separate physics-only switch returns the original BPP without running the neural branch.
For long RNAs, fuse before sigmoid per existing 1000/512 window, average overlapping
probabilities, and keep raw BPP outside neural coverage.

Fresh heads share the original physics-ON initializer, with the final output weights and
bias set to zero. SHAPE output adapters remain zero. OFF heads reuse the same sequence
projection columns. LoRA starts from the original initializer/seed, not selected checkpoints.

## Training and data

- Audited 33,356 train / 1,756 validation; labels and membership unchanged.
- Three epochs, original epoch orders, original family seeds and AdamW/LRs/warmup.
- Unweighted BCE; LoRA, head and SHAPE adapters train; foundation weights stay frozen/eval.
- Official RNet column-0 2A3 feeds neural SHAPE and native RNAstructure partition.
- Preserve all 234 wholly missing profiles and original sequences/references.
- Only native sidecars map noncanonical unknown symbols to N. Negative native evidence is missing.
- Native missing profiles use sequence-only partition, never a failed-run zero fallback.
- RNAstructure 6.6: maxdistance600, 310.15 K, SHAPE slope1.8/intercept−0.6, cutoff0.001, float16 cache.
- Select best validation structural macro-F1; post-selection Weeks22 uses measured SHAPE.
- Decoder tau0.5/minsep4; nested ≤600 nt, greedy above.

## Safety gates and restart

All six configurations must pass real-RNA three-epoch pilots, selection and exact restoration of saved
weights, AdamW state and RNG after interruption before production training.
Pilot RNAs include the longest training RNA, missing/ambiguous profiles and a zero-pair target.
Numerical, missing-SHAPE, window-boundary and delayed-gradient checks are mandatory.
The first update trains the zero output layer; upstream neural gradients appear on later updates.

Deterministic cuDNN selection and a fixed cuBLAS workspace are enabled for resume reproducibility.
Strict PyTorch-wide determinism is unsupported by the installed Mamba CUDA cumsum kernel; the
checkpoint-restoration check remains bit exact. Subsequent training trajectories may differ
numerically because the installed custom GPU kernels are not deterministic; those differences
are recorded separately from resume correctness. One independent DGRNA repeat measures that drift.
The initial failed nondeterministic pilot is archived in verification/attempt_1_gpu_nondeterminism.
The source/input lock is immutable after successful gates; full physics manifest SHA additionally binds production checkpoints.
Atomic optimizer/RNG checkpoints are saved every 1000 updates and each epoch, with previous-checkpoint fallback.
The supervisor retries failures at most three times and never skips a failed condition.
Restart the same launch command to continue from verified cache, checkpoints and per-RNA outputs.

Run from repository root using `rna-benchmarking/.venv/bin/python`:

```
rna-benchmarking/.venv/bin/python rna-benchmarking/physics_bypass_comparison_20261023_v1/launch.py
rna-benchmarking/.venv/bin/python rna-benchmarking/physics_bypass_comparison_20261023_v1/status.py
tmux attach -t rna-physics-bypass-20261023-v1
```

Detach tmux with Ctrl-B, D. SSH/app disconnection does not terminate the tmux session.

## Outputs

- `comparison.pdf`, `comparison.tsv`, `comparison.json`: overall and nonempty length tiers.
- `per_rna_differences.tsv`: F1/precision/recall and F1 differences vs SuperFold/direct physics.
- `per_rna_predictions.json`, `evaluation/`: predictions and probability arrays with provenance.
- `launch_gate.json`, `verification/`, `evaluation_verification.json`: verification evidence.
- `pipeline_status.json`, `status.json`, per-condition `progress.json`: live progress.

The validation split is internal, not established clan/family disjoint. Weeks22 is a previously
inspected public panel with exact/containment training exposure. References retain pseudoknots;
the short nested decoder cannot recover crossing pairs. Native partition + shared decoding is
not the complete SuperFold window/consensus workflow. Baseline recovery does not guarantee
improvement when learned corrections are enabled.
