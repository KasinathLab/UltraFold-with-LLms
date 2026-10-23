# Physics-only input to trained heads

Completed and verified inference ablation on the original Weeks22 panel.
No training was run and no checkpoint or historical output was modified.

The only varying input to each head is the previously computed full-RNA
RNAstructure + measured-SHAPE pairing-probability matrix. Sequence embeddings
are exactly zero. No backbone, LoRA module, early SHAPE adapter or late SHAPE
adapter is constructed or run. Trained head physics projections, convolution
blocks, normalization and biases remain intact.

The independent direct-physics baseline decodes the identical matrix with the
same structural decoder and neural window-coverage mask. A whole-matrix version
also checks window effects; its pair lists match the masked version on this
panel. Existing full-neural and SuperFold results provide context.

## Outputs

- `physics_only_comparison.pdf` and `.png`: summary and length-tier table.
- `COMPARISON_REPORT.md`: scores, definitions and interpretation.
- `all_per_rna.json`: exact pair lists, scores and correct high-confidence
  physics-pair retention counts.
- `pair_comparisons.json`: exact-fold agreement and paired differences.
- `probabilities/`: all 88 newly decoded probability maps.
- `input_lock.json`, `protocol.json`, `verification.json`: source identities,
  frozen definitions and executed checks.

The verification compares the actual zero-embedding head against an independent
implementation that omits embedding projections entirely. Both agree exactly
on SAM-I and a 1000-nt window of ecoli23S for both heads. Repeated logits match
bit for bit, and zeroing BPP changes logits for each head. Every saved structure
is independently re-decoded and its metrics recomputed. Head states and original
source/checkpoint/input hashes remain unchanged.

## Interpretation

The directly decoded SHAPE-guided physics scores 0.8508 on these 22 RNAs.
Passing it through the isolated DGRNA head gives 0.7605; the RiNALMo head gives
0.0022. The original SuperFold comparison scores 0.8374.

This shows that both current heads reduce the direct-physics result in this
isolated-input condition. Their normal all-input RNAstructure+SHAPE scores are
0.7861 and 0.7612. The ablation removes inputs used during training and changes
the physics source, so it alone does not establish a coding error or predict a
freshly trained physics-only model's performance.

SuperFold uses a different native folding/consensus workflow. Even direct
physics matches only five SuperFold folds exactly, despite scoring higher on
this particular panel. Exact SuperFold equality is not a valid standalone test
of whether a neural head is implemented correctly. Existing panel exposure,
pseudoknot and long-window limitations remain.

The separate full-training experiment is deferred while this head behavior is
examined. Its already prepared data and native pilot outputs are preserved.
