# SHAPE-guided physics: fixed checkpoints, Weeks22

All neural inputs use the same measured SHAPE adapters. Only the physics input changes. No training or checkpoint selection.

| Model | Physics engine | Sequence physics | SHAPE physics | Paired change |
|---|---|---:|---:|---:|
| DGRNA | EternaFold | 0.7256 | 0.6646 | -0.0610 |
| DGRNA | ViennaRNA | 0.6988 | 0.7808 | +0.0820 |
| DGRNA | RNAstructure | 0.7247 | 0.7861 | +0.0614 |
| RiNALMo | EternaFold | 0.7022 | 0.7338 | +0.0316 |
| RiNALMo | ViennaRNA | 0.7213 | 0.7589 | +0.0376 |
| RiNALMo | RNAstructure | 0.7261 | 0.7612 | +0.0351 |

## Original measured-SHAPE comparison

| Method | Original macro-F1 |
|---|---:|
| DGRNA | 0.7266 |
| RiNALMo | 0.7022 |
| SuperFold | 0.8374 |
| UltraFold | 0.6904 |

## Interpretation

- Sequence-physics columns still include measured SHAPE in the neural adapters; they remove SHAPE only from physics generation.
- EternaFold uses PLUS_POTENTIALS in both new modes. Its 708 shared folding parameters exactly match the original standard file; 16 additional SHAPE parameters are activated with evidence. The matched controls verify the evidence effect directly.
- RNAstructure uses the original SuperFold binary and SHAPE slope/intercept/distance settings, but computes a full-RNA partition instead of the SuperFold window/consensus pipeline.
- All native engines treat negative or invalid evidence as missing. Original neural SHAPE and validity are unchanged.
- Three engines retain native energy models; RNAstructure distance600 differs from unrestricted EternaFold/ViennaRNA.
- Fixed checkpoints were trained on sequence-only mixed-engine physics. This inference experiment does not measure a model trained on SHAPE-guided physics.
- The final isolated-worker pilot reproduced historical scores, TP/FP/FN and exact pair lists for all four model/RNA checks. Initial failed attempts had historical probability/pair drift and are preserved separately; their numerical cause is not established. Fresh probabilities are repeatable and the original runner agrees with the new runner. SHAPE effects use fresh matched controls.
- Same complete references, length tiers, long neural windows and decoder as the original report. Pseudoknot and exposure limitations remain.
- No threshold, SHAPE coefficient, checkpoint or hyperparameter was selected using these results.

Evidence: protocol.json, input_lock.json, physics_manifest.json, native/, results/, all_per_rna.json and verification.json.
