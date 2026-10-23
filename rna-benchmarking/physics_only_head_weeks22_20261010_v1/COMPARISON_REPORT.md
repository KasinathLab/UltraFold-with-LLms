# Physics-only input to the trained heads: Weeks22

| Method | All22 | S13 | M5 | XL4 | Exact SuperFold folds |
|---|---:|---:|---:|---:|---:|
| Physics directly decoded (matched windows) | 0.8508 | 0.8807 | 0.8304 | 0.7794 | 5/22 |
| DGRNA head: physics input only | 0.7605 | 0.7948 | 0.7510 | 0.6610 | 1/22 |
| RiNALMo head: physics input only | 0.0022 | 0.0000 | 0.0043 | 0.0065 | 0/22 |
| DGRNA: all inputs active | 0.7861 | 0.8434 | 0.7349 | 0.6638 | 0/22 |
| RiNALMo: all inputs active | 0.7612 | 0.7915 | 0.7636 | 0.6598 | 1/22 |
| SuperFold | 0.8374 | 0.8650 | 0.8235 | 0.7653 | 22/22 |
| Physics directly decoded (full matrix) | 0.8508 | 0.8807 | 0.8304 | 0.7794 | 5/22 |

## Exact ablation

- RNAstructure receives measured numeric SHAPE; the previously verified physics matrices are reused unchanged.
- Sequence embeddings and both embedding projections are zero. The backbone and LoRA are never run.
- Early and late SHAPE adapters are never constructed or called. No separate SHAPE input enters the head or adjusts its logits.
- The trained physics projection, CNN, normalization and head biases remain intact. No weights, thresholds or data are fitted or changed.
- Independent manual physics-only computation agrees with each head on SAM-I and a 1000-nt window of the longest RNA; repeated logits are identical.
- Direct-physics controls use the same stored probabilities and structural decoder. The primary control also shares the neural pair-coverage mask.

## Interpretation

- Exact SuperFold agreement is not required by this architecture: SuperFold uses native folding, window-derived constraints and consensus assembly; these heads use learned transformations and the existing structure decoder.
- A loss relative to directly decoded identical physics shows the trained head degrades this isolated-input condition. It alone does not prove a code bug or failure in normal combined-input inference.
- These heads were trained with sequence features and sequence-only mixed-engine physics, not trained on physics-only SHAPE-guided inputs. This is an inference ablation outside that training distribution.
- The all-input rows reuse verified fixed-model RNAstructure+SHAPE results. No fresh RNAstructure-SHAPE model training has begun.
- Full Weeks references and pseudoknots are retained. Original short-decoder, long-window and training/exposure caveats remain.

Evidence: protocol.json, input_lock.json, all_per_rna.json, pair_comparisons.json, summary.json, probabilities/ and verification.json.
