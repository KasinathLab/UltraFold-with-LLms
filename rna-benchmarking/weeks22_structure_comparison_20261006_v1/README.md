# Weeks22 structure comparisons

All 22 RNAs, all four saved models, and all three input conditions. Evaluation
results are read from `four_method_input_comparison_20261006_v1`; no inference,
training, checkpoint selection, or input changes are performed.

## PDF sections

| Pages | Input |
|---|---|
| 1–22 | Sequence + measured SHAPE |
| 23–44 | Sequence only; SHAPE entirely MISSING |
| 45–66 | Sequence + predicted RNet |

Each page contains the published reference and DGRNA, RiNALMo, SuperFold, and
UltraFold predictions. DGRNA uses binary LoRA + physics ON; RiNALMo uses continuous
LoRA + physics ON. These are the same fixed checkpoints across all inputs.

Green connections are correct predicted pairs; orange connections are extra
predicted pairs. Blue arcs below the sequence strip are missed reference pairs.
Every supplied pair is retained, including pseudoknots. A nested subset is used
only to position the RNA drawing; connections outside it are dotted. Long RNAs
omit base letters; vector PDF and SVG output permit zooming.

References are redrawings of the published reference pairs used for scoring,
not copies of original paper illustrations. Previously documented overlap,
checkpoint exposure, native SHAPE preprocessing, and long-window limitations
still apply; see the original comparison report.

`weeks22_all_inputs.manifest.json` records page identities, exact pair lists,
layout scaffolds, metrics, renderer version, and source hashes.
`weeks22_all_inputs.scores.tsv` contains all 264 per-RNA scores.
`svg/` contains individual vector pages. `verification.json` records final checks.
