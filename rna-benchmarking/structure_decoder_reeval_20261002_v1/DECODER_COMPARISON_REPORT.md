# Paired decoder reevaluation — 2026-10-02

The D5 score was not inflated by the decoder mismatch in this measured comparison. On the exact same 1,756 dev RNAs and original epoch-3 weights, fresh contact macro-F1 is 0.775423119 and structure macro-F1 is 0.866420503, an increase of 0.090997385.

The historical name was wrong: independent contact thresholding was labeled pairs_deployed. Both scores are retained here under their actual definitions. Structure decoding uses the existing benchmark_real.pairs_deployed: nested dynamic programming for L<=600, one-partner greedy matching for longer RNAs. Tau=0.5 and minimum separation=4 are retained. Both decoders consume identical fresh probabilities from each checkpoint. No training or checkpoint changes were performed.

## Matched dev results

| Condition | Historical contact F1 | Fresh contact F1 | Structure F1 | Decoder-only delta | Best structure epoch |
|---|---:|---:|---:|---:|---:|
| D1 | 0.643809 | 0.643853 | 0.716086 | +0.072233 | 3 |
| D2 | 0.609573 | 0.609353 | 0.715343 | +0.105991 | 3 |
| D3 | 0.670861 | 0.670893 | 0.788513 | +0.117620 | 3 |
| D4 | 0.609576 | 0.609392 | 0.760975 | +0.151583 | 3 |
| D5 | 0.775443 | 0.775423 | 0.866421 | +0.090997 | 3 |
| D6 | 0.765960 | 0.765865 | 0.876332 | +0.110467 | 3 |
| C1 | 0.751882 | 0.751882 | 0.816282 | +0.064399 | 3 |
| C2 | 0.735467 | 0.735467 | 0.817242 | +0.081775 | 3 |
| C3 | 0.774957 | 0.774957 | 0.862758 | +0.087801 | 3 |
| C4 | 0.770253 | 0.770253 | 0.863454 | +0.093201 | 3 |
| C5 | 0.773256 | 0.773256 | 0.862952 | +0.089695 | 3 |
| C6 | 0.763237 | 0.763237 | 0.856431 | +0.093194 | 3 |

D1/C1: no reactivity + physics; D2/C2: no reactivity, physics off; D3/C3: late reactivity + physics; D4/C4: late reactivity, physics off; D5/C5: early + late reactivity + physics; D6/C6: early + late reactivity, physics off. Dev reactivity is the historical structure-derived synthetic binary proxy. DGRNA has LoRA; RiNALMo remains frozen in these historical checkpoints.

All three epochs for all 12 conditions were evaluated, not just the old selected checkpoint. Epoch 3 remains the best structure macro-F1 epoch for every condition. This selection uses the existing dev set; it is not an independent test result.

## Physics effects under structure scoring

| Backbone / placement | Physics ON minus OFF, dev macro-F1 |
|---|---:|
| DGRNA no reactivity | +0.000742 |
| DGRNA late | +0.027538 |
| DGRNA early + late | -0.009911 |
| RiNALMo no reactivity | -0.000961 |
| RiNALMo late | -0.000696 |
| RiNALMo early + late | +0.006521 |

Physics does not uniformly improve this dev metric. D6 without physics scores 0.876332, compared with D5 at 0.866421. Small differences are descriptive single-seed observations, not significance claims.

## Previously inspected six-real diagnostic panel

These inputs retain their original measured probing and per-backbone binary encoders. No checkpoint, threshold, or encoding was selected using this panel. Panel status: LEGACY_DEVELOPMENT_DIAGNOSTIC_ALREADY_INSPECTED, n=6. These measurements are descriptive and cannot establish blind experimental generalization.

| Condition | Fresh contact F1 | Structure F1 |
|---|---:|---:|
| D1 | 0.652998 | 0.753302 |
| D2 | 0.443842 | 0.543727 |
| D3 | 0.511126 | 0.762106 |
| D4 | 0.281421 | 0.454255 |
| D5 | 0.411478 | 0.557362 |
| D6 | 0.289530 | 0.335208 |
| C1 | 0.656353 | 0.749055 |
| C2 | 0.477845 | 0.587130 |
| C3 | 0.551917 | 0.716452 |
| C4 | 0.403078 | 0.645015 |
| C5 | 0.495492 | 0.734178 |
| C6 | 0.427246 | 0.599686 |

DGRNA D3 has the highest diagnostic structure score (0.762106), narrowly above D1 (0.753302). Thus the old statement that no-reactivity + physics is best for both backbones does not hold under this decoder. RiNALMo C1 remains best in its six-way diagnostic comparison (0.749055); C5 scores 0.734178. DGRNA D5 scores 0.557362. Physics improves the diagnostic aggregate in all six ON/OFF pairs; n=6 limits interpretation.

## Verification and limits

- Independently verified 36 checkpoints, 63,216 dev per-RNA paired comparisons, and 144 diagnostic decoder rows. Membership, pair counts, metrics, structure validity and input hashes were checked. All historical best.pt state dictionaries equal the reevaluated epoch-3 state dictionaries.
- Foundation and checkpoint hashes match historical identities. Original dataset, split, cache and source-of-truth documents were preserved. Source snapshots and environment versions are included.
- Fresh RiNALMo contact scores reproduce the historical saved dev scores within serialization rounding. DGRNA contact scores differ slightly: maximum absolute dev aggregate difference 0.000220936. Diagnostic DGRNA aggregates also differ; the cause is not established. Strict historical numerical reproduction is not claimed. The decoder-only delta is measured on identical fresh probabilities, so it is distinct from those historical differences.
- This reevaluation changes output decoding, not training. It does not establish that this decoder is optimal, validate RNet inputs, test RiNALMo LoRA, or prove real-probing transfer. The dev is dominated by short RNAs and has only six long RNAs.

## Proposed documentation correction — not applied

> Historical six-way values labeled pairs_deployed were contact-threshold F1 scores. New paired checkpoint reevaluation using the actual structure decoder gives D5 dev macro-F1 0.8664 and C5 0.8630 on the same matched 1,756-RNA dev set. Physics effects depend on condition and evaluation panel. These remain internal-dev synthetic-proxy results.

Existing source-of-truth documentation requires user approval before editing under the project handoff rules. This report is a new evaluation artifact.

Primary evidence: decoder_comparison.tsv; all_epoch_summary.json; verification.json; diagnostics/per_rna.json; diagnostics/summary.json; diagnostic_verification.json; identity_manifest.json; source_and_environment.json. Full float32 logits and predicted pair lists are retained.
