# Frozen RiNALMo output physics weight

Greedy decoding at 0.50. All weights use the same epoch-3 checkpoint and inputs.

| Weight | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| 0.00 | 0.6838 | 0.2874 | 54.45% |
| 0.25 | 0.7072 | 0.2384 | 33.71% |
| 0.50 | 0.7032 | 0.1068 | 24.22% |
| 0.75 | 0.6989 | 0.0669 | 20.61% |
| 0.90 | 0.6976 | 0.0523 | 18.71% |
| 1.00 | 0.6965 | 0.0522 | 17.41% |

Calibration used 3,124 RNAs, including 217 with reference pseudoknots. False calls count reference-negative RNAs with any predicted crossing.

**Retain λ = 1.00.** No weight improved verified pseudoknot F1 while meeting both guardrails.

## Crossing-pair diagnostics

745 calibration pair instances scored at least 0.50 in the head and below 0.50 after full fusion.

| Weight | Cleared 0.50 | Decoded | Verified partner |
|---|---:|---:|---:|
| 0.00 | 745 | 468 | 417 |
| 0.25 | 434 | 252 | 219 |
| 0.50 | 147 | 57 | 47 |
| 0.75 | 35 | 12 | 9 |
| 0.90 | 4 | 1 | 1 |
| 1.00 | 0 | 0 | 0 |

Validation has no reference pseudoknots above 600 nt. Per-RNA files contain flagged pair scores, decoding outcomes, and length tiers.

## Examples at weight 0.25

- **Improvement.** RNA `seq_e9785da7a212…` went from zero verified pseudoknot pairs to all 17. Structure F1 rose from 0.9091 to 1.0000.
- **Failure.** RNA `seq_d488722b9e0c…` retained its 12 verified pairs and added nine unsupported crossing pairs. Verified pseudoknot F1 fell from 1.0000 to 0.7273.

The 0.25 weight gave the highest structure F1 on calibration and almost doubled the false-call rate. The sweep ended after calibration under the agreed rule. No confirmation or transfer panel was opened.

[Length-tier scores](length_tiers.tsv) · [Example diagnostics](examples.json) · [Per-RNA calibration archive](calibration_per_rna.tar.gz)
