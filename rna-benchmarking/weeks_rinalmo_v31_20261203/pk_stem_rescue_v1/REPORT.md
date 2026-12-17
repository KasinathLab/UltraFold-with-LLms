# Frozen RiNALMo stem-supported pseudoknot rescue

The baseline is greedy 0.50 decoding with output physics weight 1.00. A second pass uses the lower-weight greedy predictions and adds only pairs with free endpoints. Both crossing stems must meet the minimum contiguous stack length. All baseline pairs are retained.

Calibration used 3,124 RNAs, including 217 reference pseudoknot RNAs. False calls are the fraction of reference-negative RNAs with any predicted crossing.

| Lower physics weight | Pairs per stem | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline 1.00 | — | 0.6965 | 0.0522 | 17.41% |
| 0.25 | 2 | 0.6971 | 0.1684 | 22.19% |
| 0.25 | 3 | 0.6976 | 0.1395 | 19.30% |
| 0.50 | 2 | 0.6971 | 0.0819 | 18.58% |
| 0.50 | 3 | 0.6970 | 0.0699 | 17.96% |
| 0.75 | 2 | 0.6965 | 0.0548 | 17.82% |
| 0.75 | 3 | 0.6965 | 0.0522 | 17.58% |

**Retain the baseline.** No rescue passed all three calibration criteria. Confirmation and transfer panels remained closed.

The diagnostic configuration used weight 0.25 and 2 pairs per stem. Of 745 baseline flagged pair instances, it added 135 and recovered 124 with a correct crossing partner.

Requiring three pairs per stem at weight 0.25 still recovered 102 flagged pairs with correct crossing partners, and introduced crossings on 55 of 2,907 reference-negative RNAs that the baseline had called correctly.

## Examples at weight 0.25 with two pairs per stem

- **Recovery.** RNA `seq_e9785da7a212…` went from zero verified pseudoknot pairs to all 17.
- **False additions.** RNA `seq_d488722b9e0c…` kept all 12 correct pseudoknot pairs and added nine unsupported crossing pairs. Verified pseudoknot F1 fell from 1.000 to 0.727.

[Length tiers](calibration_tiers.json) · [Examples and added pairs](calibration_examples.json) · [Per-RNA calibration archive](calibration_per_rna.tar.gz)
