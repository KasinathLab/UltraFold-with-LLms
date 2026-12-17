# Frozen RiNALMo consensus experiment

The default fold is full-physics RiNALMo. Candidate additions come from the locked pruning-and-rescue run and require exact support within both crossing stems from the crossing-loss checkpoint. The two pruning policies remove either all pairs flagged by the original pruning rule or only its pairs absent from the trained checkpoint. No labels are used in prediction.

## Calibration

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.6965 | 0.0522 | 17.41% |
| prune_rescue | 0.6981 | 0.1399 | 14.79% |
| crossing_loss | 0.6989 | 0.0811 | 7.67% |
| agreement_1_trained_pairs_per_stem | 0.6971 | 0.0733 | 14.24% |
| agreement_2_trained_pairs_per_stem | 0.6970 | 0.0733 | 14.21% |
| prune_1_trained_pairs_per_stem | 0.6971 | 0.0736 | 12.97% |
| prune_2_trained_pairs_per_stem | 0.6971 | 0.0736 | 12.93% |

## Confirmation

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.6881 | 0.0629 | 18.84% |
| prune_rescue | 0.6892 | 0.1029 | 16.34% |
| crossing_loss | 0.6894 | 0.0967 | 5.88% |
| prune_1_trained_pairs_per_stem | 0.6886 | 0.0713 | 14.34% |

Locked candidate **prune_1_trained_pairs_per_stem**. Verified pseudoknot F1 paired 95% interval [-0.0094, +0.0294].

### T1

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.5786 | 0.1010 | 8.17% |
| prune_rescue | 0.5757 | 0.1037 | 3.85% |
| crossing_loss | 0.5768 | 0.0902 | 6.73% |
| prune_1_trained_pairs_per_stem | 0.5751 | 0.1019 | 3.85% |

### T2

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.6861 | 0.0000 | 0.00% |
| prune_rescue | 0.6861 | 0.0000 | 0.00% |
| crossing_loss | 0.6848 | 0.0000 | 0.00% |
| prune_1_trained_pairs_per_stem | 0.6861 | 0.0000 | 0.00% |

### Weeks21_measured

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.9077 | 0.1960 | 9.09% |
| prune_rescue | 0.9022 | 0.3416 | 18.18% |
| crossing_loss | 0.9053 | 0.1960 | 0.00% |
| prune_1_trained_pairs_per_stem | 0.9036 | 0.1803 | 0.00% |

Transfer panels were previously inspected. T1/T2 structure F1 uses paired, scored references.
