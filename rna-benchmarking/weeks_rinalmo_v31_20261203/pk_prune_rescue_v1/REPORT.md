# Isolated-crossing pruning with RiNALMo frozen

Remove an isolated crossing pair if its full-physics confidence is below the pruning cutoff and it crosses a higher-ranked retained pair. The optional rescue uses a 0.25 output physics weight and requires three contiguous pairs in both crossing stems. The baseline is the original full-physics greedy fold. Calibration used 3,124 RNAs.

| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline | — | 0.6965 | 0.0522 | 17.41% |
| Prune only | 0.60 | 0.6966 | 0.0522 | 15.79% |
| Prune only | 0.70 | 0.6967 | 0.0522 | 14.72% |
| Prune only | 0.80 | 0.6968 | 0.0522 | 13.66% |
| Prune only | 0.90 | 0.6969 | 0.0524 | 12.32% |
| Prune + stem rescue | 0.60 | 0.6977 | 0.1395 | 17.96% |
| Prune + stem rescue | 0.70 | 0.6978 | 0.1397 | 17.03% |
| Prune + stem rescue | 0.80 | 0.6980 | 0.1398 | 16.03% |
| Prune + stem rescue | 0.90 | 0.6981 | 0.1399 | 14.79% |

Locked configuration [0.25, 3, 0.9] for confirmation.

## Confirmation

| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline | — | 0.6881 | 0.0629 | 18.84% |
| Prune + stem rescue | 0.90 | 0.6892 | 0.1029 | 16.34% |

Decision **PASS**. Group bootstrap intervals are in confirmation.json.

## Frozen transfer

### T1

| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline | — | 0.5786 | 0.1010 | 8.17% |
| Prune + stem rescue | 0.90 | 0.5757 | 0.1037 | 3.85% |

### T2

| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline | — | 0.6861 | 0.0000 | 0.00% |
| Prune + stem rescue | 0.90 | 0.6861 | 0.0000 | 0.00% |

### Weeks21_measured

| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|---:|
| Baseline | — | 0.9077 | 0.1960 | 9.09% |
| Prune + stem rescue | 0.90 | 0.9022 | 0.3416 | 18.18% |

Transfer panels were previously inspected. T1/T2 structure F1 uses scored paired RNAs.

The paired 95% intervals on confirmation were +0.0004 to +0.0018 for structure F1, +0.0118 to +0.0723 for verified pseudoknot F1, and −3.61 to −1.47 percentage points for false calls. All three moved in the desired direction on confirmation. The T1 structure decline and the Weeks false-call increase mean the all-three improvement did not transfer to either panel. Keep the frozen baseline as the default.

The matched measured-SHAPE SuperFold reference scored 0.8241 structure F1 on Weeks21. The pruning and rescue variant scored 0.9022 on the same previously inspected panel.

[Per-RNA results](per_rna_results.tar.gz) · [Confirmation intervals and examples](confirmation.json)
