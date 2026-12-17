# Frozen fusion and whole-stem ablations

The same checkpoint, RNet and RNAstructure inputs, observation policy, and minimum separation were used. The fusion ablation uses greedy decoding at 0.50. The stem ablation uses two nested pages, retains whole rescue stems of at least three contiguous pairs, and requires each to cross a supported retained stem.

| Configuration | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.6965 | 0.0522 | 17.41% |
| locked | 0.6981 | 0.1399 | 14.79% |
| stems | 0.6962 | 0.1200 | 8.53% |
| fusion, 0.5, 0.001 | 0.6965 | 0.2087 | 29.14% |
| fusion, 0.5, 0.01 | 0.6925 | 0.2316 | 34.88% |
| fusion, 0.75, 0.001 | 0.6996 | 0.1696 | 23.01% |
| fusion, 0.75, 0.01 | 0.6969 | 0.2045 | 27.86% |

Decision **RETAIN_PRUNE_RESCUE** against locked prune + rescue.
