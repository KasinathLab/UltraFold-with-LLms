# Asymmetric fusion in the rescue pass

Both variants retain full-physics page-1 or baseline scores. The rescue pass uses a 0.75 negative physics weight and a 0.001 floor, with three contiguous pairs required. Only the second pass receives asymmetric scores.

| Configuration | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| original | 0.6965 | 0.0522 | 17.41% |
| locked | 0.6981 | 0.1399 | 14.79% |
| combined_pages | 0.6961 | 0.0789 | 5.47% |
| combined_rescue | 0.6978 | 0.0946 | 13.14% |

Decision **RETAIN_PRUNE_RESCUE** against locked prune + rescue.
