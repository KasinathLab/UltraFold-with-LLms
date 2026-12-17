# Frozen cross-window pairing pilot

The locked prune-and-rescue fold stays fixed. The variants can add canonical pairs only where original neural windows never covered both endpoints. Each addition requires two supported crossing stems with three contiguous pairs.

This previously inspected pilot cannot establish long-RNA generalization. The 23 newer coordinate references were kept blind. Weeks uses measured SHAPE and is reported separately.

## ArmA_RNet

| Method | Whole F1 | Verified pseudoknot F1 | False calls | Verified new pairs |
|---|---:|---:|---:|---:|
| Locked prune + rescue | 0.6878 | 0.0000 | — | — |
| Stride 256 rescue | 0.6878 | 0.0000 | — | 0 |
| Cross-window rescue | 0.6855 | 0.0000 | — | 0 |

Reference crossing pairs outside original windows: 0.

## Broader_RNet_nested

| Method | Whole F1 | Verified pseudoknot F1 | False calls | Verified new pairs |
|---|---:|---:|---:|---:|
| Locked prune + rescue | 0.3659 | — | 100.0% | — |
| Stride 256 rescue | 0.3658 | — | 100.0% | 0 |
| Cross-window rescue | 0.3636 | — | 100.0% | 0 |

Reference crossing pairs outside original windows: 0.

## Weeks_measured

| Method | Whole F1 | Verified pseudoknot F1 | False calls | Verified new pairs |
|---|---:|---:|---:|---:|
| Locked prune + rescue | 0.8445 | 0.1759 | — | — |
| Stride 256 rescue | 0.8442 | 0.1759 | — | 0 |
| Cross-window rescue | 0.8417 | 0.1402 | — | 0 |

Reference crossing pairs outside original windows: 4.

## Decision and follow-up diagnostics

Neither extension produced a newly verified crossing pair. Three of the four missed crossing pairs in the Weeks positives had free endpoints. Neither scorer put any of the four above 0.50, even before the free-endpoint filter. The frozen tile-head path ran successfully and reproduced the same-window head calculation within tolerance. Its predictions across windows did not improve scores on this pilot.

The Broader training split has 55 comparative pseudoknot-positive RNAs longer than 1,022 nt. Only 18 annotated crossing pairs fall outside the neural windows, across two family groups. That is a weak basis for training and validating a broadly generalizable cross-window scorer.

The follow-up stem filter required at least five participating pairs in both stems of every allowed crossing. On **142 additional previously inspected Broader long RNet references labeled nested**, excluding the 12 initial controls, it reduced RNA-level false calls from **142 to 59**. Whole F1 was **0.3669 versus 0.3671**. The paired 95% interval was −0.0011 to +0.0014 for whole F1 and −66.2 to −50.4 percentage points for false calls. These are comparative or probing-guided reference labels and cannot replace the still-missing well-observed 3D long negative controls.

The filter removed all verified pseudoknot recovery in the four inspected measured-SHAPE positives. Leave the existing defaults in place. Keep the filter as a long RNet specificity candidate until it can be checked against adequate independent long positives and negatives.

[Stem filter pilot](STEM_FILTER.md) · [Expanded controls](expanded_nested_controls.json) · [Per-RNA pilot bundle](replay_bundle.tar.gz)
