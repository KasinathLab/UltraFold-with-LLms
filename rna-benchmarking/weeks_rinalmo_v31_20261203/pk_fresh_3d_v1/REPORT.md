# Screened 3D extras — locked model comparison

Previously unscored in the checked Spyder-Fold experiments. All models used the same RNet inputs and 3D observation masks.
The four configurations were fixed before inference.

After screening, 299 of 430 source RNAs remained. Structure F1 uses the 269 RNAs with paired references, and verified pseudoknot F1 uses 109 RNAs with scored reference crossings.

| Model | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| Original | 0.6984 | 0.0484 | 8.42% |
| Prune + rescue | 0.6996 | 0.1002 | 4.74% |
| Crossing-loss | 0.6962 | 0.0504 | 6.32% |
| Consensus hybrid | 0.6989 | 0.0502 | 4.74% |

False calls count RNAs with any predicted crossing among reference-negative targets.
Group bootstrap intervals, length tiers, and T1/T2 breakdowns are in RESULTS.json.
Supervised sequence overlap was screened. Backbone and RNet pretraining exposure remains unknown.

## Decision

Prune + rescue had the highest structure and verified pseudoknot F1 and tied for the lowest false-call rate among the four locked configurations. It improved all three point estimates over the original. The consensus hybrid gave up most of the pseudoknot gain at the same false-call rate.

The paired 95% intervals for prune + rescue versus the original were −0.0002 to +0.0028 for structure F1, +0.0204 to +0.0890 for verified pseudoknot F1, and −6.49 to −1.10 percentage points for false calls. The evidence supports a pseudoknot recovery and specificity gain on this panel. The whole-structure gain is small and uncertain.

Of the 299 RNAs, 285 are short, 8 medium, and 6 long. No RNA exceeds 855 nt in this panel. The supervised screen checked exact matches, shared PDB contexts and split groups, containment, and exact forward alignment overlap against 121,331 recorded exposure sequences. This is a sequence overlap screen. Family-disjoint generalization remains unverified.

Keep the locked pruning-and-rescue decoder as the leading candidate. On the previously inspected Weeks measured-SHAPE panel it recovered more pseudoknots and increased false calls, so this result supports using it for the screened RNet setting while retaining the original as the measured-SHAPE default.

[Scores and intervals](RESULTS.json) · [Overlap screen](screen.json) · [Locked settings](locked_config.json) · [Per-RNA results](results_archive.tar.gz)
