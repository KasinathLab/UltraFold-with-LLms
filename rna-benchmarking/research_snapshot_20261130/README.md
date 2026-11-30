# Arm A secondary structure results

November 30, 2026. Both RiNALMo conditions completed three epochs on Alpine.
The cache for all **106,436 RNAs** passed checksum verification before training.

| Split | RNAs | RNAs with annotated pseudoknots |
|---|---:|---:|
| Train | 85,148 | 6,144 |
| Validation | 10,644 | 841 |
| Test | 10,644 | 753 |

## RiNALMo

| Direct output physics | Selected epoch | Test whole structure macro-F1 | Test crossing-pair macro-F1 |
|---|---:|---:|---:|
| Added after training | 2 | 0.7900 | 0.0549 |
| Included in training loss | 0 | 0.7756 | 0.0054 |

Both conditions started with fresh LoRA, head, and SHAPE adapter weights and a
frozen RiNALMo backbone. Sequence predicted RNet 2A3 reactivity conditioned the
neural model and guided RNAstructure. Head physics was active in both runs.
At inference both routes add the clipped RNAstructure log odds to neural pair
scores and use the same greedy decoder, which allows crossing pairs.

Validation selected the checkpoint using the mean of whole structure macro-F1
on validation RNAs with and without annotated pseudoknots. Epoch 0 is the
state before the adapter updates. For the second condition it beat all three
trained epochs on this selection criterion, so the reported test score for
that condition is its starting checkpoint.

| Test length | RNAs | Output physics added afterward | Output physics in training loss |
|---|---:|---:|---:|
| ≤300 nt | 10,362 | 0.7979 | 0.7841 |
| 301–600 nt | 157 | 0.5690 | 0.5203 |
| 601–1,000 nt | 86 | 0.4119 | 0.3888 |
| 1,001–3,000 nt | 39 | 0.4185 | 0.4148 |

Crossing-pair F1 averages recovery of pairs participating in crossings over the
753 test RNAs whose references contain pseudoknots. Recovery remained low,
including zero crossing-pair F1 in the two longest test tiers.

## Scope and verification

These results describe the held-out Arm A split, which includes comparative
annotations and probing-guided structure models. Known sequence groups,
families, clans and source contexts were kept together. Family metadata is
incomplete and pretrained backbone exposure is unknown. The two routes were
run with one seed each. Wider generalization needs external evaluation.

DGRNA pilots loaded the backbone and performed updates, but the long input
replay check found a difference in an update after checkpoint restoration.
DGRNA is still at diagnostic investigation.

The [result JSON](rinalmo_results.json) records the epoch selection scores,
checkpoint SHA-256 hashes and test metrics. With authorized access to the
RiNALMo run directory, use the verifier to recompute the published test
aggregates and check checkpoint selection and hashes.

```bash
python verify_metrics.py /path/to/RiNALMo/run-directory
```
