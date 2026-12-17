# Locked five-pair filter on long 3D positives

The RNet checkpoints, scoring masks and prune-and-rescue settings are identical. The candidate requires at least five participating base pairs in both crossing stems.

Scored **17** long pseudoknot-positive RNAs after the additional Arm A overlap screen.

| Decoder | Whole structure F1 | Verified pseudoknot F1 |
|---|---:|---:|
| Prune + rescue | 0.6040 | 0.0658 |
| Five-pair stem filter | 0.5992 | 0.0026 |

| Length | RNAs | Structure F1, baseline → filter | Verified pseudoknot F1, baseline → filter |
|---|---:|---:|---:|
| 601–1,022 nt | 1 | 0.5014 → 0.5043 | 0.0000 → 0.0000 |
| Above 1,022 nt | 16 | 0.6104 → 0.6052 | 0.0699 → 0.0028 |

Paired bootstrap 95% intervals for the change were [-0.0078, -0.0018] for structure F1 and [-0.1270, -0.0161] for verified pseudoknot F1.
Verified F1 declined on 8 RNAs and improved on 1.
This positive-only panel cannot estimate false calls on nested RNAs. Backbone and RNet pretraining exposure is unknown.

**Keep prune + rescue.** The fixed filter failed the positive-panel retention gate.
