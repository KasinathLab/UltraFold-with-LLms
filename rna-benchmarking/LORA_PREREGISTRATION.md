# SRP LoRA — pre-registration (locked before training)

**Date:** 2026-07-09 · **Purpose:** define the validation set + pass/fail criteria for a
per-family partial-unfreeze (LoRA) on SRP **before** running it, so a gain cannot be rationalized
after the fact. Justified by E0's representation ceiling (SRP: ~30% of true pairs invisible to the
frozen backbone, calibration exhausted at +0.026 headroom), **not** by a memorization all-clear
(the cross-dataset test left SRP-medium memorization *unresolved* — see `RESEARCH_hard_families.md`).

## The unbreakable rule
**Never judge the LoRA on the leaked seed-1016 benchmark or on train-homologous structures.**
Both reward memorization amplification. Judge only on the cross-provenance / novel sets below.

## Validation sets & LOCKED pre-LoRA baselines (frozen deployed system, gold-standard 3D labels)

### A. NOVEL-SRP — the target the LoRA must lift (RNA3DB, containment < 0.5)
| chain | len | tier | cont | F1 (orig head) | F1 (tiled head) |
|---|--:|--:|--:|--:|--:|
| **2xkv_B** (primary — the one genuinely-novel *large* SRP) | 96 | short | 0.27 | **0.241** | **0.435** |
| 2j28_8 | 74 | short | 0.37 | 0.769 | 0.943 |
| 2pxf_B / 2pxk_B / 2pxv_B (49-nt fragments, ~pseudoreplicated) | 49 | short | 0.49 | ~0.97 | ~0.71 |
| **group mean (n=5)** | | | | **0.784** | **0.702** |

### B. HOMOL-SRP — the memorization-amplification detector (containment ≥ 0.8)
| group | n | F1 (orig) | F1 (tiled) |
|---|--:|--:|--:|
| homologous SRP (incl. 3jaj_4 medium 206nt: tiled 0.81) | 18 | **0.526** | **0.535** |

### C. TMRNA-CANARY — generalization guard (RNA3DB, containment < 0.5, n=29)
| group | n | F1 (orig) | F1 (tiled) |
|---|--:|--:|--:|
| clean tmRNA (cont 0.0–0.42) | 29 | **0.779** | **0.776** |

## Pass / fail criteria (decided now)
- **SUCCESS** = the LoRA raises **2xkv_B** (and the NOVEL-SRP group) meaningfully above baseline,
  **AND** the TMRNA-CANARY does not drop below its baseline (0.78 orig), **AND** the lift on
  NOVEL-SRP is not smaller than the lift on HOMOL-SRP.
- **FAILURE (memorization amplification)** = HOMOL-SRP rises but **2xkv_B stays ≈ 0.24 (orig) /
  0.43 (tiled)**, or the TMRNA-CANARY degrades.
- **INCONCLUSIVE** = movement within noise (the honest default given the thin novel-SRP n).

## Honest limits of this pre-registration
1. **The novel-SRP set is thin** (n=5, effectively ~2–3 independent molecules; **2xkv_B is the
   single genuinely-novel large SRP**). This is not a limitation of method but of data: **zero
   homology-free medium-tier SRP structures exist** anywhere. The verdict a lift here supports is
   *directional*, not conclusive.
2. **Head/regime mismatch:** the novel SRP are short (their natural head is `orig`); the deployed
   0.653 is medium (`tiled` head). A *backbone* LoRA changes the embeddings both heads consume, so
   both columns are recorded and both must be watched.
3. **Complement at LoRA time:** build a **leave-cluster-out** held-out from our own ArchiveII/
   RNAStralign SRP (cluster by identity, hold out whole clusters) to add *medium-tier* SRP power
   that RNA3DB cannot provide. Same-provenance, but de-duplicated from the LoRA's training data.

## tmRNA (measured, for the record)
tmRNA's **calibration** headroom over the deployed decoder is only **+0.028** (best = family-specific
nested-DP floor 0.5 → 0.460 vs deployed 0.431). So tmRNA is **also** largely representation-limited;
bank the +0.028 (family-known) but tmRNA is a *secondary* unfreeze candidate after SRP.
