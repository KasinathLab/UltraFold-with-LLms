# Spyder-Fold research handoff for Antigravity

**Repo** [KasinathLab/UltraFold-with-LLms](https://github.com/KasinathLab/UltraFold-with-LLms) · **Branch** `feature/shape-global-assembly`

Continue Vedanth Murari’s CU Boulder RNA secondary-structure project. Improve exact pseudoknot recovery and overall base-pair F1 while reducing false crossings. Compare against full-physics RiNALMo, direct RNAstructure, and SuperFold where inputs match.

## Pipeline and data

- RiNALMo and DGRNA are frozen sequence backbones with trained LoRA, a pair head, and early/late SHAPE adapters. RNet supplies predicted reactivities when measured SHAPE is unavailable. RNAstructure consumes the reactivities and produces pairing probabilities. The default feeds physics into the head and adds `logit(clip(p_physics, 1e-6, 1-1e-6))` to the head logits before sigmoid. For long RNAs the pipeline fuses inside each window, averages overlapping probabilities, and retains physics outside neural coverage.
- The **Broader + Predicted Structures** release has 112,833 training and 5,942 validation RNAs. Four fresh runs finished. Both models did best on headline T1 when output physics was attached after training. The frozen baseline for the current comparison is **Broader RiNALMo, output physics added after training, epoch 3**, with greedy crossing decoding at 0.50 and minimum pair separation 4. The **Strict** release has 60,726 usable training RNAs and is a useful fixed comparator. An older Arm A split had roughly 15% train-neighbor overlap in validation/test.
- Train and calibrate with RNet as appropriate. Keep measured SHAPE separate. For masked 3D references, remove unobserved endpoints before decoding. Verified pseudoknot F1 credits a pair only when its exact crossing partner is also correct. False-call rate is the fraction of reference-negative RNAs with any predicted crossing.

## Best result so far

Four settings were locked before inference on **299 newly scored 3D extras** after an overlap screen against 121,331 recorded exposure sequences. The screen checked exact matches, containment, shared PDB/split groups, and forward 80% identity with 80% bilateral coverage. Structure F1 uses 269 paired-reference RNAs. Verified pseudoknot F1 uses 109 crossing-positive RNAs.

| Frozen RiNALMo configuration | Structure F1 | Verified pseudoknot F1 | False calls |
|---|---:|---:|---:|
| Original | 0.6984 | 0.0484 | 8.42% |
| **Prune + rescue** | **0.6996** | **0.1002** | **4.74%** |
| Crossing-loss training | 0.6962 | 0.0504 | 6.32% |
| Consensus hybrid | 0.6989 | 0.0502 | 4.74% |

Prune + rescue removes an isolated crossing pair below 0.90 when it crosses a higher-ranked retained pair. It then adds compatible pairs from a greedy 0.50 decode with output physics weight 0.25, requiring **three contiguous pairs in both crossing stems**. Whole-structure improvement is uncertain. Recovery and false-call intervals excluded zero. Most RNAs are short, and foundation-model/RNet pretraining exposure is unknown.

**Keep two fixed references.** Prune + rescue leads the screened RNet panel. Original RiNALMo stays the measured-SHAPE default. On the inspected 21-RNA Weeks panel, prune + rescue raised verified pseudoknot F1 from 0.1960 to 0.3416 but produced false crossings on two reference-negative RNAs versus one. Overall F1 was 0.9022 versus 0.9077 for the original and 0.8241 for matched SuperFold. These Weeks figures are descriptive.

## Continue from here

1. Preserve the original and locked prune + rescue. The global physics-weight sweep, add-only rescue, and two-model consensus are already tested. Warm-start crossing-loss training improved validation specificity, but reduced both T1 F1 scores.
2. Build a new blind panel with independent, well-observed pseudoknot positives and nested controls, especially beyond 600 nt. Screen against the full supervised exposure registry. Record source evidence, observation masks, family, length, and SHAPE source. Keep the already scored 3D extras, T1/T2, and Weeks out of tuning.
3. Run one matched training comparison with better-supported crossing labels and hard nested negatives. Start both arms from the same weights, with identical RNAs, order, and compute. Select using validation, then compare locked predictions on the blind panel. Require higher verified pseudoknot F1, no increase in false calls, and track whole-structure F1 with paired intervals.

## Access and artifacts

- ODYSSEUS checkout `/mnt/work_1/vemu9934/UltraFold-with-LLms`. Local scripts and reports are under `rna-benchmarking/weeks_rinalmo_v31_20261203/`, including `v3_run/pk_prune.py`, `v3_run/pk_rescue.py`, and `pk_fresh_3d_v1/REPORT.md`.
- PetaLibrary release `/pl/active/Kasinath-Lab/biokem-deposit/VedanthMurari/Spyder-Fold/datasets/george_v3_candidate_20261203`. The baseline checkpoint is in `runs/blanca/conditions/RiNALMo/output_after_training/epoch_3.pt`. Find the current results in `analysis/pk_fresh_3d_v1/`, with companion runs `pk_prune_rescue_v1` and `pk_matched_training_v2`. Source data are in the lab’s private Hugging Face dataset `Kasinath-Lab/rna-structure-training-collection`, pinned at `960a03dbd44b5f731c488d56a0dc7b8a593af06d`.
- Use Blanca BioKEM RTX PRO 6000s for inference and training, and parallel CPU workers for RNAstructure. From ODYSSEUS run `~/.local/bin/alpine-connect` before the `alpine` alias, then load the target Slurm module. Request lab access for private artifacts. Publish aggregate results and reviewed code to GitHub.
