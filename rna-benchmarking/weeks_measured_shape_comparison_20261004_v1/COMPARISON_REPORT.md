# Measured Weeks SHAPE: all 30 configurations

All 30 fixed dev-selected checkpoints were evaluated on the same 18 full-length Weeks-set RNAs. The inputs are real sequences and **measured experimental SHAPE**; the reference structure is used only for scoring. No retraining, threshold fitting, checkpoint reselection or reference-derived reactivity is used.

Primary score: per-RNA structural macro-F1, threshold .5, minimum separation 4, historical corrected decoder. All 18 RNAs are <=530 nt, so nested DP applies. Reference pseudoknots are retained; this decoder cannot predict crossing pairs. Contact metrics are recorded separately.

## New 18 checkpoints — measured SHAPE inputs

These checkpoints were trained with RNet predictions where reactivity was enabled. This evaluation replaces that input with published measured SHAPE. Binary retains rank encoding; continuous uses raw published values without clipping/rescaling. Continuous measured SHAPE therefore introduces an assay/scale shift relative to RNet 2A3 training.

| IDs ON / OFF | Model | Inference reactivity | Physics ON | Physics OFF |
|---|---|---|---:|---:|
| 1 / 2 | DGRNA + LoRA | None | 0.7646 | 0.6954 |
| 3 / 4 | DGRNA + LoRA | Binary measured SHAPE | 0.7720 | 0.7164 |
| 5 / 6 | DGRNA + LoRA | Continuous measured SHAPE | 0.7674 | 0.7076 |
| 7 / 8 | RiNALMo + LoRA | None | 0.7159 | 0.6824 |
| 9 / 10 | RiNALMo + LoRA | Binary measured SHAPE | 0.7258 | 0.6934 |
| 11 / 12 | RiNALMo + LoRA | Continuous measured SHAPE | 0.7310 | 0.6955 |
| 13 / 14 | Frozen RiNALMo | None | 0.6962 | 0.6694 |
| 15 / 16 | Frozen RiNALMo | Binary measured SHAPE | 0.7277 | 0.6186 |
| 17 / 18 | Frozen RiNALMo | Continuous measured SHAPE | 0.7239 | 0.6510 |

## Previous 12 checkpoints — measured SHAPE inputs

These checkpoints were trained with the structure-derived synthetic proxy where reactivity was enabled. They now receive the same measured SHAPE, with their original no/late/early+late placement.

| IDs ON / OFF | Model | Inference placement | Physics ON | Physics OFF |
|---|---|---|---:|---:|
| D1 / D2 | DGRNA + LoRA | None | 0.7625 | 0.6749 |
| D3 / D4 | DGRNA + LoRA | Late binary SHAPE | 0.7460 | 0.6631 |
| D5 / D6 | DGRNA + LoRA | Early + late binary SHAPE | 0.4443 | 0.3463 |
| C1 / C2 | Frozen RiNALMo | None | 0.6962 | 0.6694 |
| C3 / C4 | Frozen RiNALMo | Late binary SHAPE | 0.7164 | 0.6328 |
| C5 / C6 | Frozen RiNALMo | Early + late binary SHAPE | 0.6920 | 0.6658 |

## Observed comparisons

- Highest score on all 18: **new_03_DGRNA_loraON_binary_physicsON, 0.7720**. This is a descriptive panel ranking, not a newly selected checkpoint.
- New DGRNA with physics: no reactivity 0.7646, binary SHAPE 0.7720, continuous SHAPE 0.7674.
- New RiNALMo + LoRA with physics: no reactivity 0.7159, binary SHAPE 0.7258, continuous SHAPE 0.7310.
- Historical early + late synthetic-proxy DGRNA transfer: D5 0.4443 and D6 0.3463; their high synthetic-dev scores did not carry over to this measured panel.
- Physics ON scores higher than OFF in every paired condition on this panel. LoRA does not improve every matched RiNALMo condition; binary + physics is one exception on all 18. These are single-seed observations.

## Exposure audit and fixed subsets

- One exact training overlap: SAM_I_riboswitch_T_tengcongensis.
- Four additional containment overlaps with training: M-Box_riboswitch, Fluoride_riboswitch_P_syringae, tRNA_phe_ecoli, Pre-Q1_riboswitch.
- No exact dev overlaps. Prior foundation/RNet exposure and biological family/homology independence remain unknown.
- Earlier variants of some public benchmark molecules were inspected during project development. This is a measured-input transfer diagnostic, not a verified blind generalization claim.
- Subsets were defined from input overlap before inference, not from outcomes. All 18 remain in the primary report; 17 exclude the exact match; 13 exclude exact and containment matches. Neither filtered subset proves homology independence.

| Configuration | All 18 | No exact training overlap (17) | No exact/containment overlap (13) |
|---|---:|---:|---:|
| new_01_DGRNA_loraON_none_physicsON | 0.7646 | 0.7576 | 0.7297 |
| new_02_DGRNA_loraON_none_physicsOFF | 0.6954 | 0.6861 | 0.6584 |
| new_03_DGRNA_loraON_binary_physicsON | 0.7720 | 0.7655 | 0.7383 |
| new_04_DGRNA_loraON_binary_physicsOFF | 0.7164 | 0.7075 | 0.6795 |
| new_05_DGRNA_loraON_continuous_physicsON | 0.7674 | 0.7606 | 0.7415 |
| new_06_DGRNA_loraON_continuous_physicsOFF | 0.7076 | 0.6986 | 0.6608 |
| new_07_RiNALMo_loraON_none_physicsON | 0.7159 | 0.7128 | 0.6808 |
| new_08_RiNALMo_loraON_none_physicsOFF | 0.6824 | 0.6773 | 0.6379 |
| new_09_RiNALMo_loraON_binary_physicsON | 0.7258 | 0.7232 | 0.6928 |
| new_10_RiNALMo_loraON_binary_physicsOFF | 0.6934 | 0.6890 | 0.6480 |
| new_11_RiNALMo_loraON_continuous_physicsON | 0.7310 | 0.7287 | 0.7108 |
| new_12_RiNALMo_loraON_continuous_physicsOFF | 0.6955 | 0.6919 | 0.6461 |
| new_13_RiNALMo_loraOFF_none_physicsON | 0.6962 | 0.6919 | 0.6496 |
| new_14_RiNALMo_loraOFF_none_physicsOFF | 0.6694 | 0.6635 | 0.6236 |
| new_15_RiNALMo_loraOFF_binary_physicsON | 0.7277 | 0.7253 | 0.6865 |
| new_16_RiNALMo_loraOFF_binary_physicsOFF | 0.6186 | 0.6104 | 0.5536 |
| new_17_RiNALMo_loraOFF_continuous_physicsON | 0.7239 | 0.7212 | 0.6863 |
| new_18_RiNALMo_loraOFF_continuous_physicsOFF | 0.6510 | 0.6441 | 0.5952 |
| old_C1 | 0.6962 | 0.6919 | 0.6496 |
| old_C2 | 0.6694 | 0.6635 | 0.6236 |
| old_C3 | 0.7164 | 0.7133 | 0.6865 |
| old_C4 | 0.6328 | 0.6248 | 0.5776 |
| old_C5 | 0.6920 | 0.6875 | 0.6493 |
| old_C6 | 0.6658 | 0.6597 | 0.6192 |
| old_D1 | 0.7625 | 0.7594 | 0.7395 |
| old_D2 | 0.6749 | 0.6638 | 0.6260 |
| old_D3 | 0.7460 | 0.7388 | 0.7183 |
| old_D4 | 0.6631 | 0.6526 | 0.6201 |
| old_D5 | 0.4443 | 0.4473 | 0.4312 |
| old_D6 | 0.3463 | 0.3504 | 0.3064 |

## RNA inventory

| RNA | Length | Measured coverage | Exact train match | Containment match | Crossing reference pairs |
|---|---:|---:|---|---|---:|
| SAM_I_riboswitch_T_tengcongensis | 118 | 89.0% | True | False | 12 |
| Lysine_riboswitch_T_maritime | 174 | 92.5% | False | False | 37 |
| M-Box_riboswitch | 154 | 92.2% | False | True | 0 |
| Group_I_intron_Azoarcus_sp | 214 | 93.9% | False | False | 12 |
| 5S_rRNA_ecoli | 120 | 99.2% | False | False | 0 |
| Fluoride_riboswitch_P_syringae | 66 | 98.5% | False | True | 11 |
| p546_bl3 | 155 | 100.0% | False | False | 0 |
| Group_II_intron_O_iheyensis | 412 | 100.0% | False | False | 41 |
| tRNA_Asp_yeast | 75 | 96.0% | False | False | 0 |
| Group_I_Intron_T_thermophila | 425 | 96.9% | False | False | 13 |
| Adenine_riboswitch_V_vulnificus | 71 | 100.0% | False | False | 0 |
| 5domain_16S_rRNA_ecoli | 530 | 99.2% | False | False | 0 |
| 5domain_23S_rRNA_ecoli | 511 | 99.6% | False | False | 0 |
| TPP_riboswitch_ecoli | 79 | 98.7% | False | False | 0 |
| tRNA_phe_ecoli | 76 | 98.7% | False | True | 0 |
| cyclic_di-GMP_riboswitch | 97 | 95.9% | False | False | 0 |
| Pre-Q1_riboswitch | 34 | 100.0% | False | True | 0 |
| Hepatitis_C_virus_IRES_domain | 336 | 100.0% | False | False | 17 |

## Longer records listed separately

The user approved the 18-RNA full-sequence panel. Four complete records are excluded from the common model comparison because they exceed RiNALMo’s approved 1,022-nucleotide context; no truncation or windowing was introduced.

- ecoli_23S: 2904 nt.
- cdiff_16S: 1503 nt.
- hvol_16S: 1474 nt.
- ecoli_16S: 1542 nt.

## Evidence and verification

- Verified 540 model/RNA probability maps and predictions, 1,080 decoder metric records, all 30 checkpoint hashes, 22 reference triples, and the three source Git blob identities.
- Original frozen RiNALMo no-reactivity controls C1/C2 and new controls 13/14 produced bit-identical logits for all 18 RNAs.
- Every physics-ON condition uses the same per-RNA sequence-only BPP bytes. Exact matching cached inputs are preserved; new RNAs use EternaFold without measured SHAPE or reference structure.
- Missing measured positions stay masked; nonfinite source values are represented as JSON null in the extracted panel. Original source files are retained unchanged.
- `comparison.tsv`: all 30 structural scores across fixed subsets. `all_per_rna.json`: full per-RNA counts/pairs. `predictions/`: logits and probabilities. `panel_audit.json`, `physics_manifest.json`, `verification.json`, and `SHA256SUMS`: provenance and checks.

Source: [published patteRNA Weeks dataset](https://github.com/AviranLab/patteRNA/tree/88b900844016717a71b6ec8e4f2d10d8888600ce/sample_data), comprising weeks_set.fa, weeks_set.shape and weeks_set.dot.
