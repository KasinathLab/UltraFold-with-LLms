# Four long Weeks RNAs: all 30 fixed models

All four previously excluded records were scored using measured experimental SHAPE and their complete reference structures. Both backbones use the same explicit window protocol; this is a separate comparison from the 18 full-sequence short RNAs.

## Protocol

- Window length 1,000 nt; stride 512 nt; final window anchored at the RNA end. Every residue is included.
- Binary SHAPE is ranked once across the complete RNA before slicing. Continuous published values and validity masks are sliced without recalibration.
- Each physics-ON model receives slices from the same full-RNA sequence-only BPP matrix. No SHAPE or gold structure enters physics generation.
- Overlap probabilities are averaged only over windows containing the pair. Unobserved pairs have probability zero and explicit zero coverage.
- Full-RNA structure scoring uses the original greedy single-partner decoder for lengths >600, tau .5, minimum separation 4. All reference pairs, including pseudoknots and unobservable long-range pairs, remain in scoring.
- Original dev-selected checkpoints are fixed; no retraining, parameter changes, threshold tuning or selection on these four RNAs.

## Reference-pair coverage

| RNA | Length | Windows | Observable gold pairs | Maximum possible recall from coverage |
|---|---:|---:|---:|---:|
| ecoli_23S | 2904 | 5 | 817/830 | 98.43% |
| cdiff_16S | 1503 | 2 | 461/461 | 100.00% |
| hvol_16S | 1474 | 2 | 458/458 | 100.00% |
| ecoli_16S | 1542 | 3 | 457/457 | 100.00% |

The 23S RNA has 13 gold pairs that never appear together in a window. These are retained as potential false negatives. The other three RNAs have complete reference-pair coverage. Windows still limit backbone context even where a pair is observable.

## New 18: long-four structural macro-F1

| IDs ON / OFF | Model | Measured SHAPE input | Physics ON | Physics OFF |
|---|---|---|---:|---:|
| 1/2 | DGRNA + LoRA | None | 0.5131 | 0.4453 |
| 3/4 | DGRNA + LoRA | Binary SHAPE | 0.5224 | 0.4575 |
| 5/6 | DGRNA + LoRA | Continuous SHAPE | 0.4945 | 0.4539 |
| 7/8 | RiNALMo + LoRA | None | 0.5816 | 0.4516 |
| 9/10 | RiNALMo + LoRA | Binary SHAPE | 0.5887 | 0.5147 |
| 11/12 | RiNALMo + LoRA | Continuous SHAPE | 0.5728 | 0.5430 |
| 13/14 | Frozen RiNALMo | None | 0.4171 | 0.3727 |
| 15/16 | Frozen RiNALMo | Binary SHAPE | 0.4124 | 0.3560 |
| 17/18 | Frozen RiNALMo | Continuous SHAPE | 0.4645 | 0.3716 |

## Previous 12: long-four structural macro-F1

| IDs ON / OFF | Model | Measured SHAPE placement | Physics ON | Physics OFF |
|---|---|---|---:|---:|
| D1/D2 | DGRNA + LoRA | None | 0.5458 | 0.4086 |
| D3/D4 | DGRNA + LoRA | Late binary SHAPE | 0.5368 | 0.4699 |
| D5/D6 | DGRNA + LoRA | Early + late binary SHAPE | 0.5235 | 0.4127 |
| C1/C2 | Frozen RiNALMo | None | 0.4171 | 0.3727 |
| C3/C4 | Frozen RiNALMo | Late binary SHAPE | 0.4310 | 0.3728 |
| C5/C6 | Frozen RiNALMo | Early + late binary SHAPE | 0.4233 | 0.3859 |

## Full 22-RNA aggregate, explicitly mixed inference

The combined macro-F1 averages all 22 per-RNA F1 scores equally: 18 short full-sequence results plus four long windowed results. It is not an all-full-sequence evaluation.

- Highest long-four score: new_09_RiNALMo_loraON_binary_physicsON, **0.5887**.
- Highest combined-22 score: new_03_DGRNA_loraON_binary_physicsON, **0.7266**.

| Configuration | Short 18, full sequence | Long 4, windows | Combined 22 |
|---|---:|---:|---:|
| new_01_DGRNA_loraON_none_physicsON | 0.7646 | 0.5131 | 0.7189 |
| new_02_DGRNA_loraON_none_physicsOFF | 0.6954 | 0.4453 | 0.6499 |
| new_03_DGRNA_loraON_binary_physicsON | 0.7720 | 0.5224 | 0.7266 |
| new_04_DGRNA_loraON_binary_physicsOFF | 0.7164 | 0.4575 | 0.6693 |
| new_05_DGRNA_loraON_continuous_physicsON | 0.7674 | 0.4945 | 0.7178 |
| new_06_DGRNA_loraON_continuous_physicsOFF | 0.7076 | 0.4539 | 0.6615 |
| new_07_RiNALMo_loraON_none_physicsON | 0.7159 | 0.5816 | 0.6915 |
| new_08_RiNALMo_loraON_none_physicsOFF | 0.6824 | 0.4516 | 0.6404 |
| new_09_RiNALMo_loraON_binary_physicsON | 0.7258 | 0.5887 | 0.7009 |
| new_10_RiNALMo_loraON_binary_physicsOFF | 0.6934 | 0.5147 | 0.6609 |
| new_11_RiNALMo_loraON_continuous_physicsON | 0.7310 | 0.5728 | 0.7022 |
| new_12_RiNALMo_loraON_continuous_physicsOFF | 0.6955 | 0.5430 | 0.6678 |
| new_13_RiNALMo_loraOFF_none_physicsON | 0.6962 | 0.4171 | 0.6454 |
| new_14_RiNALMo_loraOFF_none_physicsOFF | 0.6694 | 0.3727 | 0.6154 |
| new_15_RiNALMo_loraOFF_binary_physicsON | 0.7277 | 0.4124 | 0.6704 |
| new_16_RiNALMo_loraOFF_binary_physicsOFF | 0.6186 | 0.3560 | 0.5708 |
| new_17_RiNALMo_loraOFF_continuous_physicsON | 0.7239 | 0.4645 | 0.6767 |
| new_18_RiNALMo_loraOFF_continuous_physicsOFF | 0.6510 | 0.3716 | 0.6002 |
| old_C1 | 0.6962 | 0.4171 | 0.6454 |
| old_C2 | 0.6694 | 0.3727 | 0.6154 |
| old_C3 | 0.7164 | 0.4310 | 0.6645 |
| old_C4 | 0.6328 | 0.3728 | 0.5855 |
| old_C5 | 0.6920 | 0.4233 | 0.6432 |
| old_C6 | 0.6658 | 0.3859 | 0.6149 |
| old_D1 | 0.7625 | 0.5458 | 0.7231 |
| old_D2 | 0.6749 | 0.4086 | 0.6265 |
| old_D3 | 0.7460 | 0.5368 | 0.7079 |
| old_D4 | 0.6631 | 0.4699 | 0.6280 |
| old_D5 | 0.4443 | 0.5235 | 0.4587 |
| old_D6 | 0.3463 | 0.4127 | 0.3583 |

## Individual long-RNA scores

| Configuration | ecoli_23S | cdiff_16S | hvol_16S | ecoli_16S |
|---|---:|---:|---:|---:|
| new_01_DGRNA_loraON_none_physicsON | 0.4875 | 0.5142 | 0.6128 | 0.4381 |
| new_02_DGRNA_loraON_none_physicsOFF | 0.4179 | 0.4576 | 0.4937 | 0.4118 |
| new_03_DGRNA_loraON_binary_physicsON | 0.5387 | 0.4751 | 0.6462 | 0.4297 |
| new_04_DGRNA_loraON_binary_physicsOFF | 0.4595 | 0.4383 | 0.5000 | 0.4321 |
| new_05_DGRNA_loraON_continuous_physicsON | 0.4634 | 0.4697 | 0.6654 | 0.3796 |
| new_06_DGRNA_loraON_continuous_physicsOFF | 0.4236 | 0.5159 | 0.4284 | 0.4477 |
| new_07_RiNALMo_loraON_none_physicsON | 0.5543 | 0.5881 | 0.7577 | 0.4263 |
| new_08_RiNALMo_loraON_none_physicsOFF | 0.4040 | 0.4591 | 0.6139 | 0.3292 |
| new_09_RiNALMo_loraON_binary_physicsON | 0.5565 | 0.5926 | 0.7651 | 0.4405 |
| new_10_RiNALMo_loraON_binary_physicsOFF | 0.5101 | 0.4834 | 0.7240 | 0.3413 |
| new_11_RiNALMo_loraON_continuous_physicsON | 0.5658 | 0.5576 | 0.7659 | 0.4017 |
| new_12_RiNALMo_loraON_continuous_physicsOFF | 0.5427 | 0.5304 | 0.7432 | 0.3558 |
| new_13_RiNALMo_loraOFF_none_physicsON | 0.3036 | 0.4427 | 0.6548 | 0.2675 |
| new_14_RiNALMo_loraOFF_none_physicsOFF | 0.2695 | 0.3609 | 0.5884 | 0.2721 |
| new_15_RiNALMo_loraOFF_binary_physicsON | 0.3071 | 0.4317 | 0.6420 | 0.2687 |
| new_16_RiNALMo_loraOFF_binary_physicsOFF | 0.2391 | 0.3571 | 0.5824 | 0.2455 |
| new_17_RiNALMo_loraOFF_continuous_physicsON | 0.3632 | 0.4786 | 0.6815 | 0.3345 |
| new_18_RiNALMo_loraOFF_continuous_physicsOFF | 0.2680 | 0.3738 | 0.6187 | 0.2261 |
| old_C1 | 0.3036 | 0.4427 | 0.6548 | 0.2675 |
| old_C2 | 0.2695 | 0.3609 | 0.5884 | 0.2721 |
| old_C3 | 0.2881 | 0.4368 | 0.6681 | 0.3308 |
| old_C4 | 0.2603 | 0.3620 | 0.6110 | 0.2580 |
| old_C5 | 0.2782 | 0.4483 | 0.6519 | 0.3146 |
| old_C6 | 0.2642 | 0.3934 | 0.6285 | 0.2575 |
| old_D1 | 0.5215 | 0.5266 | 0.6712 | 0.4639 |
| old_D2 | 0.4096 | 0.4425 | 0.4026 | 0.3798 |
| old_D3 | 0.5051 | 0.5529 | 0.6111 | 0.4780 |
| old_D4 | 0.4201 | 0.5077 | 0.5544 | 0.3975 |
| old_D5 | 0.4684 | 0.4959 | 0.5950 | 0.5348 |
| old_D6 | 0.2882 | 0.3623 | 0.5221 | 0.4782 |

## Exposure, interpretation and verification

- These are four related public ribosomal-RNA benchmarks, one seed per trained condition. No significance or blind family-generalization claim follows from this panel.
- Exact/containment exposure details were audited before inference and retained in panel_long4.json. Foundation-model pretraining exposure remains unknown. The short-panel exposure warnings continue to apply to the combined score.
- Measured SHAPE replaces the training-time reactivity source. Raw continuous SHAPE differs in assay/scale from predicted RNet 2A3 training.
- Independently verified all 120 probability maps and complete-reference predictions, 240 decoder metric records, window coverage, BPP hashes and all 30 fixed checkpoint hashes.
- Old frozen no-reactivity C1/C2 and new no-reactivity controls 13/14 again produced bit-identical probability maps.
- Source: the same pinned published patteRNA Weeks dataset used for the short comparison. Original data and all excluded-reference pairs are preserved.

Evidence: comparison.tsv, combined22_results.json, all_per_rna.json, predictions/, protocol.json, physics_manifest.json, window_bpp_manifest.json, verification.json and SHA256SUMS.
