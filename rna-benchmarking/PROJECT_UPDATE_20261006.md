# RNA secondary-structure project — October 6, 2026

## At a glance

- **Completed:** 18 fresh RNet training conditions, three epochs each, one seed per backbone.
- **Completed:** all 30 checkpoints (18 new + 12 historical) evaluated with published measured Weeks SHAPE on 18 short and four long RNAs. Both verification reports passed.
- **Goal:** compare DGRNA and RiNALMo, LoRA adaptation, reactivity encoding, and a sequence-derived base-pair-probability (BPP) prior under matched data and scoring rules.
- **Next:** review measured-input transfer and overlap-sensitive results; decide which comparisons deserve more seeds. A LoRA rank sweep is proposed, not executed.

## Experiment and input provenance

The matched split contains **33,356 training and 1,756 development RNAs**. Data membership, three historical epoch orders, BPP identities, and initializers are locked in the [approved plan](rnet_training_20261003_v1/approved_plan.json) and [input lock](rnet_training_20261003_v1/input_lock.json).

The new matrix compares DGRNA + LoRA, RiNALMo + LoRA, and frozen RiNALMo. Each has no reactivity, binary RNet, or continuous RNet, with physics ON/OFF: **18 conditions**. Physics means the approved BPP conditioning pathway, not a complete physical model.

Training reactivity comes from the official Das Lab RibonanzaNet **sequence-predicted 2A3/SHAPE channel**, column 0, not DMS. All 35,112 matched RNAs were retained: 34,878 predicted profiles and 234 whole-profile MISSING records for unsupported ambiguous bases. Binary encoding uses within-RNA ranks; continuous encoding uses raw values with a validity mask. Reactivity enters early and late in the new enabled configurations.

Historical D5 used a **gold-structure-derived synthetic proxy** at the front and back. Historical scores do not establish transfer from real probing. The [data audit](rnet_audit_20261002_v1/AUDIT_REPORT.md) and [decoder reevaluation](structure_decoder_reeval_20261002_v1/DECODER_COMPARISON_REPORT.md) document what was checked and the limits. The old contact decoder was mislabeled as a structure decoder; correcting it did not inflate D5 in the paired reevaluation.

## Selected comparison: all LoRA and physics ON

Scores are **structural macro-F1**, giving each RNA equal weight. Original dev-selected checkpoints stayed fixed; the Weeks panel did not select checkpoints, thresholds, or encodings.

| Configuration | Internal dev, 1,756 | Measured Weeks, short 18 | Measured Weeks, long 4 | Combined 22 |
|---|---:|---:|---:|---:|
| Old D5: DGRNA, binary, front + back | 0.8664 | 0.4443 | 0.5235 | 0.4587 |
| New RiNALMo LoRA, binary | 0.8443 | 0.7258 | 0.5887 | 0.7009 |
| New RiNALMo LoRA, continuous | 0.8546 | 0.7310 | 0.5728 | 0.7022 |
| New DGRNA LoRA, binary | 0.7214 | 0.7720 | 0.5224 | 0.7266 |
| New DGRNA LoRA, continuous | 0.7193 | 0.7674 | 0.4945 | 0.7178 |

**Different inputs:** D5's dev score uses its synthetic proxy; the new dev scores use RNet predictions. Every Weeks column supplies published experimentally measured SHAPE. Reference structures are used only for scoring, including reference pseudoknots. Continuous measured values are not clipped or fitted to the reference; the assay/scale can differ from RNet 2A3 training.

DGRNA binary leads short18 and combined22; RiNALMo binary leads long4. Among the new runs, RiNALMo continuous has the highest internal-dev score. These rankings do not isolate LoRA or physics effects; those require matched controls in the full matrix.

### Short-panel overlap sensitivity

| Configuration | Exclude exact training match, 17 | Exclude exact + containment matches, 13 |
|---|---:|---:|
| Old D5 | 0.4473 | 0.4312 |
| New RiNALMo LoRA, binary | 0.7232 | 0.6928 |
| New RiNALMo LoRA, continuous | 0.7287 | 0.7108 |
| New DGRNA LoRA, binary | 0.7655 | 0.7383 |
| New DGRNA LoRA, continuous | 0.7606 | 0.7415 |

One RNA exactly matches training; four more have contiguous containment matches. Exclusions were defined before inference. On the 13-RNA subset, DGRNA continuous slightly exceeds binary. These subsets are not proven independent of homology or foundation-model/RNet pretraining. This public panel is a measured-input transfer diagnostic, not a verified blind test.

### Long-RNA protocol

The 18 short RNAs are full-sequence evaluations, all at most 530 nt. Four RNAs exceed RiNALMo's 1,022-nt full-sequence limit: ecoli_23S (2,904), cdiff_16S (1,503), hvol_16S (1,474), and ecoli_16S (1,542).

Both backbones use the same **1,000-nt windows, stride 512, and end-anchored last window**. Whole-RNA binary ranking precedes slicing. BPP is computed from sequence alone for the full RNA, then sliced. Pair probabilities are averaged only across windows containing the pair. All nucleotide positions are covered; the entire reference is scored.

For ecoli_23S, 817/830 reference pairs fit in a window; 13 remain in the scored reference but cannot be predicted by this protocol. All reference pairs fit in windows for the other three RNAs. The combined22 score is `(18 × short18 + 4 × long4) / 22`; it mixes full-sequence and windowed inference.

The fixed structural decoder uses threshold 0.5 and minimum pair separation four: nested dynamic programming at lengths ≤600, otherwise one-partner greedy matching. The short nested decoder cannot predict crossing pairs.

## LoRA capacity

| Model | Frozen parameters in loaded model | Trainable LoRA | Frozen : LoRA | LoRA / frozen |
|---|---:|---:|---:|---:|
| DGRNA | 107,507,930 | 5,965,824 | 18.02 : 1 | 5.55% |
| RiNALMo | 651,171,780 | 5,406,720 | 120.44 : 1 | 0.83% |

Both use rank 32. These counts cover the loaded backbone module, including its original frozen model heads, and exclude our separately trained prediction head and SHAPE adapters. Exact counts, target types, and denominator definitions are in [parameter_counts_20261006.json](rnet_training_20261003_v1/parameter_counts_20261006.json).

The absolute LoRA budgets are close. Their percentages do not establish a cause for the performance difference: architecture, pretraining, adapter placement, rank, and optimization differ. DGRNA targets several projection types; RiNALMo targets query/value projections in all 33 layers. A rank sweep within each model, with input and evaluation fixed, would test sensitivity to adaptation capacity. No such sweep has been run. [LoRA research](https://arxiv.org/html/2106.09685v2) supports examining rank and target placement rather than assuming larger adapter counts always improve scores.

## Evidence index

- [All 18 training results](rnet_training_20261003_v1/final_results.json), [run notes](rnet_training_20261003_v1/RUN_NOTES.md), and per-condition summaries.
- [RNet provenance](rnet_preflight_20261002_v1/matched_rnet_cache/identity_manifest.json), [cache verification](rnet_preflight_20261002_v1/matched_rnet_cache/verification.json), and [LoRA preflight](rnet_preflight_20261002_v1/lora_preflight.json).
- [Corrected historical dev comparison](structure_decoder_reeval_20261002_v1/decoder_comparison.tsv).
- [Short18 report](weeks_measured_shape_comparison_20261004_v1/COMPARISON_REPORT.md), [all 30 scores](weeks_measured_shape_comparison_20261004_v1/all_results.json), [per-RNA scores](weeks_measured_shape_comparison_20261004_v1/published_per_rna_scores.tsv), [overlap audit](weeks_measured_shape_comparison_20261004_v1/panel_audit.json), and [verification](weeks_measured_shape_comparison_20261004_v1/verification.json).
- [Long4 report](weeks_long_shape_comparison_20261004_v1/COMPARISON_REPORT.md), [all 30 scores](weeks_long_shape_comparison_20261004_v1/all_results.json), [per-RNA scores](weeks_long_shape_comparison_20261004_v1/published_per_rna_scores.tsv), [combined22](weeks_long_shape_comparison_20261004_v1/combined22_results.json), [window protocol](weeks_long_shape_comparison_20261004_v1/protocol.json), and [verification](weeks_long_shape_comparison_20261004_v1/verification.json).

The published Weeks triples come from [patteRNA at the pinned source commit](https://github.com/AviranLab/patteRNA/tree/88b900844016717a71b6ec8e4f2d10d8888600ce); source files and their upstream license are retained together. Sequence, SHAPE, and reference lengths align for all 22 records.

## Publication and reproduction limits

This Git update preserves reports, source snapshots, identities/hashes, split IDs, compact per-RNA scores, and plots. Checkpoints, optimizer state, probability matrices, BPP arrays, RNet profile arrays, and bulky per-epoch pair lists remain in the original local run directories. Compact TSV exports retain saved metrics without replacing original outputs.

Scripts preserve the executed environment and paths; a fresh checkout alone cannot rerun training or verification. Restore the exact hashed dataset, epoch orders, BPP cache, initializers, trained checkpoints, model weights, and vendor dependencies described by the input lock and source manifests. Some original paths refer to this remote machine. The pinned RNet repositories are external dependencies, not newly vendored packages. Original SHA manifests also list local artifacts omitted from Git; the publication manifest separately hashes the files actually included in this update.

The [recorded package versions](rnet_training_20261003_v1/environment_versions.json) document the run environment; they are not a promise that current upstream releases behave identically. Preserve run artifacts when reproducing instead of overwriting them. One seed and uncertain pretraining/family overlap limit broader performance claims.
