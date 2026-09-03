# Frozen-Backbone SpyderFold Experiment Handoff

This document describes the exact environment, model architecture, dataset provenance, and execution protocol needed to replicate the frozen-backbone SpyderFold experiment on a new machine.

---

## 1. Repository Identity

- **Git Branch**: `handoff/frozen-backbone-prep-2026-09-02`
- **Git Remote**: `git@github.com:KasinathLab/UltraFold-with-LLms.git`
- **Lineage**: KasinathLab / UltraFold-with-LLms

---

## 2. Canonical DGRNA Foundation Checkpoint

- **Path on Old Machine**: `/home/vemu9934/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt`
- **Architecture**: Bidirectional Mamba2 RNA foundation model (24 layers, hidden dimension 768)
- **SHA-256**: `479cf6fb0f4b93a10dd6fd2d870862e8806eff2a86d5399ca942f1f50668708d`

**Explicit Note**:
> The foundation checkpoint is **NOT** stored in Git. It must be copied to the new machine's Torch cache or checkpoint folder and verified against the SHA-256 checksum above.

---

## 3. Dataset Provenance

- **File**: `dataset_35374_plus_22_WITH_SHAPE.json`
- **Old Machine Path**: `rna-benchmarking/dataset_35374_plus_22_WITH_SHAPE.json`
- **SHA-256**: `3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899`
- **Total Records**: 35,375
- **Eligible Sequences (L ≤ 1600)**: 35,124

**Explicit Note**:
> The dataset file itself is **NOT** Git-tracked due to repository file-size policy. It must be transferred separately to the new machine and verified with the checksum above.

---

## 4. SpyderFold 3.0 Reference

- **Source Experiment**: Prompt 14 Run A
- **Best Epoch**: 3
- **Checkpoint SHA-256**: `eb493a76ce0f0d9c4d465dc562a148e2da26f76556a2b750b370b738739114d9`

**Explicit Note**:
> The trained checkpoint is **NOT** required to initialize the frozen-backbone ablation. The frozen ablation must initialize from the **ORIGINAL DGRNA foundation**.

---

## 5. Frozen-Ablation Target Protocol

The objective of the frozen-backbone ablation on the new machine is to isolate the pure representational power of the frozen DGRNA representations without any backbone adaptation:

- **Backbone**: Original DGRNA 100M, strictly **frozen** (zero gradient updates, no weights modified)
- **LoRA**: **Absent / off** (no low-rank adapters injected into the backbone)
- **Pair Head**: Trainable `RepairedPhysicsProbeHead` (in_dim=768, hidden=128, n_blocks=4, kernel=5)
- **BPP Input**: Canonical base-pair probability matrices (EternaFold precomputed / ViennaRNA fallback)
- **SHAPE / Reactivity**: **Off** (`use_reactivity = False`)
- **Loss Function**: `BCEWithLogitsLoss(pos_weight=50.0)` applied exclusively on valid upper-triangle pairs (`j - i ≥ 4`)
- **Minimum Separation**: `MIN_SEP = 4`
- **Evaluation Threshold**: `τ = 0.5`
- **Decoder**: Canonical deployed decoder `benchmark_real.pairs_deployed` (dynamic programming for L ≤ 600, greedy for L > 600)
- **Training Duration**: 3 epochs
- **Checkpoint Selection**: Best epoch selected by internal-dev macro-F1 on the Prompt-14 dev set (1,757 RNAs)

---

## 6. Important Project Paths

All paths below are project-relative:

| Component | Path | Description |
| :--- | :--- | :--- |
| **DGRNA Integration** | `rna-benchmarking/dgrna_backbone.py` | Model loader, device handling, tokenizer converter |
| **DGRNA Mamba2 Core** | `rna-benchmarking/third_party/DGRNA/` | Pure Python package containing Mamba2 model definitions |
| **LoRA Implementation** | `rna-benchmarking/lora_dgrna.py` | Option B LoRA module (bypassed in frozen ablation) |
| **Pair Head & Gating** | `rna-benchmarking/repaired_gating_and_probe.py` | `RepairedPhysicsProbeHead` and `CorrectedMultiScaleReactivityGate` |
| **Training Script** | `rna-benchmarking/execute_prompt14_full_matched_training.py` | Full matched training script |
| **Dev Verification** | `rna-benchmarking/verify_spyderfold_prompt14.py` | Evaluates checkpoint against Prompt-14 dev benchmark |
| **All-Tier Benchmarking** | `rna-benchmarking/run_phase2_real_baselines.py` | 1,992-RNA benchmark across Short, Medium, Long, and XL tiers |
| **Deployed Decoder** | `rna-benchmarking/benchmark_real.py` | `pairs_deployed`, `metrics`, and base-pair matching rules |
| **BPP Generation** | `rna-benchmarking/physics_features.py` | Thermodynamic base-pair probability extraction |
| **Prompt-14 Split Manifest** | `rna-benchmarking/prompt_fourteen_metadata/split_manifest.json` | Dataset partition metadata and seed (20260827) |
| **Prompt-14 Train IDs** | `rna-benchmarking/prompt_fourteen_metadata/train_ids.txt` | 33,367 sequence IDs for training |
| **Prompt-14 Dev IDs** | `rna-benchmarking/prompt_fourteen_metadata/dev_ids.txt` | 1,757 sequence IDs for validation |
| **Epoch Ordering Files** | `rna-benchmarking/prompt_fourteen_metadata/epoch_orders/` | Exact per-epoch shuffle order TSVs (`epoch_1.tsv`, `epoch_2.tsv`, `epoch_3.tsv`) |
| **Step-0 Init Metadata** | `rna-benchmarking/prompt_fourteen_metadata/shared_step0_tensor_identity.tsv` | Exact initial parameter hashes |
| **Real Baseline Pipelines** | `src/ultrafold/Ultrafold.py` | Full SuperFold and UltraFold pipeline implementation |
