# Frozen-Backbone GitHub Handoff Result

**Verification Timestamp (UTC)**: 2026-09-03T01:05:50Z  

---

## 1. Handoff Verification Summary

- **Repository Remote**: `https://github.com/KasinathLab/UltraFold-with-LLms.git` (also mirrored at `git@github.com:KasinathLab/UltraFold-with-LLms.git`)
- **Branch Pushed**: `handoff/frozen-backbone-prep-2026-09-02`
- **Commit SHA**: `96f944c1aa8e6b3856c3feb89b3dd1b94ca786f8`
- **Remote Verified SHA**: `96f944c1aa8e6b3856c3feb89b3dd1b94ca786f8` (exact match)
- **Push Successful**: **YES**
- **Working Source Safely Committed**: **YES**
- **Large Artifacts Intentionally Excluded**: **YES**
- **Secrets Scan Passed**: **YES**

---

## 2. Files and Artifacts the New PC Still Needs Outside Git

The following large binaries, model weights, and datasets were intentionally excluded from Git per policy and must be copied or downloaded directly to the new machine:

### 1. DGRNA 100M Foundation Checkpoint (REQUIRED)
- **Purpose**: Original bidirectional Mamba2 foundation model weights. Frozen initialization target for the pair head.
- **Expected Path**: `~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt`
- **SHA-256**: `479cf6fb0f4b93a10dd6fd2d870862e8806eff2a86d5399ca942f1f50668708d`
- **Size**: ~476 MB

### 2. Full Training Dataset (REQUIRED)
- **File**: `dataset_35374_plus_22_WITH_SHAPE.json`
- **Purpose**: Canonical sequence and secondary structure dataset (35,375 total records; 35,124 eligible records with length ≤ 1,600).
- **Target Location**: `rna-benchmarking/dataset_35374_plus_22_WITH_SHAPE.json`
- **SHA-256**: `3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899`
- **Size**: ~22 MB

### 3. Precomputed EternaFold BPP Cache (OPTIONAL / RECOMMENDED)
- **Directory**: `rna-benchmarking/data_bpp_eternafold/`
- **Purpose**: Caches precomputed thermodynamic base-pair probability matrices (`*.npy`) to eliminate runtime ViennaRNA/EternaFold re-computation.
- **Fallback**: If absent, `physics_features.py` automatically computes ViennaRNA BPP on-the-fly.

### 4. Reference Prompt-14 Checkpoint (INFORMATIONAL REFERENCE ONLY)
- **File**: `best_val.pt` (Run A Best Epoch 3)
- **Old Path**: `rna-benchmarking/prompt fourteen/run_20260827_071151/runA/best_val.pt`
- **SHA-256**: `eb493a76ce0f0d9c4d465dc562a148e2da26f76556a2b750b370b738739114d9`
- **Note**: NOT required to initialize the frozen ablation. The frozen ablation initializes directly from the fresh DGRNA 100M foundation.
