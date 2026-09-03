# Frozen-Backbone Git Handoff Audit

**Audit Date (UTC)**: 2026-09-03T01:02:00Z  
**Primary Repair Worktree**: `/mnt/work_1/vemu9934/UltraFold-with-LLms-reactivity-repair-v1`  
**Git Repository Lineage**: `/mnt/work_1/vemu9934/UltraFold-with-LLms`  

---

## 1. Git Repository State

- **Current Branch**: `repair/reactivity-early-late-fusion-v1`
- **Current HEAD SHA**: `a759ab436ae7e725ef192239fa2a3b6fbba0d04a`
- **Remote Origin URL**: `git@github.com:KasinathLab/UltraFold-with-LLms.git`
- **Git Worktree List**:
  - `/mnt/work_1/vemu9934/UltraFold-with-LLms` (HEAD `a759ab4`, branch `feature/shape-global-assembly`)
  - `/mnt/work_1/vemu9934/UltraFold-with-LLms-reactivity-repair-v1` (HEAD `a759ab4`, branch `repair/reactivity-early-late-fusion-v1`)

---

## 2. Tracked Modified Files

- `rna-benchmarking/dgrna_backbone.py`: Added `fresh=False` flag to `load_dgrna(device, fresh=False)` to allow non-cached fresh model instantiation when required.
- `src/ultrafold/Ultrafold.py`: Updated command builder to support unconditioned / no-evidence FASTA partition and folding without errors when no experimental SHAPE is provided.

---

## 3. Untracked Files and Directories

The worktree currently contains untracked local scripts, virtual environments, datasets, and benchmark scratch files:
- `rna-benchmarking/.venv` (Virtual environment)
- `rna-benchmarking/data_bpp_eternafold/` (EternaFold base-pair probability matrices)
- `rna-benchmarking/dataset_35374_plus_22_WITH_SHAPE.json` (Local dataset, ~22 MB)
- `rna-benchmarking/dev_clanheldout.json` (Clan heldout dev split, ~1.3 MB)
- `rna-benchmarking/prompt_thirteen_correction_2/` (Prompt 13 archive & weights, >2.5 GB)
- `rna-benchmarking/run.log` (Run log)
- `rna-benchmarking/third_party/` (External dependencies: DGRNA, EternaFold, eva)
- Untracked utility, testing, and benchmark scripts (`repaired_gating_and_probe.py`, `run_phase2_real_baselines.py`, `verify_spyderfold_prompt14.py`, `execute_prompt14_full_matched_training.py`, `ordinal_reactivity.py`, etc.)

---

## 4. Ignored Files

- `rna-benchmarking/__pycache__/`
- `rna-benchmarking/third_party/DGRNA/__pycache__/`

---

## 5. Large File Audit

### Files Larger Than 90 MB (STRICT EXCLUSION):
- `rna-benchmarking/prompt_thirteen_correction_2/prompt_thirteen_correction2_outputs.tar.gz` (1.2 GB) — **EXCLUDED**
- `rna-benchmarking/prompt_thirteen_correction_2/real_pilot/runA_checkpoint.pt` (476 MB) — **EXCLUDED**
- `rna-benchmarking/prompt_thirteen_correction_2/real_pilot/runB_checkpoint.pt` (476 MB) — **EXCLUDED**
- `rna-benchmarking/prompt_thirteen_correction_2/real_pilot/step0_init.pt` (476 MB) — **EXCLUDED**

### Files Larger Than 25 MB:
- `rna-benchmarking/bprna_rfam_strictly_decontaminated_with_shape.json` (74 MB) — **EXCLUDED**
- `rna-benchmarking/third_party/EternaFold/datasets_in_fasta_form/` (41 MB) — **EXCLUDED**

---

## 6. Git LFS Status

- **Configured**: **NO** (`git-lfs` is not installed or configured in this repository).
- All large checkpoints and binary archives must remain outside of Git and be referenced by path and SHA-256 in the handoff manifest.

---

## 7. Large / Generated Artifacts Policy

The following items are generated or large binaries and will **NOT** be committed to Git:
- Model checkpoints (`*.pt`, `*.pth`, `*.ckpt`)
- Tarball / zip archives (`*.tar.gz`, `*.zip`)
- Foundation weights (`checkpoint_best_100M.pt`)
- Precomputed BPP cache matrices (`data_bpp_eternafold/`)
- Python virtual environment (`.venv/`)
- Raw execution logs (`*.log`)
- Prompt-13 and Prompt-14 checkpoint outputs
