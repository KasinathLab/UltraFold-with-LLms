# Training Pipeline & File Manifest for Gated SHAPE DGRNA (SpyderFold)

This document provides a comprehensive summary of the dataset decontamination audit, model architecture, loss functions, training procedure, and complete file location manifest for the upcoming fine-tuning run.

---

## 1. File Location Manifest

### A. Datasets & Audit Reports
* **Verified Clean Training Set (28,332 Records)**: `rna-benchmarking/bprna_rfam_strictly_decontaminated_with_shape.json`
* **Full Audit Report (28,458 Candidates Scanned)**: `rna-benchmarking/leak_audit_master_report.json`
* **Raw Un-audited Preps**: `rna-benchmarking/bprna_rfam_clean_with_shape.json`
* **Held-Out Test Benchmarks (8 Molecules)**: `rna-benchmarking/shape_benchmark/data/` (16S rRNA, ADDRSW, ASH1-E1, ASH1-E2A, CIDGMP, GLYCFN, HCV_domain2, RPS28B)

### B. Core Training & Audit Scripts
* **Tiled Gated SHAPE Trainer**: `rna-benchmarking/train_dgrna_shape_gated_tiled.py`
* **SHAPE Dataset Generator & Auditor**: `rna-benchmarking/audit_bprna_rfam_with_shape.py`
* **Master Decontamination Pipeline**: `rna-benchmarking/clean_and_decontaminate_all_datasets.py`
* **Test-Benchmark Only Auditor**: `rna-benchmarking/audit_against_test_benchmarks_only.py`

### C. Evaluation & Benchmark Scripts
* **3-Seed Ensemble Evaluator**: `rna-benchmarking/eval_3seed_tiled_ensemble.py`
* **Master Out-of-the-Box vs Gated Evaluator**: `rna-benchmarking/run_rme_master_out_of_box_and_gated.py`
* **Window Scaling & Plausibility Tester**: `rna-benchmarking/test_window_scaling_dgrna.py`
* **High-Confidence Refinement Evaluator**: `rna-benchmarking/eval_shape_truth_gated_refinement.py`

---

## 2. Dataset Decontamination Audit Proof

Prior to training, an exhaustive audit was performed on `bprna_rfam_clean_with_shape.json` against all 8 RME test benchmark targets and ShapeKnots benchmarks:

* **Total Records Audited**: 28,458 records
* **Non-Zero SHAPE Reactivity Coverage**: 28,458 / 28,458 (100.0%)
* **Average Sample Reactivity**: 0.9611
* **Leaked / Discarded Records**: 126 records (28 exact 16-mer sequence matches + 98 sequence length < 30)
* **VERIFIED CLEAN (KEEP)**: **28,332 records (99.6%)** saved to `bprna_rfam_strictly_decontaminated_with_shape.json`

---

## 3. Architecture & Fine-Tuning Setup

### Model Architecture
* **Backbone**: Frozen DGRNA (100M Mamba2 State-Space Model).
* **Trainable Adapters**: Fresh LoRA rank adapters ($r=32$, $\alpha=32.0$) wrapped around 62 linear projection layers (5.97M parameters).
* **Gated SHAPE Fusion**: Dynamic learnable sigmoid gate:
  $$\text{Gate} = \sigma(W_{\text{gate}}[h_{\text{seq}}; h_{\text{SHAPE}}])$$
  $$h_{\text{fused}} = h_{\text{seq}} + \text{Gate} \odot h_{\text{SHAPE}}$$
* **Probe Head**: Physics-conditioned 2D ResNet probe head taking fused embeddings + sliced EternaFold BPP matrices.

### Multi-Loss Objective Function
During training, each batch optimizes:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}} + \gamma_{\text{dist}} \mathcal{L}_{\text{dist}} + \gamma_{\text{shape}} \mathcal{L}_{\text{shape}}$$

1. $\mathcal{L}_{\text{BCE}}$: Binary cross-entropy loss on target 2D secondary structure contacts.
2. $\mathcal{L}_{\text{dist}}$: Out-of-window distance penalty loss penalizing local pair predictions when global physics shows long-range pairing (>320 nt).
3. $\mathcal{L}_{\text{shape}}$: SHAPE unpaired penalty loss penalizing base-pair predictions at highly reactive positions ($r > 0.8$, indicating single-stranded unpaired bases).

---

## 4. Multi-Seed Training Procedure

* **Parallel Execution**: 3 seeds (`Seed 0`, `Seed 1`, `Seed 2`) will train concurrently on GPU.
* **Epochs**: 10 epochs per seed.
* **Checkpoint Saving**: Incremental checkpoint saves after every epoch (`lora_dgrna_shape_gated_tiled_s0.pt`, `s1.pt`, `s2.pt`).
* **Post-Training Evaluation**: Automatic execution of `eval_3seed_tiled_ensemble.py` on the held-out RME benchmark suite.
