# Four-Output Pseudoknot Decoder Evaluation (Frozen Broader Epoch-3 RiNALMo)

A single forward pass of the frozen Broader epoch-3 RiNALMo model (`output_after_training/epoch_3.pt`) computes window logits once and fuses them with the RNAstructure physics prior at multiple weights λ to emit four complementary, clearly labeled structures without retraining.

---

## 1. Calibration-Locked Four-Output Recipe

The 4-output recipe was chosen and locked strictly on the **3,124-RNA Broader calibration split** (`217` pseudoknot-positive, `2,907` pseudoknot-negative) before opening confirmation or local transfer panels.

| Slot | Label | Decoding Rule | Role |
|---|---|---|---|
| Output 1 | `output_1_nested_safe` | Exact DP maximum-cardinality non-crossing subset of greedy `λ = 1.00` pairs | Conservative nested reference (0.00% false crossings) |
| **Output 2 (Rank-1)** | `output_2_balanced_primary` | Locked prune + rescue `[0.25, 3, 0.90]` (prune isolated crossings `< 0.90` at `λ = 1.00`; rescue compatible crossing stems ≥ 3 bp from `λ = 0.25`) | **Primary default fold** |
| Output 3 | `output_3_pk_sensitive` | Greedy crossing decode (`threshold = 0.50`, `min_sep = 4`) at `λ = 0.25` | High-sensitivity fold that resolves physics-locked endpoint conflicts |
| Output 4 | `output_4_neural_led` | Greedy crossing decode (`threshold = 0.50`, `min_sep = 4`) at `λ = 0.00` | Pure neural-head fold immune to `−13.8` non-crossing prior log-odds |

Source receipt: [calibration_lock.json](calibration_lock.json), implemented in [four_output_decoder.py](four_output_decoder.py).

---

## 2. Broader Calibration (3,124 RNAs; 217 PK+, 2,907 PK−)

### 2.1 Rank-1 Primary vs Individual Outputs vs Best-of-4 (Oracle)

**Evaluation hygiene:** Rank-1 (`output_2_balanced_primary`) is always reported separately from Best-of-4 (Oracle ensemble). Never compare Best-of-4 against single-output Top-1 baselines.

| Grouping / Output | Whole-Structure F1 | Verified PK F1 | PK+ RNAs Hit | PK Precision | PK Recall | Verified PK Pairs | False-Call Rate (PK−) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `λ = 1.00` greedy (Top-1) | 0.6965 | 0.0522 | 14 / 217 (6.5%) | 0.007 | 0.045 | 154 / 3,444 | 17.41% (506 / 2,907) |
| Output 1 (`nested_safe`) | 0.6965 | 0.0000 | 0 / 217 (0.0%) | 0.000 | 0.000 | 0 / 3,444 | **0.00%** (0 / 2,907) |
| **Output 2 (`balanced_primary`, Rank-1)** | **0.6981** | **0.1399** | **40 / 217 (18.4%)** | **0.027** | **0.137** | **471 / 3,444** | **14.79%** (430 / 2,907) |
| Output 3 (`pk_sensitive`, `λ = 0.25`) | 0.7072 | 0.2384 | 75 / 217 (34.6%) | 0.017 | 0.241 | 831 / 3,444 | 33.71% (980 / 2,907) |
| Output 4 (`neural_led`, `λ = 0.00`) | 0.6838 | 0.2874 | 102 / 217 (47.0%) | 0.011 | 0.344 | 1,186 / 3,444 | 54.45% (1,583 / 2,907) |
| **Best-of-4 Oracle (per-metric max)** | **0.7352** | **0.3159** | **102 / 217 (47.0%)** | — | **0.347** | **1,196 / 3,444** | Any-of-4: 56.31% (1,637) · ≥2-of-4: 32.65% (949) |
| Best-of-4 Oracle (selected by Whole F1) | 0.7352 | 0.2866 | — | — | — | — | — |

Key calibration takeaways:
- **745 flagged-pair recovery:** Among the 745 reference crossing pairs that cleared `0.50` in the neural head (`λ = 0.00`) and dropped below `0.50` at full fusion (`λ = 1.00`), verified partner recovery rises from **0 / 745** (baseline) → **102 / 745** (Output 2) → **219 / 745** (Output 3) → **417 / 745** (Output 4), with a **419 / 745 (56.2%)** union across the 4 outputs.
- **Per-RNA complementarity:** On Whole-Structure F1, Output 3 (`w = 0.25`) strictly beats Rank-1 on **1,038 / 3,124 (33.2%)** RNAs, Output 4 (`w = 0.00`) strictly beats Rank-1 on **925 / 3,124 (29.6%)** RNAs, and Output 1 (`nested_safe`) strictly beats Rank-1 on **306 / 3,124 (9.8%)** RNAs (eliminating all false crossings on nested targets while matching `λ = 1.00` Whole F1: `0.696478` vs `0.696466`). On Verified PK F1 across the 217 PK+ RNAs, Output 4 strictly beats Rank-1 on **75 / 217** and Output 3 strictly beats Rank-1 on **48 / 217**.
- **Recoverable calibration diversity (3,124 RNAs):** In the archived calibration pair sets, `prune90` vs `locked` (`Output 2`) is **92.7% identical** (mean Jaccard `0.9937`) while still leaving `12.32%` false calls. Choosing `nested_dp` as Output 1 eliminates false calls completely (`0.00%`) and lowers identity with Output 2 to **83.3%** (mean Jaccard `0.9824`).

### 2.2 Length-Tier Breakdown on Calibration

| Tier | RNAs (PK+ / PK−) | Rank-1 Whole F1 | Oracle Max Whole F1 | Rank-1 VerPK F1 | Oracle Max VerPK F1 | Rank-1 False Calls | Any-of-4 False Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| S (≤ 300 nt) | 2,962 (213 / 2,749) | 0.7148 | 0.7534 | 0.1426 | 0.3210 | 10.91% | 53.80% |
| M (301–600 nt) | 71 (4 / 67) | 0.4154 | 0.4306 | 0.0000 | 0.0420 | 58.21% | 100.00% |
| L (601–1,000 nt) | 21 (0 / 21) | 0.3048 | 0.3169 | — | — | 100.00% | 100.00% |
| XL (> 1,000 nt) | 70 (0 / 70) | 0.3950 | 0.3995 | — | — | 100.00% | 100.00% |

On Tiers L and XL (> 600 nt), unconstrained crossing decoders emit at least one crossing on 100% of negative controls, making a guaranteed non-crossing Output 1 especially valuable for long RNAs.

### 2.3 Calibration Candidate Ensemble Sweep

| Candidate 4-Output Combination | Rank-1 Whole F1 | Rank-1 VerPK F1 | Rank-1 FC | Oracle Max Whole F1 | Oracle Max VerPK F1 | PK+ Hit | Any-of-4 FC | ≥2-of-4 FC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`[nested_dp, locked, w_0.25, w_0.00]` (Locked)** | **0.6981** | **0.1399** | **14.79%** | **0.7352** | **0.3159** | **102 / 217** | 56.31% | 32.65% |
| `[nested_dp, locked, rescue_0.25_s2, w_0.00]` | 0.6981 | 0.1399 | 14.79% | 0.7317 | 0.3092 | 102 / 217 | 55.87% | 21.43% |
| `[nested_dp, locked, fusion_0.75_0.001, w_0.00]` | 0.6981 | 0.1399 | 14.79% | 0.7326 | 0.3119 | 102 / 217 | 56.17% | 22.60% |
| `[nested_dp, locked, w_0.50, w_0.25]` | 0.6981 | 0.1399 | 14.79% | 0.7241 | 0.2437 | 75 / 217 | 35.05% | 24.22% |
| `[prune_0.90, locked, w_0.25, w_0.00]` | 0.6981 | 0.1399 | 14.79% | 0.7339 | 0.3162 | 102 / 217 | 56.31% | 32.82% |
| `[combined_pages, locked, w_0.25, w_0.00]` | 0.6981 | 0.1399 | 14.79% | 0.7351 | 0.3168 | 102 / 217 | 56.31% | 32.82% |
| `[stems, locked, w_0.25, w_0.00]` | 0.6981 | 0.1399 | 14.79% | 0.7344 | 0.3159 | 102 / 217 | 56.31% | 32.85% |
| `[nested_dp, w_1.00, w_0.25, w_0.00]` | 0.6965 | 0.0522 | 17.41% | 0.7351 | 0.3144 | 102 / 217 | 56.55% | 32.82% |

Dropping `w_0.00` (e.g., `[w_0.50, w_0.25]`) lowers `Any-of-4 FC` from `56.31%` to `35.05%`, at the cost of losing `27 / 102` PK+ RNAs and dropping Oracle Max VerPK F1 from `0.3159` to `0.2437`. Replacing `w_0.25` with `rescue_0.25_s2` (which keeps `λ = 1.00` endpoints locked) lowers `≥2-of-4 FC` (`32.65% → 21.43%`) but sacrifices Oracle Whole F1 (`0.7352 → 0.7317`) and Oracle VerPK F1 (`0.3159 → 0.3092`).

---

## 3. Broader Confirmation (2,818 RNAs) & Archived Transfer (T1, T2)

The saved `pk_prune_rescue_v1/per_rna_results.tar.gz` archive stores full predictions on Confirmation (`2,818` RNAs; `217` PK+, `2,601` PK−) and Transfer (`T1`, `T2`, `Weeks21_measured`) for `Original (λ = 1.00)` and `Output 2 (locked)`, allowing exact evaluation of **Output 1** and **Output 2** (receipt: [confirmation_and_transfer_archived.json](confirmation_and_transfer_archived.json)). Full 4-output evaluation on Confirmation and T1/T2 requires running Outputs 3 (`λ = 0.25`) and 4 (`λ = 0.00`) against the Broader feature cache on Blanca/Alpine, because `pk_physics_weight_v1` stopped after calibration.

| Panel | Configuration | Whole-Structure F1 | Verified PK F1 | PK+ Hit | False-Call Rate |
|---|---|---:|---:|---:|---:|
| Confirmation (`2,818` RNAs; `217` PK+) | Baseline `λ = 1.00` greedy | 0.6881 | 0.0629 | 21 / 217 | 18.84% (490 / 2,601) |
| Confirmation | Output 1 (`nested_safe`) | 0.6876 | 0.0000 | 0 / 217 | **0.00%** (0 / 2,601) |
| Confirmation | **Output 2 (`balanced_primary`, Rank-1)** | **0.6892** | **0.1029** | **32 / 217** | **16.34%** (425 / 2,601) |
| T1 (`247` RNAs; `134` paired; `39` PK+) | Baseline `λ = 1.00` greedy | 0.5786 | 0.1010 | 6 / 39 | 8.17% |
| T1 | Output 1 (`nested_safe`) | 0.5767 | 0.0000 | 0 / 39 | **0.00%** |
| T1 | Output 2 (`balanced_primary`, Rank-1) | 0.5757 | **0.1037** | 6 / 39 | **3.85%** |
| T2 (`11` RNAs; `7` PK+) | Baseline / Output 1 / Output 2 | 0.6861 | 0.0000 | 0 / 7 | 0.00% |

Confirmation paired 95% group-bootstrap intervals:
- **Output 2 vs Baseline:** Whole Δ `[+0.0004, +0.0018]`, VerPK Δ `[+0.0118, +0.0723]`, False-call Δ `[−3.61, −1.47]` percentage points.
- **Output 1 vs Baseline:** Whole Δ `[−0.0015, +0.0004]` (within 0.0015 of baseline while removing `18.84` percentage points of false calls, CI `[−20.96, −16.80]`).
- **Confirmation diversity (Outputs 1 & 2):** Output 1 vs Output 2 mean Jaccard `0.9823` (`2,314 / 2,818` = `82.1%` identical).

---

## 4. Descriptive Local Panels (ODYSSEUS Single-Pass GPU)

All local evaluations ran the locked 4-output decoder in a **single forward pass** per RNA on ODYSSEUS (`RTX 3090`) using the saved `epoch_3.pt` checkpoint and verified **bit-for-bit replay parity** against `casp17_nonviral_20261215/scores.json`, `pk_prune_rescue_v1/transfer.json` (`Weeks21_measured`), and `nucleo_weeks_20261215/scores.json` (`Nucleo Rank-1`). Receipt: [local_panels_eval.json](local_panels_eval.json).

### 4.1 CASP17 Nonviral Designs (3 Targets, 100 nt, 96 Observed Positions, RNet)

| Method / View | Whole-Structure F1 | Verified PK F1 | Verified PK Pairs | PK+ Targets Hit |
|---|---:|---:|---:|---:|
| **Rank-1 Comparison** | | | | |
| Nucleo Frozen Rank-1 (MSA/templates allowed) | **0.8698** | **0.5812** | **34 / 58** | **2 / 3** (`R2304`: 15/18, `R2306`: 19/19, `R2307`: 0/21) |
| Spyder-Fold Output 2 (`balanced_primary`, Rank-1, RNet) | 0.8477 | 0.0000 | 0 / 58 | 0 / 3 |
| **Spyder-Fold 4-Output Breakdown & Oracle** | | | | |
| Output 1 (`nested_safe`) / Output 2 (`Rank-1`) | 0.8477 | 0.0000 | 0 / 58 | 0 / 3 |
| Output 3 (`pk_sensitive`, `λ = 0.25`) | 0.8322 | 0.0000 | 0 / 58 | 0 / 3 |
| Output 4 (`neural_led`, `λ = 0.00`) | 0.8280 | **0.2899** | **20 / 58** | **1 / 3** (`R2307`: **20 / 21**, Whole `0.9367`, VerPK `0.8696`) |
| **Best-of-4 Oracle** | **0.8627** | **0.2899** | **20 / 58** | **1 / 3** (mean distinct outputs: `2.67 / 4`) |

Diagnostic finding on CASP17:
- On `R2307` (where Nucleo Frozen recovered `0 / 21` crossing pairs), **Output 4 (`λ = 0.00`) recovered `20 / 21` verified PK pairs** (`0.9367` Whole F1). The neural head assigned `P(0.00) = 0.7520–0.8169` to `(36,61)..(39,58)`, whereas RNAstructure gave `prior = 0.0000` (clamped log-odds `−13.8`), pulling `P(0.25)` down to `0.0875–0.1236` and `P(1.00)` to `0.0000`.
- On `R2304`, Output 4 predicted the crossing helix `[(36, 61), (37, 60), (39, 58)]` (`P(0.00) = 0.495–0.656`), shifted by 1 nt from the crystal bulge pairs `[(36, 60), (37, 59), (38, 58)]` (`context PK F1 = 0.778`, `0` exact verified).

### 4.2 Weeks17 Short (≤ 600 nt; 17 RNAs, 6 PK+, 11 PK−) — Head-to-Head vs Nucleo 5 Diffusion Samples

Both Rank-1 and multi-sample Oracle views use the exact same FR3D canonical cis Watson–Crick + GU filter (`observed` positions from Nucleo Rank-1 CIFs, `min_sep = 4`). Note that FR3D annotates all 3D cWW/GU contacts in Nucleo structures, contributing to Nucleo's higher crossing call rate on nested references.

#### Top-1 / Rank-1 Comparison (Fair Single-Structure Baseline)

| Method and Input (Rank-1) | Whole-Structure F1 | Verified PK F1 | PK+ Hit | Verified PK Pairs | False-Call Rate (PK−) |
|---|---:|---:|---:|---:|---:|
| Nucleo post-CASP Rank-1 (by pLDDT, sequence) | 0.9138 | **0.7541** | **6 / 6** | **116 / 126** | 63.64% (7 / 11) |
| Spyder-Fold RNet Rank-1 (`Output 2`) | 0.8490 | 0.0000 | 0 / 6 | 0 / 126 | **9.09%** (1 / 11) |
| **Spyder-Fold Measured-SHAPE Rank-1 (`Output 2`)** | **0.9205** | 0.4709 | 3 / 6 | 33 / 126 | 18.18% (2 / 11) |

#### Multi-Sample / Multi-Output Oracle Comparison (Fair Best-of-K Comparison)

| Ensemble (Best-of-K Oracle) | Mean Distinct Structures | Oracle Max Whole F1 | Oracle Max VerPK F1 | Best-Whole VerPK F1 | PK+ Hit | Pooled Best PK Pairs | False-Call Rate (Any / ≥2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nucleo Best-of-5 (5 diffusion samples) | 2.47 / 5 (7/17 all identical) | 0.9207 | **0.7664** | **0.7664** | **6 / 6** | **117 / 126** | 72.73% / 72.73% |
| Spyder-Fold RNet Best-of-4 | **2.88 / 4** (Jaccard 0.70–0.85) | 0.9040 | 0.4704 | 0.4119 | 4 / 6 | 48 / 126 | **63.64%** / **45.45%** |
| **Spyder-Fold Measured-SHAPE Best-of-4** | 2.65 / 4 | **0.9289** | 0.6138 | 0.5934 | 4 / 6 | 70 / 126 | **63.64%** / **45.45%** |

Individual Spyder-Fold outputs on Weeks17 Short:
- **RNet-from-sequence:** Output 1 `0.8444 / 0.0000 / 0% FC` · Output 2 `0.8490 / 0.0000 / 9.09% FC` · Output 3 (`λ=0.25`) `0.8804 / 0.4530 / 45.45% FC` (`39/126`, `4/6`) · Output 4 (`λ=0.00`) `0.8329 / 0.4214 / 63.64% FC` (`48/126`, `4/6`).
- **Measured-SHAPE:** Output 1 `0.9111 / 0.0000 / 0% FC` · Output 2 `0.9205 / 0.4709 / 18.18% FC` (`33/126`, `3/6`) · Output 3 (`λ=0.25`) `0.8984 / 0.5856 / 45.45% FC` (`67/126`, `4/6`) · Output 4 (`λ=0.00`) `0.8524 / 0.4735 / 63.64% FC` (`70/126`, `4/6`).

Nucleo's 5 diffusion samples have very low structural diversity (pairwise Jaccard `0.969–0.985`, identical across all 5 samples on 7 of 17 RNAs), gaining only `+0.0069` Whole F1 from Rank-1 (`0.9138`) to Best-of-5 (`0.9207`). Spyder-Fold's 4 outputs span distinct physics regimes (mean distinct `2.88 / 4`), adding `+0.0550` Whole F1 (`0.8490 → 0.9040`) and `+0.4704` VerPK F1 (`0.0000 → 0.4704`) on RNet-from-sequence, and exceeding Nucleo Best-of-5 on Whole F1 when measured SHAPE is supplied (`0.9289` vs `0.9207`).

### 4.3 Weeks21 Full Panel (21 RNAs: 17 Short + 4 Long > 600 nt)

Nucleo errored on all 4 long RNAs (`1,474–2,904` nt), whereas Spyder-Fold completed all 21 RNAs in a single pass. Matched **SuperFold Measured-SHAPE** reference (Top-1, all 21 RNAs): Whole F1 `0.8241`, VerPK F1 `0.0000`, False Calls `0.00%`.

| Panel / Input | Baseline `λ=1.00` (W / PK / FC) | Output 1 Nested (W / PK / FC) | Output 2 Rank-1 (W / PK / FC) | Output 3 `λ=0.25` (W / PK / FC) | Output 4 `λ=0.00` (W / PK / FC) | Oracle Best-of-4 (maxW / maxPK / AnyFC) |
|---|---|---|---|---|---|---|
| **Weeks21 RNet (All 21; 10 PK+)** | 0.8345 / 0.0000 / 18.18% | 0.8313 / 0.0000 / **0.00%** | 0.8373 / 0.0419 / 9.09% | **0.8665** / **0.3026** / 45.45% | 0.8006 / 0.2654 / 63.64% | **0.8866 / 0.3254** (117/363, 7/10) / 63.64% |
| Weeks21 RNet (Long 4; 4 PK+) | — | 0.7758 / 0.0000 / — | 0.7874 / 0.1047 (20/237) | **0.8547** / 0.1018 (45/237) | 0.8271 / 0.0655 (69/237) | **0.8547 / 0.1371** (69/237, 3/4) |
| **Weeks21 SHAPE (All 21; 10 PK+)** | **0.9077** / 0.1960 / 9.09% | 0.8977 / 0.0000 / **0.00%** | 0.9022 / 0.3416 / 18.18% | 0.8826 / **0.4082** / 45.45% | 0.8176 / 0.2951 / 63.64% | **0.9129 / 0.4414** (146/363, 7/10) / 63.64% |
| Weeks21 SHAPE (Long 4; 4 PK+) | — | 0.8411 / 0.0000 / — | 0.8445 / **0.1759** (20/237) | **0.8707** / 0.1709 (49/237) | 0.8330 / 0.0715 (76/237) | **0.8707 / 0.2140** (76/237, 3/4) |

---

## 5. Step 2 Answer — Matrix-Dependent Exploratory Ablations (Uncalibrated Prototypes)

The following variants require full pair-probability matrices `P(λ)` (unavailable in `calibration_per_rna.tar.gz` for `λ = 0.25` and `0.00`) and were tested on ODYSSEUS strictly as **uncalibrated exploratory prototypes** (not locked on calibration):

| Prototype Variant | CASP17 (W / PK / pairs) | Weeks21 RNet (W / PK / FC) | Weeks21 SHAPE (W / PK / FC) | Verdict |
|---|---|---|---|---|
| `out1_locked` (`dp_noncrossing_subset`) | 0.8477 / 0.0000 / 0/58 | 0.8313 / 0.0000 / 0.00% | 0.8977 / 0.0000 / 0.00% | Needs no full matrix |
| `out1_matrix_dp` (`dp_noncrossing_matrix`) | 0.8477 / 0.0000 / 0/58 | 0.8288 / 0.0000 / 0.00% | 0.8972 / 0.0000 / 0.00% | Nearly identical to `out1_locked` |
| `out3_locked_w025` (`greedy P_0.25`) | 0.8322 / 0.0000 / 0/58 | 0.8665 / 0.3026 / 45.45% | 0.8826 / **0.4082** / 45.45% | Locked Output 3 |
| `out3_stem2` (`crossing_stem_filter ≥ 2`) | 0.8322 / 0.0000 / 0/58 | **0.8735** / 0.3123 / 27.27% | **0.8888** / 0.3453 / 27.27% | **Promising**: cuts RNet FC by 18.2 pp |
| `out3_stem3` (`crossing_stem_filter ≥ 3`) | 0.8322 / 0.0000 / 0/58 | 0.8717 / **0.3192** / **9.09%** | 0.8845 / 0.3346 / 27.27% | Matches Rank-1 FC (`9.09%`) on RNet |
| `out4_locked_w000` (`greedy P_0.00`) | 0.8280 / 0.2899 / 20/58 | 0.8006 / 0.2654 / 63.64% | 0.8176 / 0.2951 / 63.64% | Locked Output 4 |
| **`out4_stem2` (`crossing_stem_filter ≥ 2`)** | **0.8296 / 0.3252 / 20/58** | **0.8110 / 0.2865 / 54.55%** | **0.8277 / 0.3724 / 54.55%** | **Dominates `out4_locked` across all 3 panels** |
| `out4_repel_025` (conflict-repel `P_0.25`) | 0.7670 / 0.0000 / 0/58 | 0.7699 / 0.2765 / 72.73% | 0.7868 / 0.3034 / 54.55% | Negative: hurts Whole F1, misses R2307 |
| `out4_repel_000` (conflict-repel `P_0.00`) | 0.4889 / 0.0833 / 6/58 | 0.5480 / 0.1377 / 72.73% | 0.5381 / 0.1784 / 54.55% | Negative: breaks valid stems |

Why these outcomes occurred:
1. **`crossing_stem_filter(min_support=2)` requires full matrices** (or `λ = 0.25` / `0.00` decoded pair lists, which `calibration_per_rna.tar.gz` did not store) and immediately improves `Output 4` (`out4_stem2`) on every metric across all three local panels (lifting `R2307` VerPK F1 from `0.8696 → 0.9756` by stripping one stray 1-bp crossing `(0, 26)`). For `Output 3`, `out3_stem2` cuts false calls from `45.45% → 27.27%`, though on Measured-SHAPE it dropped one 1-pair-bridged crossing (`0.4082 → 0.3453`).
2. **Conflict-repelled decoding does not fix missing pseudoknots:** As shown on CASP17 (`R2304`, `R2306`, `R2307`), missed neural pseudoknots are suppressed by RNAstructure's non-crossing `prior ≈ 0.0000` (`−13.8` log-odds), not by endpoint competition at `λ = 0.25`, while repelling endpoints at `λ = 0.00` strips valid stems because noisy `≥ 0.50` pairs touch too many nucleotides.

---

## 6. Next Steps (Cluster Policy Respected)

No Slurm or cluster jobs were submitted. If you want to promote `out3_stem2` or `out4_stem2` and complete full 4-output evaluation on Broader Confirmation (`2,818` RNAs) and Transfer (`T1`, `T2`, `299` 3D extras), the next optional step (upon your explicit approval) is a single-pass GPU inference job on **generic Blanca** (excluding all live `blanca-biokem` nodes via `sinfo -N -h -p blanca-biokem -o '%N'`) or **Alpine** over the PetaLibrary Broader cache, saving `P(1.00)`, `P(0.25)`, and `P(0.00)` decoded pairs/stem-filtered variants cleanly into `pk_four_outputs_20261217/`.
