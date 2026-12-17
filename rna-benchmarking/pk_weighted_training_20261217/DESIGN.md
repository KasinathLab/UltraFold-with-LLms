# Track B: Pseudoknot-Weighted Training & Guarded Checkpoint Selection

**Experiment directory:** `rna-benchmarking/pk_weighted_training_20261217/`
**Starting checkpoint:** **RiNALMo Broader · Output After Training · Epoch 3**
- Cluster path: `george_v3_candidate_20261203/runs/blanca/conditions/RiNALMo/output_after_training/epoch_3.pt`
- Local ODYSSEUS copy: `rna-benchmarking/casp17_nonviral_20261215/checkpoints/RiNALMo/output_after_training/epoch_3.pt`
- SHA-256: `ddd38a5cd113c6dd042656422eb5d7c9845f77ba52972190c0da4d259cbf72ed`

---

## 1. Plain-Language Goal & Why Past Runs Left Headroom

Think of Spyder-Fold like a two-person team drawing base pairs on an RNA strand:
- **RNAstructure (the physics prior)** is a careful rules lawyer. It is great at ordinary nested stems, but its rules **forbid pseudoknots** (crossing pairs). Whenever a real pseudoknot stem crosses another stem, RNAstructure assigns it near-zero probability (`≈ 0.0000`), which turns into a **−13.8 log-odds penalty wall** at `λ = 1.00`.
- **RiNALMo's pair head + LoRA + SHAPE adapters** are the trainable pattern-recognizers sitting on top of the locked (frozen) RiNALMo backbone ("brain").

At inference time (`λ = 1.00`), Spyder-Fold adds the two scores together before `sigmoid`:
`fused_logit = head_logit + λ × prior_log_odds`

Three facts from earlier experiments explain why our current frozen checkpoint misses most pseudoknots — and how to fix it safely:

1. **Standard `train_broader.py` never trained against the −13.8 wall.**
   - **RiNALMo Broader · Output After Training** trained with flat `BCEWithLogitsLoss(pos_weight = 50)` on the unfused neural head alone (`λ = 0.00`). A confident head logit of `+1.5` gave near-zero training loss, so training stopped pushing — yet at inference `+1.5 + (−13.8) = −12.3` (`probability ≈ 0.000004`), completely erasing the pseudoknot.
   - Epoch selection used whole-structure F1 alone, ignoring Verified PK F1 (where a pair counts only if its exact crossing partner is also right) and False-Call Rate (fraction of nested RNAs with any fake crossing).
2. **Naive `Output During Training` broke the rest of the structure.**
   - Putting `BCEWithLogitsLoss(pos_weight = 50)` on fused logits for *every* pair pushed the whole neural head upward indiscriminately. On Broader calibration (3,124 RNAs, **Greedy** `λ = 1.00`), **RiNALMo Broader · Output During Training · Epoch 3** raised Verified PK F1 (`0.0522 → 0.2201`), but dropped Whole F1 (`0.6965 → 0.6623`) and blew up False Calls (`17.41% → 65.08%`).
3. **`pk_matched_training_v2` proved targeted fused-logit training works, but starved the positive signal.**
   - It improved Broader confirmation (**Greedy**): Whole F1 `0.6881 → 0.6894`, Verified PK F1 `0.0629 → 0.0967`, False Calls `18.84% → 5.88%`.
   - **Why gains stalled and failed to transfer to T1 (`0.1010 → 0.0902`) or 299 3D extras (`0.0484 → 0.0504`):**
     - **Tiny, synthetic-heavy positive pool:** Only `823` PK+ RNAs (`evidence_type == "2_probing_model"`), of which `793 / 823` (`96.4%`) were short synthetic `das_openknot_scoring` constructs (`821` Tier S, `2` Tier M, `0` Tier L/XL).
     - **10× stick-over-carrot imbalance:** It applied weight `0.05` on `823` PK+ RNAs versus weight `0.10` (2× stronger) on `4,096` nested RNAs (5× more steps) — turning the run mainly into a crossing suppressor.
     - **Unfocused positive gradient:** Averaging across all crossing pairs wasted half the positive gradient on the major stem that RNAstructure already got right, diluting the push on the physics-suppressed minor arm.
4. **Track A (`pk_four_outputs_20261217`) proved the frozen neural head already sees real pseudoknots.**
   - Dropping physics at inference (`λ = 0.00`) recovered **417 / 745** physics-suppressed calibration crossing pairs (lifting Verified PK F1 from `0.0522 → 0.2874`) and **20 / 21** verified PK pairs on CASP17 `R2307` (`Whole F1 = 0.9367`), where RNAstructure's `−13.8` wall had erased all 21 pairs at `λ = 1.00`.

**Track B Hypothesis:** If we give the adapters a **diverse, family-capped, stem-clean natural + probing PK+ pool** with a **partner/stem-coupled fused-logit carrot** balanced 1:1 against **strictly label-hygienic trusted nested controls**, and pick checkpoints with a **guarded composite score**, the model will learn to clear the `−13.8` wall *only* on real pseudoknots — raising Verified PK F1 across **Greedy**, **Prune + Rescue**, and **Top 4** without hurting Whole F1 or inflating False Calls.

---

## 2. Local Data & Label-Quality Audit (`Broader + Predicted Structures`)

Audited locally from `v3_candidate/train.jsonl.gz` (`112,833` RNAs, SHA-256 `54df794e...`), `v3_candidate/validation.jsonl.gz` (`5,942` RNAs, SHA-256 `b666f460...`), and `v3_source/16_training_v3/train_v3.tsv.gz` (SHA-256 `23b7a72e...`) via `audit_broader_labels.py` → `data_audit.json`.

*(Note: `1_atomic` structures were excluded during `v3_candidate` export for uncertified observation masks, and all `unknown_positions` rows were excluded, so `label_mask_present_rows = 0` in `v3_candidate`. Our code still enforces `label_mask` / `score_mask` masking everywhere for full compatibility with partially observed 3D datasets.)*

### 2.1 Training Corpus Breakdown by Evidence Type (`112,833` RNAs)

| Evidence Type | Total RNAs | PK+ (Visible) | Unique PK Families | Clean Stem ≥ 2 PK+ RNAs | Nested RNAs | Nested w/ Alt-Struct PK | Isolated-1bp PK Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2_probing_model` | 35,161 | 823 (823) | 453 | 823 | 34,338 | 2 | 1.0% (8 / 823) |
| `2b_probing_projected` | 286 | 0 (0) | 0 | 0 | 286 | 0 | — |
| `2c_probing_filtered_prediction` | 2,528 | 353 (353) | 280 | 149 | 2,175 | 0 | **77.6%** (274 / 353) |
| `3_comparative` | 42,100 | 8,898 (8,896) | 228 | 8,681 | 33,202 | **469** | 29.7% (2,644 / 8,898) |
| `3b_comparative_predicted` | 32,758 | 1,282 (1,282) | 8 | 1,047 | 31,476 | **200** | 23.7% (304 / 1,282) |
| **Total** | **112,833** | **11,356 (11,354)** | — | **10,700** | **101,477** | **671** | — |

### 2.2 Detailed PK+ Quality & Family Concentration (`3_comparative` vs `2_probing_model`)

| Evidence · `pk_weight_class` | Visible PK+ RNAs | Clean Canonical Stem ≥ 2 RNAs | Unique Families | Length Tiers (Clean) | Largest Single Family |
|---|---:|---:|---:|---|---|
| `2_probing_model` · `pk_unassessed` | 823 | 823 | 453 | S: 821, M: 2 | 15 RNAs (well-spread; 96% OpenKnot) |
| `3_comparative` · `pk_strong` (all Rfam pairs covary) | 3,354 | 3,314 | 24 | S: 3,010, M: 266, L: 38 | **`clan:CL00120` = 1,731 (51.6%)** |
| `3_comparative` · `pk_partial` (some pairs covary) | 325 | 324 | 14 | S: 133, M: 133, L: 58 | `fam:RF03087` = 158 (48.6%) |
| `3_comparative` · `pk_unassessed` (ZWD/bpRNA/CRW2/CobraLab) | 5,090 | 4,923 | 200 | S: 4,186, M: 622, L: 70, XL: 45 | **`name:ragath_2_hdv` = 1,141 (22.4%)** |
| `3_comparative` · `pk_annotation_only` *(excluded from carrot)* | 127 | 120 | 12 | S: 120 | `fam:RF04188` = 62 |
| `2c_probing_filtered_prediction` *(excluded: 77.6% 1-bp noise)* | 353 | 149 | 144 | S: 149 | `clan:CL00001` = 50 |
| `3b_comparative_predicted` *(excluded: CM projections, 8 fams)* | 1,282 | 1,047 | 8 | S: 986, M: 61 | `name:rna_ii` = 649 |

### 2.3 Label-Hygiene Audit & Rules (Strictly Enforced in `build_hygiene_manifest.py`)

Our audit uncovered four critical label-hygiene pitfalls and locks explicit rules against every one:

1. **NEVER apply hard-negative crossing penalties (stick) to comparative or projected nested RNAs.**
   - `3_comparative` (`33,202` nested) and `3b_comparative_predicted` (`31,476` nested) contain `669` sequences where another database record for the exact same RNA *does* have a pseudoknot (`has_crossing_any_structure == True`), and covariance-model projections systematically omit unannotated crossings.
   - `2b_probing_projected` and `2c_probing_filtered_prediction` are also banned from stick penalties.
   - **Result:** All comparative/projected nested RNAs receive **base BCE only (`stick = 0.0`)**.
2. **Distinguish Tier-1 (PK-capable probing) from Tier-2 (individual probing-guided nested folders) among `2_probing_model` nested controls.**
   - **Tier 1 (`1,016` clean RNAs, stick multiplier `1.00`):** Sources that demonstrably annotate pseudoknots (`das_openknot_scoring`, `das_eternabench`) with `has_pk == False`, `has_crossing_any_structure == False`, non-viral, fully observed. Highest confidence that no pseudoknot is present.
   - **Tier 2 (`33,207` clean RNAs, stick multiplier `0.60`):** Individual DMS/SHAPE-guided folds (`prb_rouskin_efold_train`, `prb_incarnato_mtx_zhang2026`, `prb_incarnato_ensembles_borovska2025`, etc.). Because those pipelines use nested MFE folding (0 PKs across 33,207 rows), we apply a gentler `0.60` multiplier — while **length-stratifying** `200 M + 200 L + 200 XL` controls so long RNAs (`> 600 nt`, where baseline calibration False Calls are `100%`) still receive direct false-crossing restraint.
3. **Exclude 99 residual viral-named rows caught during audit.**
   - Word-boundary screening on `source_id` and `source_record_id` caught `99` viral sequences that bypassed the earlier regex (`78` `prb_incarnato_sars2_manfredonia2020`, `10` `prb_supp_shapemap_siegfried2014:HIV_2014_*`, `8` `prb_pyle_hcv`, `1` `prb_rouskin_search_map:sars2_*`, `2` `pk_cobralab:*HCV*`), while preserving all `archiveII` and *Haemophilus influenzae* rows. All `99` are excluded from the 16,384-RNA schedule.
4. **Family-cap PK+ positives (`cap = 75` per `family_group`) and filter to canonical `≥ 2 bp` crossing stems.**
   - Without capping, `clan:CL00120` alone would consume half of the `pk_strong` gradient. Capping at `75` per `family_group` (prioritizing `2_probing_model` → `pk_strong` → `pk_partial` → `pk_unassessed`) yields **2,864 clean PK+ RNAs across 658 distinct family groups**, spanning all four tiers (`2,487 S`, `228 M`, `121 L`, `28 XL`).

### 2.4 Locked 16,384-RNA Matched Training Schedule (`hygiene_manifest.json.gz`)

Every arm sees the **exact same 16,384 RNAs in the exact same deterministic order** (`seed = 20261217`, `order_sha256 = 53f83f1b271b2d831988d4ab1c4a7b3f8204410f9d5be81f9aff06e8f3b513e2`):

| Role | Selected RNAs | Aux Multiplier | Tier Breakdown (S / M / L / XL) | Loss Applied in PK Arms |
|---|---:|---:|---|---|
| `carrot_probing` (`2_probing_model`) | 820 | 1.00 | S + M | Base BCE + Carrot |
| `carrot_comp_strong` (`3_comparative` all-covary) | 857 | 1.00 | S + M + L | Base BCE + Carrot |
| `carrot_comp_partial` (`3_comparative` partial-covary) | 133 | 0.80 | S + M + L | Base BCE + Carrot |
| `carrot_comp_unassessed` (`3_comparative` ZWD/curated) | 1,054 | 0.75 | S + M + L + XL | Base BCE + Carrot |
| **Total Carrot (PK+)** | **2,864** | — | **2,487 / 228 / 121 / 28** | **658 unique families** |
| `stick_tier1_pk_capable` | 1,016 | 1.00 | S + M | Base BCE + Stick |
| `stick_tier2_probing_nested` (length-stratified) | 1,848 | 0.60 | 1,248 / 200 / 200 / 200 | Base BCE + Stick |
| **Total Stick (Trusted Nested)** | **2,864** | — | **2,264 / 200 / 200 / 200** | **1 : 1 ratio with PK+** |
| `background_bce_only` (non-viral Broader draw) | 10,656 | 0.00 | 10,156 / 201 / 91 / 208 | Base BCE only (Whole-F1 anchor) |
| **Grand Total** | **16,384** | — | **14,907 / 629 / 412 / 436** | **Checkpoints: 4k, 8k, 12k, 16k** |

---

## 3. Balanced "Carrot + Stick" Loss (`pk_weighted_loss.py`)

For each active window `(a, b)` of an RNA (using the exact same `≤ 1022` full-window / `1000`-nt stride-`512` sliding-window scheme and inverse-overlap `coverage` normalization as `train_broader.py`):

1. **Base Whole-Structure Anchor (`L_base`):**
   - Exact window-masked `BCEWithLogitsLoss(head_logits[mask], y, pos_weight = 50)` divided by overlap `coverage` and normalized by `count_nonzero(coverage)`.
   - Kept on unfused `head_logits` so ordinary nested stems stay well-calibrated across `λ = 1.00`, `0.25`, and `0.00`.
2. **Partner / Stem-Coupled Positive Crossing Carrot (`L_carrot`, on `carrot_*` roles only):**
   - Compute `fused_100 = head_logits + log(p_clip) − log(1 − p_clip)` (`eps = 1e-6`).
   - Extract canonical, observed, stem-supported (`≥ 2 bp` on BOTH crossing arms) crossing pairs `P_pos` and crossing stem-pairs `(S_u, S_v)`.
   - **Pair margin term:** `L_pair = sum_{p ∈ P_pos} softplus(m_pos − fused_100[p]) / coverage[p] / |P_pos|`.
   - **Stem-coupled bottleneck term:** For each crossing stem-pair `(S_u, S_v)`, compute stem means `s_u`, `s_v` and smooth lower bound `bottleneck = −τ × logsumexp([−s_u / τ, −s_v / τ])` (`τ = 1.0`), then `L_couple = sum softplus(m_pos − bottleneck) / couple_coverage / |couples|`.
     - *Intuition:* Verified PK F1 only awards credit when **both** crossing arms pass `0.50`. When RNAstructure already gives Stem A `+4.0` while crushing Stem B at `−12.0`, `bottleneck ≈ −12.0`, concentrating the gradient directly onto the suppressed minor arm instead of wasting half the update on the easy arm.
   - `L_carrot = w_pos × role_multiplier × ((1 − c) × L_pair + c × L_couple)` (with `c = 0.50`, `m_pos = 1.00`).
3. **Dual-Regime Hard-Negative Crossing Stick (`L_stick`, on fully observed `stick_*` roles only):**
   - Build exact crossing-competitor mask `hard = crossing_negative_mask(anchors) & window_mask & (gold == 0)` — pairs that would form a false crossing with a true observed stem. True stems are never penalized.
   - Take the top `K = 16` highest-scoring hard-negative crossings at **two physics regimes**:
     - `λ = 1.00`: `L_stick_100 = mean(softplus(topk(fused_100[hard], 16) + 1.50)) / num_windows` (protects **Greedy** `λ = 1.00`).
     - `λ = 0.25`: `L_stick_025 = mean(softplus(topk(fused_025[hard], 16) + 1.00)) / num_windows` (protects **Prune + Rescue** and **Top 4 Output 3** from mid-logit false rescues).
   - `L_stick = role_multiplier × (w_neg_100 × L_stick_100 + w_neg_025 × L_stick_025)`.

### Matched Experiment Arms

All arms share identical starting weights (**RiNALMo Broader · Output After Training · Epoch 3**), identical 16,384-RNA order, identical frozen backbone (only LoRA, pair head, early/late SHAPE adapters train), identical `AdamW` (`weight_decay = 0.01`, `clip_grad_norm = 1.0`), and identical LR schedule (`500`-step linear warmup to `lr_lora = 5e-6`, `lr_head = 1.5e-5` → cosine decay to `20%` of peak):

| Arm | `w_pos` | `pos_margin` | `couple_fraction` | `w_neg_100` | `w_neg_025` | Purpose |
|---|---:|---:|---:|---:|---:|---|
| **`control`** | `0.00` | — | — | `0.00` | `0.00` | Matched control: isolates pure effect of PK loss vs extra steps |
| **`pk_balanced`** | `0.25` | `1.00` | `0.50` | `0.15` | `0.04` | Primary balanced carrot + stick arm (~1.8:1 carrot-to-stick pressure) |
| **`pk_strong_carrot`** | `0.45` | `1.25` | `0.55` | `0.15` | `0.05` | Higher-recall carrot arm testing upper Verified PK F1 headroom |

---

## 4. PK-Aware Validation Scoring & Checkpoint Selection (`selection_metric.py`)

### 4.1 Split Discipline & Panel Firewall
- **Calibration (`3,124` Broader validation RNAs; `217` PK+, `2,907` PK−; `group_half == 0`):** Used to score checkpoints at steps `4,096 / 8,192 / 12,288 / 16,384` and lock **one** winning checkpoint (or `RETAIN_BASELINE`).
- **Confirmation (`2,818` Broader validation RNAs; `217` PK+, `2,601` PK−; `group_half == 1`, split-group disjoint):** Opened **once** after calibration lock, with 2,000 paired split-group bootstrap 95% confidence intervals.
- **Strictly out of tuning:** Weeks (`21` RNAs), `T1` / `T2`, `299` 3D extras, `17` long positives, and `CASP17` are NEVER inspected during training or checkpoint selection. They are evaluated only as frozen transfer panels *after* confirmation passes.

### 4.2 Guarded Composite Selection Rule (Locked Before Confirmation)

Every checkpoint runs a **single forward pass** per RNA producing `P(λ = 1.00)`, `P(λ = 0.25)`, and `P(λ = 0.00)`, scoring **Greedy (`λ = 1.00`)**, **Prune + Rescue (`[0.25, 3, 0.90]`)**, and **Top 4** (`output_1_nested_safe`, `output_2_balanced_primary`, `output_3_pk_sensitive`, `output_4_neural_led`, always reporting Rank-1 separately from Oracle Best-of-4).

Primary checkpoint locking uses **Greedy (`λ = 1.00`)** (the Measured SHAPE default and direct readout of fused-logit improvement), with **Prune + Rescue** and **Top 4** logged side by side.

Let `B = (W_0, P_0, F_0)` be frozen **RiNALMo Broader · Output After Training · Epoch 3 · Greedy** on Calibration (`W_0 = 0.6965`, `P_0 = 0.0522`, `F_0 = 17.41%`). A candidate checkpoint `C = (W, P, F)` must clear **all 5 hard guardrails**:

1. **Whole-Structure F1 Guard:** `W ≥ W_0 − 0.005` (tighter than the old `0.01` budget; protects global accuracy while tolerating tiny noise).
2. **False-Call Guard:** `F ≤ F_0` (**zero** permitted increase in false-call rate above frozen baseline).
3. **Minimum Verified PK Gain Guard:** `P ≥ P_0 + 0.010` (must earn at least `+0.010` Verified PK F1).
4. **Long-RNA Sanity Guard:** Medium + Long + XL (`> 300 nt`) Whole F1 must stay within `0.015` of baseline (`W_med+ ≥ W_med+_0 − 0.015`).
5. **Beats Matched Control Guard:** `P > P_control_best` (proves the PK gain comes from PK-weighted training, not extra steps alone).

Eligible checkpoints are ranked by the **Guarded Composite Score**:
`Composite(C) = W + 0.50 × P − 0.15 × F`

- Frozen baseline (`0.6965 / 0.0522 / 17.41%`) scores `0.6965`.
- `Output During Training` (`0.6623 / 0.2201 / 65.08%`) is rejected by Gates 1 & 2 (and scores only `0.6747`).
- Confirmation (`2,818` RNAs) returns **`PASS`** iff `W ≥ W_0 − 0.005`, `F ≤ F_0`, `P > P_0`, AND the 95% paired split-group bootstrap interval for `ΔVerified PK F1` lies strictly above `0.0`.

---

## 5. Local Verification Summary (Completed on ODYSSEUS)

Ran `rna-benchmarking/.venv/bin/python rna-benchmarking/pk_weighted_training_20261217/test_pk_weighted.py` on ODYSSEUS (`NVIDIA GeForce RTX 3090`, PyTorch `2.5.1+cu121`) — **10 / 10 tests PASSED**:
- Manifest integrity & label-hygiene audit (`16,384` steps, `2,864` PK+ / `2,864` trusted nested, 0 comparative stick rows, 0 viral rows, all 4 length tiers represented).
- Exact BCE equivalence for `control` arm.
- Carrot pushes physics-suppressed crossing pairs over the `−13.8` wall and concentrates `> 20×` more carrot gradient on the suppressed bottleneck arm than the already-satisfied major arm.
- Dual-regime stick pushes both `λ = 1.00` and `λ = 0.25` hard-negative crossings down while applying exact `0.0` stick gradient to true reference stems.
- Unobserved `label_mask == '0'` endpoints, isolated 1-bp crossings, non-canonical pairs, and `background_bce_only` rows produce exact `0.0` auxiliary loss.
- Long-RNA (`1,200 nt`) sliding-window inverse-coverage normalization verified.
- Selection guardrails & ranking verified against historical baselines and traps; confirmation group-bootstrap CIs and **Greedy / Prune + Rescue / Top 4** single-pass decoding verified.
- **Real GPU smoke test on `RiNALMo Broader · Output After Training · Epoch 3`:**
  - Strict frozen-backbone isolation verified (`grad is None` for all non-LoRA backbone weights; non-zero finite gradients on LoRA, pair head, early/late SHAPE adapters).
  - Bit-identical checkpoint save/restore replay verified.
  - 3 carrot updates lifted physics-suppressed Stem B fused logits from `−7.368 → +7.079`.
  - 3 stick updates pushed top-16 hard-negative crossing logits on a trusted nested RNA from `−2.048 → −7.152`.
- Slurm syntax (`bash -n`) and BioKEM-exclusion safety checks verified.

---

## 6. Proposed Cluster Plan & Compute Budget (STOPPED — Awaiting Vedanth's Approval)

**No Slurm jobs have been submitted.** All jobs strictly leave `blanca-biokem` free:
- **Preferred Option — Alpine (`module load slurm/alpine`, `--partition=aa100` or `--partition=al40`, `--qos=normal`, `--gres=gpu:1`):** No preemption, dedicated A100/L40 runtime already verified in `train.slurm`.
- **Fallback Option — Generic Blanca (`module load slurm/blanca`, `--account=blanca-biokem`, `--partition=blanca-curc-gpu,blanca-ivc`, `--qos=preemptable`, `--gres=gpu:a100:1`, `--exclude=<live nodes from sinfo -N -h -p blanca-biokem -o '%N'>`):** Refreshes the live BioKEM node exclusion list before every `sbatch`, verifies `hostname -s` is not in `blanca-biokem` at runtime (`exit 3`), and auto-requeues cleanly on preemption via `resume.pt` + exit `75`. *(Never mix Alpine and Blanca checkpoints within the same arm.)*

### Compute Budget Options

| Stage | GPUs / Resources | Est. Wall Time (A100) | Option A (2 Arms: `control` + `pk_balanced`) | Option B (3 Arms: + `pk_strong_carrot`) |
|---|---|---:|---:|---:|
| 1. Sync code + `hygiene_manifest.json.gz` via `alpine-connect` | Login / transfer | ~2 min | 0 GPU-h | 0 GPU-h |
| 2. Bit-identical pilot (`pilot` per arm) | 1 GPU, 32 GB RAM | ~10 min / arm | ~0.3 GPU-h | ~0.5 GPU-h |
| 3. Frozen Epoch 3 baseline calibration (`baseline_cal`, 3,124 RNAs) | 1 GPU, 32 GB RAM | ~25 min | ~0.4 GPU-h | ~0.4 GPU-h |
| 4. Matched training + 4× calibration (`train`, 16,384 steps + 12,496 evals) | 1 GPU / arm (parallel) | ~3.5–4.5 h / arm | ~8.0 GPU-h | ~12.0 GPU-h |
| 5. Calibration selection (`select`) | 1 CPU, 8 GB RAM | ~2 min | 0 GPU-h | 0 GPU-h |
| 6. One-shot confirmation (`baseline_conf` + locked winner `confirm`, 2,818 RNAs) | 1 GPU (if LOCKED) | ~45 min total | ~0.8 GPU-h | ~0.8 GPU-h |
| 7. Confirmation report (`finish`) | 1 CPU, 8 GB RAM | ~2 min | 0 GPU-h | 0 GPU-h |
| **Total Estimated Compute** | **1 GPU per job** | **~5–6 h wall clock (parallel)** | **~9.5 GPU-h** | **~13.7 GPU-h** |

### Approval Checklist for Vedanth
1. **Cluster target:** Approve **Alpine (`aa100` / `al40`)** (recommended, non-preemptable) or **Generic Blanca (`blanca-curc-gpu,blanca-ivc`, `preemptable`, live BioKEM exclusion)**?
2. **Scope:** Approve **Option B (3 arms: `control`, `pk_balanced`, `pk_strong_carrot` — ~13.7 GPU-h)** (recommended to test both balanced and stronger-carrot recall regimes in parallel) or **Option A (2 arms: `control`, `pk_balanced` — ~9.5 GPU-h)**?
3. **Gate:** Confirm you want us to proceed with `~/.local/bin/alpine-connect`, stage the code folder onto PetaLibrary (`george_v3_candidate_20261203/analysis/pk_weighted_training_20261217/code/`), and submit Stage 2 (pilots) + Stage 3 (`baseline_cal`) first before launching full training.
