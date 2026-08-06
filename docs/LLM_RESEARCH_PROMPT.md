# UltraFold-with-LLMs — Research Handoff: Making the RNA Language Model (RiNALMo) Better

## How to use this prompt

You are helping us improve **UltraFold-with-LLMs**, an evidence-aware RNA secondary-structure (SS) prediction engine that augments classical/physics folding with a pretrained RNA language model (RiNALMo). Below is a complete, honest account of what we built, what we benchmarked, what we tuned, and — most importantly — a contamination analysis that bounds what our headline numbers actually prove. Read all of it, then **propose concrete, prioritized improvements** to (a) the RNA language model itself, (b) its decoding/integration into UltraFold, and (c) our evaluation rigor. Where we have marked a claim `(verify)`, treat it as a hypothesis to confirm, not a fact. Prefer experiments that separate *genuine generalization* from *memorization of conserved family motifs*, since that distinction is our central open problem. Answer the consolidated questions in §10 directly.

---

## 1. Project at a glance

**What UltraFold is.** An RNA SS prediction engine that combines classical/physics folding with a pretrained RNA language model. The immediate decision driving this benchmark: **which engine should UltraFold rely on**, and under what conditions.

**The four engines compared.**

| Engine | Type | Core mechanism |
|---|---|---|
| **EternaFold** | Learned (CONTRAfold family) | CONTRAfold engine + `EternaFoldParams.v1`, MEA decode with tunable `gamma`. Folds the **whole sequence** (no windowing). |
| **RNAstructure** | Classical thermodynamics | Turner nearest-neighbor MFE (`Fold -m 1`). The engine behind the original SuperFold. |
| **RiNALMo** | RNA language model | `multimolecule/rinalmo-giga-ss`, 650M params, RoPE, FlashAttention, 1024-token context; ResNet SS head over an outer-concat pair representation; greedy max-weight matching decode. |
| (baseline variants) | — | RiNALMo **shipped** (win=150/step=30, τ=0.5) vs RiNALMo **tuned** (per-tier adaptive window, τ=0.1). |

**Verdict up front (the honest reading):** RiNALMo-tuned wins our pooled benchmark and genuinely generalizes *within conserved families*, but its lead on *novel/out-of-distribution* families is **untestable here** due to training-data contamination, and on the one harder clean family we could test (group I intron) physics edges it. A **router** (RiNALMo for conserved families, physics fallback for novel/hard RNA) is the defensible deployment.

---

## 2. What we built and benchmarked

- **Benchmark set:** a 20% **length-stratified** sample (`seed=1016`, `frac=0.20`, stratified by `(dataset, family)`) of **ArchiveII + RNAStralign**, with real dot-bracket ground truth. **n=8,224 sampled** sequences; **8,223 actually scored/aggregated** (1 failed in the tuned run: `n_failed=1`). All headline metrics are over the 8,223 scored.
- **Length tiers (nt):** short ≤150 (**n=4,633** scored; 4,634 pre-failure), medium 151–600 (n=1,364), long 601–1,200 (n=464), xl >1,200 (n=1,762). Longest = 2,968 nt (23S rRNA). (Scored total 4,633 + 1,364 + 464 + 1,762 = 8,223.)
- **Families:** tRNA, 5S/16S/23S rRNA, SRP, RNaseP, tmRNA, group I/II intron, telomerase.
- **Scoring:** pairs with `|i−j|≥4`; precision/recall/F1/MCC. **micro** = pooled over all pairs; **macro** = mean per-sequence F1. **Exact-pair match (no ±1-shift tolerance)** applied uniformly to all engines (this slightly understates every engine's F1 by ≈+0.008 vs a ±1-tolerant metric). One valid structure per engine: RiNALMo greedy max-weight matching, EternaFold MEA, RNAstructure MFE.

---

## 3. Headline results (final micro-F1, full sample, all greedy/valid)

| Engine | short | medium | long | xl | **OVERALL** | macro |
|---|---|---|---|---|---|---|
| **EternaFold (γ=2)** | 0.696 | 0.543 | 0.536 | 0.502 | **0.533** | 0.619 |
| **RNAstructure (MFE)** | 0.628 | 0.480 | 0.448 | 0.388 | **0.433** | 0.548 |
| **RiNALMo shipped (150/30, τ=0.5)** | 0.930 | 0.444 | 0.511 | 0.542 | **0.586** | 0.739 |
| **RiNALMo tuned (adaptive, τ=0.1)** | 0.935 | 0.585 | 0.550 | 0.576 | **0.622** | 0.780 |

**Honest reading.** RiNALMo-tuned is best on every tier and overall (micro 0.622, macro 0.780). But these numbers are contamination-inflated (see §6): the headline ranking conflates real folding skill with memorization of conserved family motifs the SS head saw in fine-tuning. The short-tier 0.935 in particular is dominated by tRNA/5S, which are heavily represented in training.

---

## 4. What we tuned and why

**EternaFold gamma.** Default `gamma=6` is sensitivity-skewed; F1-optimal is `gamma≈2`. Switching 6→2 gave **+0.012 overall**. (Confirmed: `benchmark_eternafold.py:85` default `--gamma="2"`; params `EternaFoldParams.v1`.)

**RiNALMo window × length crossover.** The shipped fixed 150/30 windowing is sub-optimal for medium RNA. Measured crossover:
- **short:** window-invariant → use **full single pass**.
- **medium:** prefers **win=400**.
- **long / xl:** prefer the **smallest window (≤200)** — counter-intuitively, *more* local context *hurts* long-RNA F1.
- **overlap:** barely matters (≤0.007 F1); tuned overlap = 0.75.

**RiNALMo τ (sigmoid threshold).** Default `τ=0.5` was recall-starved. Validation-tuned optimum **τ=0.1** raised held-out test micro-F1 **0.582 → 0.623**, gain concentrated in **long +0.079, xl +0.054, medium +0.034, short +0.005** — i.e. recall starvation scales with length. The RiNALMo paper instead tunes τ on validation for a balanced pairing ratio (their criterion → τ≈0.02, test 0.608). `RINALMO_TAU = 0.1` is now set in `Ultrafold.py`.

Combined (adaptive window + τ=0.1), overall micro-F1 went **0.586 (shipped) → 0.622**, with the largest single move on **medium (0.444 → 0.585, +0.141)**.

---

## 5. Current RiNALMo architecture & how it plugs into UltraFold

**Model.** `multimolecule/rinalmo-giga-ss`, 650M params, RoPE positional encoding, FlashAttention, **1024-token context**. MLM-pretrained on ~36M ncRNA (RNAcentral/Rfam/nt); **SS head fine-tuned on bpRNA-1m**. SS head = **ResNet on an outer-concat pair representation (L × L × 2560)**, sigmoid postprocess that enforces canonical-only pairs, `|i−j|≥4`, and symmetry.

**Contact-map flow inside UltraFold.** `_rinalmo_ss_contactmap(model, tokenizer, win_seq, device, reactivity, alpha, w_floor, react_veto_cut)` (`Ultrafold.py:130`) runs the model under bf16 autocast, calls `model.postprocess(...)` for **post-sigmoid pairing probabilities**, squeezes to 2-D, slices to the special-token-stripped decoded length, and symmetrizes `(cm + cm.T)/2`. An optional **evidence-aware DMS step** modulates A/C positions only (DMS is G/U-blind): either soft-shrink `w = 1 − alpha·accessibility` (floored at `w_floor`) or hard-veto (row/col → 0) above the molecule-wide 80th-pct `react_veto_cut`; G/U and no-data (−999/NaN) untouched. Per-window maps are stitched by `mainAssemble`, binarized at `τ = RINALMO_TAU`, then decoded by **greedy max-weight one-pair-per-base matching**.

**Integration knobs that matter:** `windowSize/stepSize` (currently hard-coded **150/30** in `generateAndRunPartition_rinalmo`, `Ultrafold.py:979–980` — the *shipped* wiring, not the tuned policy), overlap, `RINALMO_TAU=0.1`, `RINALMO_ALPHA`/`w_floor`/`react_veto_cut`, and greedy matching. **Step zero of "integration" is a config change, not research:** the validated adaptive-window policy is not yet wired into the assembly path even though τ already is.

---

## 6. The contamination & decontamination finding (the scientific heart)

**The leak.** The `rinalmo-giga-ss` SS head was fine-tuned on **bpRNA-1m**, which draws from the **same source DBs (CRW, tRNAdb, SRP/RNaseP DBs, Rfam, PDB)** as ArchiveII/RNAStralign, with **no dedup**. The RiNALMo paper avoids this by evaluating ArchiveII with **nine leave-one-family-out (LOFO) checkpoints** (each family scored by a model trained on the other eight); our single bpRNA checkpoint is *exactly* the leakage their protocol prevents. LOFO checkpoints: **Zenodo record 15043668** `(verify the record maps to the giga-ss LOFO set)`.

**The screen.** We screened the benchmark against bpRNA-1m (**102,318 seqs / 4,834,690 unique 15-mers**) via the `multimolecule/bprna` train split using **exact-match + k-mer containment (k=15, containment threshold 0.8)**. Committed and reproducible: `rna-benchmarking/decontamination.py` → `results_decontamination.json`.

- **Overall: 53.0% exact contamination, 67.0% near contamination.** *(regenerated and verified; saved in `results_decontamination.json` and `docs/BENCHMARK.md` §7)*
- **Per-family near-contamination:** 16S **99.9%**, SRP **100%**, tmRNA **100%**, telomerase **100%**, group II intron **100%**, RNaseP **99.5%**, 23S **85.7%**, tRNA **58.3%**, 5S **41.1%**, group I intron **12.3%**.

**Why the naive fix is wrong.** "Re-score on the clean subset" inflated RiNALMo to **0.793** — **misleading**, because contamination is **confounded with difficulty**: the 100%-contaminated families are the hard long ones. The correct control is **per-family micro-F1 on provably-unseen (near-clean) members only**.

**Decontamination control (per-family micro-F1, provably-unseen members):**

| Family | n (unseen) | RiNALMo | EternaFold | RNAstruct | Result |
|---|---|---|---|---|---|
| 5S rRNA | 1,497 | **0.900** | 0.642 | 0.574 | **RiNALMo +0.258** |
| tRNA | 818 | **0.962** | 0.789 | 0.718 | **RiNALMo +0.173** |
| group I intron | 392 | 0.576 | **0.592** | 0.545 | **EternaFold wins** |
| 6 other families | ≤3 clean each | — | — | — | **UNVERIFIABLE** (~100% contaminated) |

*(Committed and reproducible: `rna-benchmarking/decontamination.py` computes per-family micro-F1 on `near`-clean members — with a `len(clean) < 5` "too few to assess" guard, reading the committed `results_*.perseq.jsonl` — and saves `results_decontamination.json`. The figures above were regenerated and match exactly.)*

**Precise verdict.** RiNALMo's lead is **NOT pure per-sequence memorization**: it genuinely generalizes **within conserved families** (5S, tRNA: +0.17 to +0.26 over physics on sequences it provably never saw). **BUT** generalization to **novel/out-of-distribution families is untestable here** (6 families ~100% contaminated), and on the one harder clean family (group I intron) **physics edges it**. Honest determination: **RiNALMo-tuned is genuinely best on conserved ncRNA; "best engine overall" cannot be claimed for novel/hard RNA.** A **router** (RiNALMo → conserved families; physics → novel/hard) is the defensible deployment.

---

## 7. Open problems & research directions

### 7.1 Training data, contamination & honest generalization

**The gap:** we cannot currently distinguish "learns RNA folding" from "memorizes conserved family motifs," and we have **no out-of-distribution measurement at all**. Fixes ordered by cost-to-signal:

- **Run the paper's 9 LOFO checkpoints as the primary honest benchmark.** Download Zenodo 15043668 `(verify)`, score each family with the checkpoint trained on the other eight, re-pool micro/macro. Single most defensible number we can produce; converts 6 "untestable" families into honest generalization numbers; expected to *lower* RiNALMo long/xl toward physics. **Effort: S** (inference only).
- **Sequence-identity-decontaminated split + re-benchmark.** Cluster `{bpRNA-1m fine-tune} ∪ {benchmark}` with `mmseqs2 easy-cluster` (cross-check `cd-hit-est`) at 80/70/50% identity (`--min-seq-id`, `-c 0.8` coverage); drop benchmark clusters sharing a training member; report F1 stratified by max-identity-to-train bins. Yields a **contamination-vs-accuracy curve**. **Effort: M.**
- **Structural (not sequence) dedup.** Conserved RNAs are structurally near-identical at low sequence identity. Compute base-pair-set Jaccard / RNAforester / RNAdistance tree-edit on reference dot-brackets; remove items whose *structure* matches a training structure even at low seq identity. Catches the leakage mmseqs2 misses. **Effort: M.**
- **Genuine OOD test set.** Three slices: (a) **post-cutoff PDB RNAs** (RNA3DB/PDB temporal split; derive 2D from 3D via DSSR/RNApdbee `(verify)`), (b) **designed/synthetic RNAs** (Eterna/EternaBench, OpenVaccine, Ribonanza) with no natural family prior, (c) **viral structured elements** (SARS-CoV-2/HIV/flavivirus with SHAPE refs). The only way to claim/refute "best overall." **Effort: L.**
- **Family-disjoint CV with held-out new families (Rfam-new / bpRNA-new).** Split at Rfam clan/family level; carve out families added after the pretraining snapshot as a "never-seen-family" tier (map via Rfam accession or `cmscan` `(verify)`). Directly informs the router's "novel family → physics" gate. **Effort: M.**
- **Data strategies for any future fine-tune.** Family-balanced / inverse-frequency sampling (so 16S/23S don't dominate gradients); hard-negative mining of canonical-but-unpaired positions; structural curriculum (short→long/multidomain); covariation-preserving augmentation from Rfam CMs; DMS/2A3/1M7 multi-task heads. **Gated behind decontaminated eval — do not fine-tune until OOD measurement exists.** **Effort: L.**

### 7.2 Context length, windowing & long-range folding

**The gap:** RiNALMo has 1,024-token context, yet tuned policy folds long/xl with the *smallest* window (≤200), reserving win=400 for medium. This is counter-intuitive — biologically important rRNA pairs routinely span >1,000 nt and fit in *no* single window. Two truths in tension: (a) within a window, more local context degrades long-RNA pairing calibration; (b) any windowing makes every >window-span pair unrecoverable. So long/xl scores (0.550/0.576) are bounded by a recall ceiling **we impose**. Leading hypothesis for why win>200 hurts: a **positional-encoding train/test mismatch** — the SS head was fine-tuned on short-skewed bpRNA-1m, so it sees pair-rep statistics and RoPE phase ranges at 400+ nt it never trained on. RoPE makes this cheap to probe (rescale phases at inference, no weight changes). **First job is diagnostic, not a fine-tune.**

- **(1) xl-tier RoPE-interpolation / NTK-aware scaling diagnostic (the parked next experiment).** Weights fixed; sweep on full-length xl: (i) linear position interpolation (Chen et al. 2023), (ii) NTK-aware/dynamic-NTK base-frequency scaling, (iii) YaRN (Peng et al. 2023) `(verify applicability to a 650M encoder)`. Effective contexts 1,536/2,048/3,072 to cover 2,968 nt. **Evaluate only on provably-clean xl members.** Success = monotone improvement, gain concentrated in long-span pairs (stratify F1 by span <200 / 200–1000 / >1000). Flat-or-worse ⇒ the head, not the backbone, is the bottleneck → redirect to (2)/(3). Rough delta if it works: +0.02–0.05 xl. **Effort: S–M** (main cost: L×L pair-rep memory at 2,968 → chunked/tiled attention).
- **(2) Long-context continued pre-training vs interpolation-only.** If (1) helps but plateaus: short MLM continued-pretraining at 2k–4k tokens on long RNAcentral/Rfam ncRNA, then re-fine-tune the SS head on long bpRNA-1m **with benchmark families held out (LOFO-style)**. Compare interp-only / interp+continued-pretrain / full long-context FT. **Effort: L.**
- **(3) Replace/augment full O(L²) attention.** (a) sparse global+local (BigBird-style) or linear attention so one pass covers 3k nt; (b) **two-stage local+global coarse-to-fine decode** — keep the strong win≤200 local model for short-span pairs, add a low-resolution global pass proposing only >200-nt candidates, merge via constrained max-weight matching. Coarse-to-fine is lower-risk/higher-immediate-payoff (reuses the good local model). **Effort: M (coarse-to-fine, no retrain) → L (new backbone).**
- **(4) Principled overlap/merge (cheap, diagnostic).** Re-examine merge: (i) center-cropping (discard edge predictions), (ii) probability averaging over overlapping windows *before* thresholding/matching, (iii) raise τ toward the balanced criterion only in overlap zones. Instrument boundary-split pairs, double-proposed pairs, matching conflicts. Mainly quantifies stitching-artifact vs missing-long-range-capacity. **Effort: S.**

**Recommended ordering:** (4)→(1) first (both inference-only, test "windowing or backbone?"), then branch: if (1) recovers long-span pairs → (2); else → (3) coarse-to-fine.

### 7.3 Decoding, threshold calibration & pseudoknots

**The gap:** RiNALMo emits a dense L×L map; everything downstream is a decode choice, and two such choices (τ 0.5→0.1; adaptive window) already moved F1 a lot — so this stage is under-optimized, not saturated. Yet the final decoder is the simplest possible: **greedy max-weight one-pair-per-base matching**, with a single scalar τ across all sequences/tiers despite tier-dependent τ sensitivity. Open question: how much of EternaFold's residual advantage on hard/long clean RNA (group I intron) is a *decode* gap vs a *map* gap? Decode operates on a fixed map ⇒ cheap, no retraining.

- **Global MEA / max-weight matching (replace greedy).** (a) **Blossom** max-weight general matching (`networkx.max_weight_matching` `(verify)`); (b) **nested-MEA DP** (Nussinov/Zuker-style on RiNALMo posteriors, same γ tradeoff EternaFold exposes). Expect +0.01–0.03 on medium/long where the map has many competing near-threshold entries. **Effort: S / M.**
- **Probability calibration (temperature scaling) before thresholding.** τ having to drop 5× (and the paper's ~0.02) is direct evidence the sigmoid is miscalibrated/overconfident-toward-negative. Fit a single temperature T on validation; report reliability diagrams / ECE per tier. May need exposing pre-sigmoid logits in `_rinalmo_ss_contactmap`. Makes τ transferable. **Effort: S–M.**
- **Per-tier / per-family / per-sequence adaptive τ.** (i) fixed per-tier lookup, (ii) per-sequence τ hitting a target **expected pairing ratio** (paper's criterion), (iii) family-conditioned τ. Evaluate separately on contaminated vs provably-unseen so the win isn't a memorization artifact. **Effort: S / M.**
- **Pseudoknot-aware decode + ceiling census.** First **count crossing pairs** in the ground truth per family/tier, and how many high-prob RiNALMo entries are crossing pairs any nesting decode silently drops. Then decode with **IPknot** (IP over BPPs), **ProbKnot/ThreshKnot** (MEA+threshold, RNAstructure), **HotKnots**, consuming the RiNALMo posterior matrix. If crossing pairs are <2–3% of truth, de-prioritize PK work (valuable negative result). **Effort: M / S.**
- **Ensemble RiNALMo map with physics BPPs before decode.** `P = α·P_RiNALMo + (1−α)·P_physics` (physics BPPs from RNAstructure `partition`/`ProbabilityPlot` or EternaFold/CONTRAfold posteriors), decode once (MEA or PK-aware) on the blend; sweep α per tier/family. Matrix-level router, strictly more expressive than hard selection; directly targets the clean-but-hard regime (group I intron). **Effort: M + S.**

### 7.4 Fine-tuning strategy & multi-task / chemical-probing signal

**The gap:** goal of any new fine-tune is narrow and measurable — **improve novel/hard-family and medium-length F1 without eroding the conserved-family lead, and produce a checkpoint whose ArchiveII/RNAStralign scores are not contamination-inflated** (reproduce the 9-checkpoint LOFO so we have an honest baseline to beat).

- **(1) Family-balanced, contamination-aware re-fine-tune of the SS head.** Freeze backbone, retrain ResNet head with inverse-frequency/capped per-family loss weighting + a strict train/eval split from our own k-mer screen (k=15, ≥0.8). Optionally LOFO. The principled fix the naive 0.793 re-score was not. Likely +0.01–0.04 on medium/long clean families; may *reveal* a real OOD regression (that's the point). **Effort: S–M.**
- **(2) PEFT backbone unfreeze (LoRA/adapters) vs head-only.** LoRA rank 8–32 on attention/MLP, or bottleneck adapters, trained jointly with the head; compare to full FT and head-only. Tests whether single-sequence representation is the bottleneck on hard families without 650M full-FT cost / catastrophic forgetting of the MLM prior. `peft` integration with the multimolecule wrapper `(verify)`. **Effort: M.**
- **(3) Multi-task / pre-fine-tune on chemical-probing reactivity.** Per-nucleotide reactivity-regression head trained jointly (or as an intermediate stage) on **Ribonanza ~2M (DMS, 2A3, 1M7)**. Reactivity ≈ unpaired-probability proxy (DMS = WC-face accessibility of A/C; SHAPE = 2′-OH flexibility, ~all nt). Tie low reactivity to high column-sum pairing prob, or a BPP→reactivity decoder. **Ribonanza-2k3 Kaggle lessons** `(verify framing)`: ensembling + sequence-augmentation + transformer regressors won; ends are noisy; SN-filtered subsets matter; per-experiment-type heads beat a pooled head. Probing is **per-position single-stranded evidence, not a contact map** — auxiliary/regularizing, not ground-truth pairs. **Contamination-free relative to our families** ⇒ most promising route to genuine OOD generalization; risk: Ribonanza is short (~115–207 nt synthetic). **Effort: L.**
- **(4) Distillation from a physics partition-function ensemble.** EternaFold (or LinearPartition for long seqs) BPPs as **soft targets** (KL/MSE on L×L), blended with hard bpRNA labels. Injects a calibrated, family-agnostic prior where RiNALMo has no clean supervision. Cheap regularizer; "don't regress below physics" insurance; likely closes the group-I-intron gap and stabilizes xl. **Effort: S–M.**
- **(5) MSA / evolutionary-coupling second stream.** À la **RNA-MSM** or **RhoFold**; feed APC-corrected MI/DCA or column-pair covariation (RNAcmap/`rMSA`/Infernal alignments; plmDCA/`pydca` `(verify)`) into the pair representation. Attacks novel-family OOD head-on. Catch: MSA depth — orphan/synthetic RNAs have shallow MSAs (degrades to single-seq) and alignment building is slow at inference. **Effort: L.**

### 7.5 Hybrid physics + LLM architectures

**Where the router boundary sits:** RiNALMo crushes physics on unseen conserved families (5S +0.258, tRNA +0.173) and beats both on **xl rRNA** (0.576 vs 0.502 / 0.388), but loses on clean group I intron (0.592 > 0.576). Two failure modes differ in kind: group I intron is an **accuracy** gap (physics has a better prior); long/xl is partly a **decoding** gap (window×length crossover + τ-starvation). Fusion should target both. **Can we fuse the LLM's sequence-specific prior with physics' family-agnostic grammar so the fused model ≥ per-input best of the two — and route only when fusion can't?**

- **(1) LLM pair-probs as pseudo-energy prior in an MEA / partition-function decoder.** (a) Feed `p_ij` directly into an MEA objective maximizing `Σ(2γ·p_ij − 1)` over nested structures (EternaFold's MEA stage with LLM posteriors), sweep γ; (b) convert to `ΔΔG_ij = −kT·log(p_ij/(1−p_ij))` and inject as **SHAPE-style pseudo-energies** into RNAstructure (`m·ln(p)+b` restraint hook) for full Turner context (coaxial stacking, multiloop penalties). Most likely on medium/long (decode-limited) and group I intron. **Effort: M.**
- **(2) Thermodynamics-informed loss / learned potentials.** Fine-tune (or thin adapter) the SS head with a differentiable nearest-neighbor stacking term over the soft structure (cf. **MXfold2**'s thermodynamic regularizer; **e2efold** differentiable folding `(verify loss form)`) + a McCaskill-style partition-function consistency term. Train on **decontaminated** bpRNA-1m; LOFO checkpoints as yardstick. Targets group-I-intron/novel-family weakness; expected to help OOD more than in-distribution. **Effort: L.**
- **(3) Confidence-gated routing + OOD/calibration estimation.** Gate per-sequence (trust RiNALMo / fall back / fuse) on: (a) map confidence (top-k `p_ij` entropy, mass surviving τ=0.1, greedy-vs-MEA agreement); (b) OOD score (embedding k-NN/Mahalanobis to bpRNA-1m family centroids, or `cmscan`/Rfam hit + bit-score); (c) calibration (ECE on decontamination splits → temperature-scale before decode). **First compute the oracle upper bound** (per-seq max over engines) to know the ceiling. Highest expected value — converts the honest verdict into a shippable policy. **Effort: S (a+oracle) / M (b+c).**
- **(4) Learned-weight consensus across all three engines at the BPP level.** Stack EternaFold MEA posteriors + RNAstructure McCaskill BPPs (`partition`/`ProbabilityPlot`) + RiNALMo `p_ij` into a per-pair feature vector; learn a combiner (per-tier logistic → small CNN over the L×L stack), then MEA-decode the fused map. Start with fixed convex per-tier weights. Most promising on medium/long where no engine dominates; on short the weight should collapse onto RiNALMo (sanity check). **Effort: M.**
- **(5) (Prerequisite) xl RoPE-interpolation + decode-vs-prior attribution** — see §7.2(1). Tells us whether to invest in (1) or (2). **Effort: S–M.**

### 7.6 UltraFold integration, routing, confidence & evaluation rigor

- **Wire the validated adaptive-window policy + expose a routing seam.** Replace fixed 150/30 in `generateAndRunPartition_rinalmo` with per-tier (full/400/200, overlap 0.75); return the stitched probability map *before* matching for the router hook. Recovers the shipped→tuned gap (**+0.036 overall, +0.141 medium**), no model change. **Effort: S.**
- **Map-entropy + physics-agreement confidence for routing.** Per-column pairing entropy + soft-mass fraction in [0.1, 0.5] (decisiveness), plus structural agreement with EternaFold's MEA pairs. Route to RiNALMo when decisive *and* agreeing; else fall back. **Effort: M.**
- **Family / in-distribution classifier as primary gate.** Lightweight classifier over mean-pooled RiNALMo embedding, or **Infernal `cmscan`** vs Rfam `(verify version)`; gate on high-confidence conserved families. Cheapest defensible router. **Effort: M.**
- **Permanent decontaminated eval split.** Bake the bpRNA-1m screen into the harness as a per-seq flag; always report **full-sample AND provably-unseen-only**, per family; add LOFO eval. **Effort: M.**
- **Richer, PK-aware metric panel with CIs.** Add ±1-shift-tolerant P/R (CompaRNA/RNAstructure `scorer` `(verify)`), INF/INF-pk (RNA-Puzzles toolkit `(verify)`), per-family × per-length cells, bootstrap 95% CIs. Prevents over-reading small deltas. **Effort: M.**
- **Reproducibility + CI gate.** Pin seed 1016, the 20% sample manifest, model commit hashes (rinalmo-giga-ss, EternaFoldParams.v1, RNAstructure version), τ/window config; smoke-set CI that fails on regression and re-emits `BENCHMARK.md` tables via `make_charts_tables.py`. **Effort: S–M.**

---

## 8. Concrete next experiments, ranked

| # | Experiment | Why | Effort | Expected payoff |
|---|---|---|---|---|
| 1 | **Wire adaptive-window policy** into `generateAndRunPartition_rinalmo` | Pure config; shipped 150/30 leaves measured F1 on the table | **S** | +0.036 overall, +0.141 medium, no model change |
| 2 | **Run the 9 LOFO checkpoints** (Zenodo 15043668 `(verify)`) | The single honest-eval fix; turns 6 untestable families into numbers | **S** | True conserved-vs-novel gap; likely lowers long/xl toward physics |
| 3 | **xl-tier RoPE-interpolation diagnostic** (parked) | Separates "windowing/decoding artifact" from "prior is wrong" on long RNA | **S–M** | +0.02–0.05 xl if it works; else redirects effort decisively |
| 4 | **Global MEA / Blossom decode** on RiNALMo map | Greedy is order-dependent/locally optimal; cheap, no retrain | **S–M** | +0.01–0.03 medium/long |
| 5 | **Oracle router bound + confidence gate** | Caps achievable gain; converts verdict into shippable policy | **S→M** | Near best-of-both macro without claiming "best overall" |
| 6 | **Temperature-scale the sigmoid** before thresholding | τ had to drop 5× ⇒ miscalibration; makes τ transferable | **S–M** | Robustness; precondition for per-family τ |
| 7 | **Seq-identity decontamination curve** (mmseqs2) | Proper "how much is leakage" read | **M** | Contamination-vs-accuracy curve |
| 8 | **BPP ensemble (3-engine) + matrix blend** | No engine dominates medium/long | **M** | +0.01–0.04 medium/long over best-single |
| 9 | **Chemical-probing multi-task (Ribonanza)** | Contamination-free signal; OOD route | **L** | Genuine novel-family generalization (gated behind OOD eval) |
| 10 | **Genuine OOD test set** (post-cutoff PDB / designed / viral) | Only way to claim/refute "best overall" | **L** | Proves or kills the router's value |

**Hard gate:** do not fine-tune (items 9, §7.4) until an OOD/decontaminated measurement (items 2, 7, 10) exists.

---

## 9. Other models to benchmark against / borrow from

The independent RNA-LLM SS benchmark (**Bernal et al., *Brief. Bioinform.* 2025, arXiv:2410.16212** `(verify)`) finds RiNALMo and ERNIE-RNA top a unified-head comparison but that **all** RNA-LLMs degrade sharply in **low-homology** splits — exactly our blind spot. Organized by the axis each would let us probe:

- **Single-seq RNA-LLMs (RiNALMo's family).** **RNA-FM** (Chen et al., *Nat. Methods* 2024; backbone inside RhoFold+); **RNA-MSM** (Zhang et al. 2024) — uniquely **MSA-conditioned**; **ERNIE-RNA** (structure-aware attention bias; ties RiNALMo at top of 2410.16212); **RNABERT** (weak baseline); **UNI-RNA** (~1B, largely closed `(verify availability)`); **AIDO.RNA-1.6B** (GenBio, *bioRxiv* 2024.11.28.625345 `(verify)`; 1.6B, 42M ncRNA, SOTA on 24/26 tasks in its own suite, head-to-head vs RiNALMo/UNI-RNA). *Evo/Evo2, GenSLM* are DNA/long-context — long-context references only, not near-term baselines.
- **3D models with SS as by-product.** **RhoFold+** (*Nat. Methods* 2024; RNA-FM → Rhoformer, optional MSA); **trRosettaRNA, DRfold, RoseTTAFoldNA/RF2NA, DeepFoldRNA**; **AlphaFold3** (RNA-capable, MSA-reliant; weaker than RhoFold+ on single-chain CASP15 natural targets `(verify)`). Different inductive bias (geometry → pairs).
- **SS SOTA (no LLM).** **UFold** (U-Net; within-family ArchiveII F1 ~0.91 but the canonical **family-memorization collapse** cross-family — our contamination caveat's analogue); **MXfold2** (deep net + **thermodynamic regularization**; ArchiveII ~0.77, robust cross-family); **SPOT-RNA / SPOT-RNA2** (SPOT-RNA2 adds MSA + DCA, strong cross-family); **REDfold**, **KnotFold** (explicit **pseudoknots** — our greedy matching has none); **RFold** (K-Rook matching, arXiv:2212.14041 `(verify)`). *Exact F1s are split-dependent — verify against the specific test set.*

**Highest-value uses:** run LOFO (§8 #2); add an MSA arm (RNA-MSM/SPOT-RNA2) to test whether evolution-awareness recovers long/xl + OOD; swap/ensemble the decode head (MXfold2-style thermo decode or KnotFold PK matcher on RiNALMo embeddings; or RiNALMo+EternaFold logit ensemble) to attack the group-I-intron loss; drop-in compare **AIDO.RNA-1.6B** and **ERNIE-RNA** under our unified ResNet head on contamination-screened clean subsets (different corpora ⇒ independent contamination profiles).

---

## 10. Specific questions to ask another LLM (consolidated)

**Honest evaluation & contamination**
1. Does **Zenodo record 15043668** actually contain RiNALMo's per-family **leave-one-family-out** ArchiveII checkpoints (tRNA, 5S, 16S, 23S, SRP, RNaseP, tmRNA, group I/II intron, telomerase)? Exact checkpoint→held-out-family mapping, and are they drop-in compatible with the `multimolecule/rinalmo-giga-ss` SS head or do they need the paper's own decode pipeline?
2. For highly conserved ncRNA (5S/tRNA folds conserved well below 50% identity), what `mmseqs2 --min-seq-id`/`-c` best approximates "structurally unseen," and is **structural dedup** (RNAforester / base-pair-Jaccard) strictly necessary on top of sequence dedup?
3. What is the cleanest **temporal-split / OOD** convention for RNA from the PDB (post-cutoff deposition), and which 3D→2D pair tool (DSSR vs RNApdbee vs FR3D) gives base pairs most comparable to bpRNA/ArchiveII?
4. What is today's most defensible **contamination-free** RNA-SS benchmark (bpRNA-new, post-cutoff PDB, Ribonanza-derived), and which of {RiNALMo, AIDO.RNA, ERNIE-RNA, MXfold2, EternaFold} has been evaluated on it (cite the split)?

**Context length & windowing**
5. For a 650M RoPE encoder with a dense L×L contact head, is **linear position interpolation, NTK-aware base scaling, or YaRN** most likely to preserve short-span pairing precision while extending to 3k tokens — and does the dense pair-rep head need its own positional treatment?
6. When windowed at ≤200 nt, what fraction of native pairs in 16S/23S rRNA and group I introns have `|i−j|>200` (the hard recall ceiling we impose), per family?
7. Why would a transformer's **local** pairing calibration degrade as window length grows 200→400 nt, independent of long-range capacity — length-distribution shift, unseen RoPE phase ranges, or pair-rep normalization?
8. Lowest-risk way to add a long-range (>200 nt) channel to a strong short-window model **without retraining it** — coarse-to-fine global pass, sparse-global-token attention, or a separate long-range contact predictor merged at matching?
9. When merging overlapping window contact maps, is **pre-threshold probability averaging + center-cropping** provably better than post-hoc union + max-weight matching for avoiding boundary loss and double-counting?

**Decoding, calibration & pseudoknots**
10. Empirical F1/MCC gap between **greedy max-weight matching, Blossom global matching, and nested MEA DP** on a neural contact posterior — does the ranking flip with length/pairing density?
11. Do **IPknot** and **ThreshKnot** accept an arbitrary externally supplied BPP matrix (transformer-derived), or are they coupled to McCaskill/Turner probabilities? What input format does each expect?
12. Is **temperature scaling** on a per-pixel sigmoid contact head sound given the O(L)-among-O(L²) class imbalance, or is class-prior-aware/focal recalibration required?
13. What fraction of ArchiveII/RNAStralign ground-truth pairs are **crossing/pseudoknotted**, per family (RNaseP, tmRNA, telomerase, group I/II intron, SRP, rRNAs)? `(verify any specific numbers)`
14. Is a **per-sequence τ via a target pairing ratio** more robust OOD than a single global τ, and how is the target ratio set per family without leaking labels?

**Fine-tuning, multi-task & MSA**
15. Does **inverse-frequency family weighting** on bpRNA-1m improve held-out *rare-family* F1, or mainly trade away tRNA/5S accuracy? What capping scheme works?
16. Best-documented way to convert **SHAPE/DMS reactivity → per-position unpaired-probability prior** as an auxiliary loss for a pairwise head (Deigan pseudo-energy vs learned mapping)?
17. What were the **winning Ribonanza-2k3 Kaggle** architectures/tricks (SN filtering, augmentation, per-experiment heads, ensembling), and how well did those reactivity models transfer to SS prediction (EternaBench)?
18. Does distilling **EternaFold/LinearPartition BPPs** as soft targets into an RNA-LM SS head ever *exceed* the physics teacher on OOD families, or only regularize toward it?
19. For MSA-based RNA SS (**RNA-MSM, RhoFold, SPOT-RNA2**), at what MSA depth (Neff) does the evolutionary stream collapse to single-sequence performance, and what is the inference-time alignment cost for one novel sequence?
20. Is **LoRA** on a 650M RNA-MLM backbone enough to fix medium/long SS, or does the windowing/greedy-matching decode dominate the error budget (diminishing returns from backbone FT)?

**Hybrid, routing & thermodynamics**
21. Exact **SHAPE-restraint energy form** (`m·ln(SHAPE+1)+b`) and `partition`/`Fold` API in RNAstructure — does it accept per-**pair** restraints, or must a contact-map prior be reduced to per-base reactivity?
22. Precise MEA objective / γ parameterization EternaFold/CONTRAfold use, and an open DP implementation we can drop RiNALMo's `p_ij` into directly (LinearPartition/ViennaRNA centroid, ProbKnot)?
23. Is **MXfold2's thermodynamic-regularization loss** the right template for a "thermodynamics-informed loss" on a contact-map head? What did e2efold/UFold do differently, and did any show OOD/cross-family gains rather than in-distribution F1?
24. Strongest cheap **OOD/novelty signal** for an RNA sequence at inference — Mahalanobis to family centroids, energy/temperature confidence, or Infernal `cmscan` + bit-score — and what false-novel rate to expect? Any RNA-specific calibration (ECE) results for contact-map heads?
25. Does **BPP ensembling across thermodynamic + learned models** have published precedent beating the best single model on ArchiveII/RNAStralign, and what combiner (convex weights, centroid, CNN) worked?
26. For converting a symmetric L×L pairing-probability map into a **single confidence scalar** predictive of per-sequence F1, what is best-validated — column entropy, expected MEA accuracy, or ensemble defect?
27. Best-practice **±1-shift-tolerant and PK-aware base-pair scoring** (INF, INF-pk, slippage) — which specific implementation (RNA-Puzzles toolkit, RNAdistance, CompaRNA) to standardize on, and exact definitions?

---

## 11. Technical appendix

**Engine configs (final).**
- **EternaFold:** CONTRAfold engine + `EternaFoldParams.v1`, MEA decode, **gamma = 2** (default 6 is sensitivity-skewed; F1-optimal ≈2; +0.012 overall). No windowing. (`benchmark_eternafold.py:85`.)
- **RNAstructure:** Turner MFE, `Fold -m 1`.
- **RiNALMo:** `multimolecule/rinalmo-giga-ss`, 650M, RoPE, FlashAttention, 1024-token context. SS head = ResNet over L×L×2560 outer-concat pair rep; sigmoid postprocess (canonical-only, `|i−j|≥4`, symmetric).
  - **Shipped:** windowSize **150** / stepSize **30**, **τ=0.5** (`results_product.summary.json`; `Ultrafold.py:979–980`).
  - **Tuned:** per-tier adaptive windows `{short: null (full single pass), medium: 400, long: 200, xl: 200}`, **overlap 0.75**, **τ=0.1** (`results_rinalmo_tuned.summary.json`). `RINALMO_TAU = 0.1` (`Ultrafold.py:67`).
  - DMS modulation: `RINALMO_ALPHA` / `w_floor` / `react_veto_cut` (A/C only; G/U & no-data untouched).

**Sampling & scoring.** seed **1016**, frac **0.20**, stratified by `(dataset, family)` over `multimolecule/archiveii` + `multimolecule/rnastralign`. n_sampled **8,224**; n_scored **8,223** (n_failed=1). Pairs `|i−j|≥4`; micro=pooled, macro=mean per-seq F1; **exact-pair match, no ±1 tolerance** (uniform; ≈+0.008 understatement vs ±1-tolerant).

**Contamination screen.** `multimolecule/bprna` train split (102,318 seqs / 4,834,690 unique 15-mers); exact-match + 2-bit-encoded **15-mer containment ≥ 0.8**. Overall **53.0% exact / 67.0% near**. Committed: `rna-benchmarking/decontamination.py` → `results_decontamination.json`.

**Key files.**
- `src/ultrafold/Ultrafold.py` — `RINALMO_TAU=0.1`, `_load_rinalmo_ss`, `_rinalmo_ss_contactmap` (line 130), `generateAndRunPartition_rinalmo` (windowSize/stepSize ~979–980).
- `rna-benchmarking/benchmark_real.py` (RiNALMo harness), `benchmark_eternafold.py` (gamma=2), `benchmark_rnastructure.py`.
- `rna-benchmarking/rinalmo_window_sweep.py`, `rinalmo_tau_ablation.py`, `rinalmo_tuned_benchmark.py`.
- `rna-benchmarking/make_charts_tables.py`; `docs/BENCHMARK.md` (definitive report; §7 = qualitative contamination narrative).
- Result JSONs: headline shipped = `results_product.summary.json`; tuned = `results_rinalmo_tuned.summary.json`; EternaFold = `results_eternafold_g2.summary.json`; RNAstructure = `results_rnastructure.summary.json`. Per-seq inputs: `results_rinalmo_tuned.perseq.jsonl`, `results_eternafold_g2.perseq.jsonl`, `results_rnastructure.perseq.jsonl`.

**Provenance / reproducibility caveats (what is committed vs conversation-only).**
- **Committed/verified:** `RINALMO_TAU=0.1`; shipped 150/30; tuned adaptive windows + overlap 0.75; EternaFold gamma=2; **all 24 headline micro-F1 cells** (exact rounding match to source JSON). **The full decontamination analysis is now committed** — `rna-benchmarking/decontamination.py` (consolidates the original scratchpad `decontam.py`/`decontam2.py`) → `results_decontamination.json`, with the contamination table, subset re-score, and per-family-on-unseen control written into `docs/BENCHMARK.md` §7.
- **Regenerated & verified (now committed, was conversation-only):** the bpRNA-1m count 102,318 / 4,834,690 unique 15-mers; the 53.0%/67.0% and all per-family contamination percentages; the three per-family decontamination F1 triples (5S n=1,497 0.900/0.642/0.574; tRNA n=818 0.962/0.789/0.718; group I intron n=392 0.576/0.592/0.545); the "naive re-score → 0.793 misleading" point. All reproduce exactly from `decontamination.py`.
- **Minor inconsistency:** `results_rnastructure.perseq.jsonl` has 8,226 rows vs 8,224 for the others (2 extra); decontam scripts dedup by `id` so aggregation is unaffected.
- **Tier count note:** short scored n=4,633 (4,634 = pre-failure full sample); medium 1,364 / long 464 / xl 1,762 confirmed.

*All numbers herein are consistent with repo verification; literature F1s and `(verify)` markers are unconfirmed and must be checked before quoting.*
