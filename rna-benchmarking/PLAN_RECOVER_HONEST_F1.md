# Plan: recovering an honest F1 for RNA secondary-structure prediction

**Date:** 2026-07-23
**Audience:** George (collaborator), PI
**Status of the previous headline (0.898):** retracted. This document replaces it.

Every number below is tagged with its provenance:
**[M]** = measured on this box, script named; **[P]** = published, cited; **[E]** = estimate, marked as such.
Where the internal review panel disagreed, the disagreement is stated and adjudicated in place.

---

## 1. The honest bottom line

**0.89 is not reachable on leakage-free, cross-family data. It does not exist anywhere in the
literature, for any method — physics, shallow-ML, or deep.** The 0.898 we reported was a
within-family number inflated by homolog leakage; the honest cross-family band for *the entire
field* is 0.60–0.76 depending on the test set.

**What is reachable, and what it costs:**

| Tier | Current (ours) | Honest target | Basis |
|---|---|---|---|
| bpRNA-new, cross-family, n=5,401 | 0.380 macro-F1 **[M]** | **0.64–0.67** | physics measured at 0.606–0.645 **[M]**; published ceiling ~0.66–0.69 **[P]** |
| RME, 7 experimental molecules | 0.312 mean F1 **[M]** | **~0.75–0.80** | ViennaRNA+MEA = 0.7975 **[M]** |
| 16S leave-family-out, n=30 | 0.261 **[M]** | **0.39–0.50** | RNAstructure MFE floor 0.388 **[M]** |
| Within-family, cluster-disjoint | 0.898 (leaky) | 0.75–0.85, *labelled as such* | — |

**The uncomfortable part, and it must be said first: essentially all of that gain comes from
thermodynamics, not from our language model.** Three independent experiments run this week all
returned the same answer, and two of them were designed to find the opposite:

1. **Post-hoc probability fusion of our contact map with McCaskill BPP: NEGATIVE.**
   Best fused mean F1 on RME = 0.7522 (linear, w=0.5) / 0.7617 (geometric, w=0.2) — **both below
   the pure-physics RNAstructure MFE baseline of 0.7688**, and the peak sits inside a measured
   ±0.009 bf16 nondeterminism band. Adding our model monotonically *destroys* HCV_domain2
   (0.500 → 0.000) and ASH1-E1 (0.736 → 0.235) once its weight exceeds ~0.2. **[M]**
   `shape_benchmark/fusion_probe.py`, `results_fusion_probe.json`

2. **The canonical-chemistry audit: real but small, and it is a precision patch, not a
   generalization fix.** The hard WC/GU mask buys **+0.0115** mean F1 on the 7 leakage-free
   molecules (0.3083 → 0.3198) and **recall is literally unchanged** (0.2690 before and after).
   The same audit killed the "the head is blind to nucleotide identity" hypothesis: a linear probe
   recovers nucleotide identity from frozen DGRNA embeddings at **99.42%** accuracy on
   sequence-disjoint test data (majority baseline 27.9%). **[M]**
   `shape_benchmark/audit_canonical.py`, `results_canonical_audit.json`

3. **The head's unique contribution over physics is 4.4%.** Of 11,627 gold pairs on bpRNA-new,
   517 (4.4%) are recovered *only* by our head; 4,276 (36.8%) only by RNAstructure; 2,807 (24.1%)
   by neither. A **perfect** three-way oracle over {our head, RNAstructure, EternaFold} caps at
   **0.6985**. **[M]** `_audit_headroom.json`

**Therefore the deliverable is a parity claim, not a win claim.** The defensible statement we can
aim to earn is:

> *"First frozen-RNA-LM head to reach parity with thermodynamics on genuinely cross-family data,
> with a pre-registered ablation matrix proving the LM is not merely copying the physics prior."*

And there is a large, certain, correctly-attributed win available **today, with zero training**:
swapping the decoder from our contact map to a partition function takes bpRNA-new from
0.380 → ~0.66 and RME from 0.312 → ~0.80. That gain belongs entirely to ViennaRNA. We should ship
it, and we should say whose it is in the first sentence.

---

## 2. What the measured experiments found

### 2.1 The leakage-free benchmark as it stands

RME, 7 molecules with crystal/NMR/comparative gold, mean F1 **[M]** (`shape_benchmark/results_bench.json`,
`physics_features.py --validate`, `_pilot_ensemble.py`):

| Method | mean F1 | Notes |
|---|---|---|
| Our deployed head (nested-DP, τ=0.1) | **0.312** | |
| Our head under MEA(γ=1) | 0.272 | same map, different decoder |
| EternaFold posteriors, MEA(γ=1) | 0.608 | miscalibrated at γ=1; tuned γ≈3–6 |
| RNAstructure BPP, MEA(γ=1) | 0.762 | |
| RNAstructure `Fold -m 1` (MFE) | 0.769 | the number quoted in the original task framing |
| **ViennaRNA BPP + MEA(γ=1)** | **0.7975** | best single engine |
| 3-engine arithmetic ensemble + MEA | 0.8394 | see caveat §2.4 |
| RNAstructure + SHAPE/DMS reactivity | 0.813 | not seq-only |

Per-molecule (ours / ViennaRNA-MEA): ADDRSW 0.698/1.000 · CIDGMP 0.233/0.731 ·
GLYCFN 0.353/0.410 · HCV_domain2 0.000/0.868 · ASH1-E1 0.232/0.765 · ASH1-E2A 0.087/0.808 ·
RPS28B 0.581/1.000.

### 2.2 The powered cross-family tier

bpRNA-new, macro-F1 **[M]** (`_audit_ours_bprnanew.json`, `_audit_physics_bprnanew.json`,
`_audit_headroom.json`; plus an independent reviewer run at n=300):

| Method | macro-F1 | n |
|---|---|---|
| Our deployed heads | **0.380** (95% CI 0.357–0.402) | 500 |
| EternaFold | 0.636 | 500 |
| RNAstructure `Fold -m 1` | 0.606 | 500 |
| ViennaRNA BPP + MEA(γ=1) | 0.645 | 300 |
| 3-engine ensemble + MEA(γ=1) | 0.664 | 300 |
| Oracle {ours, EternaFold} | 0.658 | 500 |
| Oracle {RNAstructure, EternaFold} | 0.685 | 500 |
| **Oracle {all three} — hard ceiling** | **0.699** | 500 |

Paired delta ours − RNAstructure = **−0.226** (95% CI −0.251 to −0.201). We beat physics on
**17.2%** of sequences and score exactly 0.000 on **13.2%**. **[M]**

Published comparison on the same split **[P]**: CONTRAfold 0.661 · BPfold 0.647 · SPOT-RNA 0.620 ·
MXfold2 0.601 · UFold 0.583 (0.636 with augmentation) · LinearPartition-V and ERNIE-RNA ≈0.67 ·
RiNALMo ≈0.44. Our measured physics floor (0.606/0.636/0.645) lands inside that band, which
cross-validates the harness.

### 2.3 Negative results, stated prominently

| Experiment | Result | Script |
|---|---|---|
| Post-hoc BPP × LLM probability fusion | **peak 0.7617 < 0.7688 physics baseline**; test-set-tuned; inside noise | `fusion_probe.py` **[M]** |
| Decoder sweep over our map (25 variants) | ceiling **+0.011** F1 over deployed | `forensics_decoder.py` **[M]** |
| Oracle top-5× recall from our raw map | 0.518 — an *information* gap, not a decoding gap | `forensics_rme.py` **[M]** |
| Canonical mask | +0.0115 RME; **recall unchanged**; deletes 5 real non-WC gold pairs in HCV | `audit_canonical.py` **[M]** |
| Helix filter alone | +0.0172 RME but **−0.0013** on the test split | `audit_canonical.py` **[M]** |
| nt-identity linear probe on DGRNA | 99.42% — "add nt channels" hypothesis dead | `audit_canonical.py` **[M]** |
| LOMO per-cell combiner (physics + our logit) | physics 0.789 → **0.775** with our logit added | `vemu_pai/lomo_probe.py` **[M]** |
| Per-base pseudo-reactivity from our head | AUROC **0.638** vs ViennaRNA's own marginal **0.9455** | `_pilot_pseudoreact.py` **[M]** |
| Energy-space injection (`sc_add_bp`) of our logits | monotone harmful: 0.839 / 0.806 / 0.746 / 0.714 at λ=0/0.1/0.25/0.5 | `_pilot_llmchannel.py` **[M]** |
| Ensemble + LLM prob fusion | 0.8394 / 0.8430 / 0.8172 / 0.8072 at w=0/0.05/0.10/0.20 | `_pilot_llmchannel.py` **[M]** |

### 2.4 Caveats that shrink two of the headline numbers

Two reviewer findings materially reduce claims above, and they must travel with those numbers:

- **The 3-engine ensemble's advantage over ViennaRNA alone is not established at n=7.**
  Paired delta = **+0.0419, 95% CI [−0.0372, +0.1416]**, win/loss/tie 3/2/2, and the entire delta
  is one molecule (GLYCFN +0.313); drop GLYCFN and it is **−0.003**. At n=300 on bpRNA-new the
  delta is real but small: **+0.019, 95% CI [+0.009, +0.029]**. **[M]**
- **Comparing engines at a fixed γ=1 is unfair to EternaFold**, whose CONTRAfold-family posteriors
  are calibrated for γ≈6 (measured curve on 300 bpRNA-new seqs: 0.523/0.586/0.613/0.627/0.636/0.635/0.630
  at γ=0.5/1/1.5/2/3/4/6). With per-engine tuned γ the ensemble edge falls to ≈**+0.016**, win-rate
  0.46. **[M]** Every arm must get its own tuned γ or the comparison measures plumbing.

### 2.5 Two silent-failure bugs found during review

1. **`physics_features.bpp_vienna` calls `fc.pf()` without `fc.exp_params_rescale(mfe)`.** For long,
   strongly-structured molecules the partition function overflows and `fc.bpp()` returns an
   **all-zero matrix with no exception**. One reviewer measured the break between L=1309 and L=1313
   on a real ArchiveII 16S (post-fix: mass 496.2, 6,534 nnz, gold coverage 0.886). A second reviewer
   could **not** reproduce it on the RME 16S (L=1542, MFE −588: maxP=1.0 both raw and rescaled).
   **Adjudication: the failure is structure-dependent, not universal, and it is silent. Apply the
   2-line fix and add `assert P.sum() > 0` unconditionally.** Any long-tier physics number measured
   before the fix must be re-measured.
2. **`compare_backbones.py:415` decodes with `pairs_greedy`** (crossing-permitting) while the shipped
   route is `pairs_deployed` (nested DP). Every `results_compare_backbones*.json` number, including
   the 0.898 lineage, used the wrong decoder — 231 crossing pair-pairs on ADDRSW alone. **[M]**
   Fixing this requires an erratum, not a quiet edit.

---

## 3. Diagnosis: why the model fails out-of-distribution

Four findings, each with its measurement. Together they explain the 0.31-vs-0.77 gap and, more
importantly, they explain why several intuitively-appealing fixes cannot work.

**(a) There were two leakage channels, and we only closed one.**
`split_train_test()` stratified by (dataset, family), so homologs of test sequences were in train;
E. coli 16S itself was in TRAIN. Removing all 16S and retraining drops micro-F1 **0.878 → 0.261**,
*below* the 0.388 thermodynamic floor. **[M]** `results_lfo_honest_16S_rRNA.json`
The **second** channel is still fully open: checkpoint selection. Both trainers take
`rng.shuffle(train_pool); val_rows = train_pool[:200]`, so **100% of validation families are also in
train and the set of val-only families is empty**. Every checkpoint we have ever shipped was chosen
by a metric that rewards homolog recall. The new cluster-disjoint split does *not* fix this — it
also has zero test-only families (test is 67% 5S+tRNA). **[M]**

**(b) The failure mode is confident-and-wrong partner assignment, not chemistry and not decoding.**
On HCV_domain2 the top-5 predictions sit at p = 0.965–0.984 and **all are false**; only 4 of the
top-30 are gold; median gold-cell probability is 0.0092. The model picks the correct 3′ arm and a 5′
partner ~30 nt away. **[M]** `forensics_rme.py`
Pooled over 7 molecules, of 133 high-confidence (p≥0.5) false-positive cells, **87 (65.4%) share
exactly one endpoint with a genuine gold pair** and 45 (33.8%) have both endpoints paired in gold to
different partners.
**Honest caveat, from adversarial review:** a matched null was computed and the "both endpoints
paired" statistic is **33.8% observed vs 28.6% chance** (~1.3σ at n=133, and false positives are
helix-clustered so effective n is far lower). On HCV_domain2 specifically it is 36.8% vs a 43.0%
null — *below* chance. The "median register shift 25–28 nt" is likewise the **chance value** of that
statistic (null median 26 nt; observed 18 nt). **[M]**
**Adjudication:** the qualitative description ("knows which bases pair, not with whom") is supported
by the raw forensics; the *quantitative* enrichment is not, and it must not be used to size an
architecture. This is why Stage 4 below does not fund a dilated receptive field.

**(c) The head is under-informed, not under-capacity, and not mis-decoded.**
Decoder-free oracle recall from our raw probabilities is 0.313 at top-1×, 0.518 at top-5×; a
25-variant decoder sweep tops out at +0.011 F1. **[M]** So nothing downstream of the map recovers
the gap. Meanwhile the same map's gold-pair ranking AUC is 0.8585 vs **0.9770** for McCaskill BPP,
and top-n recall 0.31 vs 0.78. **[M]** `forensics_register_bpp.py`
Both deployed heads are **underfit** in-distribution (val F1 peaks on the *last* epoch in all three
logged runs) yet correlate at only **r = 0.099–0.377** with each other on OOD molecules despite
sharing the same frozen embeddings. **[M]** That is family-specific fitting, not a transferable rule.

**(d) Some of the residual gap is not learnable from sequence at all.**
Turner-2004 free energies of the RME gold structures **[M]** (ViennaRNA `eval_structure`):
ADDRSW ΔΔG=0.00, RPS28B 0.00 (gold **is** the MFE, and physics scores 1.000 on both);
HCV 2.50, ASH1-E1 2.50, ASH1-E2A 2.80, **GLYCFN 6.70, CIDGMP 8.60** kcal/mol above MFE, i.e. joint
Boltzmann weight ~1e-8. Those two are ligand-bound riboswitch aptamers; the nearest-neighbour model
has no ligand or Mg²⁺ term. No re-ranking of a partition function that assigns 1e-8 mass to the true
fold can recover it, and a frozen sequence-only LM has no obvious channel to that information either.

---

## 4. The plan — a staged ladder, cheapest-first

Stages 0–2 require **no training at all**. Stage 3 is the only one that spends serious GPU. Each
stage has a pre-registered prediction and an explicit stop rule.

> **Panel disagreement, adjudicated.** Two of three judges ranked the zero-training physics-decoder
> route first; one ranked the BPP-input-channel retrain first, on the grounds that it is the only
> proposal that *attributes* the result. I adopt both, in that order: the physics route is
> ~1000× cheaper and its result is already measured, and it establishes the baseline that the
> attribution experiment must beat. Ordering them the other way risks spending 27 GPU-hours
> against a baseline we had not yet computed correctly.

---

### Stage 0 — Hygiene and correctness. **No training. ~1 day of engineering.**

Nothing here changes an F1 by more than ~0.01, but **without it no delta below ~0.03 in this project
is interpretable**, and two of the items are outright bugs.

**Changes**
| File | Change |
|---|---|
| `train_probe.py`, `train_probe_tiled.py` | add `torch.manual_seed(args.seed)`, `torch.cuda.manual_seed_all`, `np.random.seed`; `torch.use_deterministic_algorithms(True, warn_only=True)`; export `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Currently seeded **nowhere** (grep confirms). |
| `train_probe.py:236-240`, `train_probe_tiled.py:238-244` | stamp `{arch, norm, n_phys, seed, corpus_sha, decoder}` into the `.pt` meta and **assert on load** in `compare_backbones.ProbeProvider`. Instance-norm and channel-norm checkpoints currently have **byte-identical `state_dict` keys** with nothing recording which is which — a silent misload looks exactly like OOD collapse. |
| `compare_backbones.py:415` | `pairs_greedy` → `pairs_deployed`. Issue an erratum: all prior `compare_backbones` numbers used a decoder that is not the shipped one. |
| `physics_features.py:62` (`bpp_vienna`) | insert `ss, mfe = fc.mfe(); fc.exp_params_rescale(mfe)` before `fc.pf()`; add `assert P.sum() > 0, f"vienna pf degenerate at L={len(seq)}"`. |
| `_audit_rfam_families.py` | re-run with `json.dump(hits)` so the **per-sequence TRAIN family+clan map** is persisted. It currently keeps only aggregate counts (`['res','seq2fam_new','fam_train','fam_new']`), so the family-disjoint dev split named by three proposals is **not constructible from what is on disk**. Log says 0.6 min; parquet is cached. |
| `cluster_ids.py` | re-run over the merged 48,969-id pool. `clusters_thr0.2.json` currently contains 41,087 **ArchiveII-only** ids and **zero** bpRNA ids. **[M]** |

**Then measure the noise floor.** Train arm A1 (current architecture, current corpus, no changes)
at 3 seeds and publish the between-seed sd. ~6 h GPU.

**Run**
```bash
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
./.venv/bin/python _audit_rfam_families.py --persist-per-seq
./.venv/bin/python cluster_ids.py --ids merged --thr 0.2
for s in 0 1 2; do ./.venv/bin/python train_probe.py --seed $s --tag noise_$s; done
```

**Predicted:** RME F1 unchanged (0.31 ± noise). 16S-LFO unchanged (0.26 ± noise).
This stage predicts **no F1 gain**; its deliverable is a number `σ_seed`.

**Stop rule:** none — this is mandatory. But if `σ_seed > 0.03`, then several components proposed
elsewhere (cluster-balanced sampling, LR schedule, canonical mask) are individually unclaimable and
must only ever be reported in aggregate.

**Success for the wrong reason:** n/a.

---

### Stage 1 — Physics decode. **No training. <1 h CPU, ~10 min GPU, ~4 h coding.**

Replace the decode target: instead of running a nested DP over our LLM contact map, run MEA over a
McCaskill partition function.

**Changes**
- `benchmark_real.py`: add `pairs_mea(cm, gamma, min_sep, cand_thresh=1e-3)` delegating to
  `physics_features.decode_mea`, with candidate pruning hoisted so L>600 is tractable. **Do not
  modify `pairs_deployed`** — every existing `results_*.json` must stay reproducible.
- New `ensemble_fold.py`: `ensemble_bpp(seq, weights, engines)` with sparse fp16 caching under
  `/mnt/work_1/vemu9934/bpp_cache` (never `/`, which is 89–95% full).
- `shape_benchmark/run_bench.py`: **add** columns, remove none.

**Primary deliverable: ViennaRNA BPP + MEA, γ tuned on a cluster-disjoint TUNE split of bpRNA-new.**
The 3-engine ensemble ships as a *reported ablation with its CI*, not as the headline — see §2.4.

**Run**
```bash
./.venv/bin/python tune_decoder.py --tune-split bprna_new_tune_report.json   # γ and weights, TUNE only
./.venv/bin/python eval_tiers.py --params tuned_params.json --freeze
```

**Wall-clock:** BPP precompute for all eval tiers ≈ 6 min wall at `n_jobs=16` (measured: ViennaRNA
0.0055 s/seq at L≈92, 8.0 s at L=1542; 10.5× parallel speedup on this 32-core box). Tuning ≈ 12 min.
Frozen evaluation ≈ 25–90 min (dominated by 30 × L=1542 MEA decodes).

**PRE-REGISTERED predictions**
- bpRNA-new REPORT half (**the headline**): **0.645** for ViennaRNA alone, **0.664** for the
  3-engine ensemble. Both are already measured at n=300; the REPORT number may differ by ±0.01.
- RME: **0.7975** (ViennaRNA) / **0.84** (ensemble). Reported as a 7-molecule panel **with the paired
  bootstrap CI**, never as a headline.
- 16S-LFO: **0.43** for ViennaRNA MEA (γ=1.5), range 0.39–0.50. Directly measured on one 16S:
  MFE 0.3855, MEA(γ=1.5) 0.4335. **[M]** Note the ensemble does **not** help here — arith3 = 0.4734
  is *worse* than its best member EternaFold = 0.4822 **[M]**, so the "decorrelated failures" story
  does not reproduce at long L.
- **LLM-attributable delta: +0.000** (95% interval −0.02 to +0.02).

**Stop rule:** if the ensemble's paired delta over the best single engine on bpRNA-new-TUNE, **with
per-engine tuned γ**, is ≤ +0.01 or its 95% CI covers 0, drop the ensemble and ship
ViennaRNA + MEA alone. That is a one-line change and loses nothing we can defend.

**Success for the wrong reason — and this is the whole point of the stage.** If we report
"0.312 → 0.80" a reader will conclude the LLM works. **It does not: the LLM contributes 0.000 here.**
The stage is designed so that fact is unavoidable: every reported number carries a `w_llm=0` arm and
the "gold pairs recovered only by ours" statistic (currently 4.4%).
**One mandatory repair before publishing the negative:** our contact map's row sums run to **5.6**
with 44–83% of rows above 1, while physics BPP rows are ≤1 by construction. `decode_mea`'s unpaired
reward `q_i = clip(1 − Σ_j P[i,j], 0, 1)` therefore collapses to 0 over half the sequence for our
map, which degrades the decode *by construction*, independent of information content. A reviewer's
Sinkhorn-projected re-run showed the apparent harm is largely artifact (at w=0.5: −0.146 raw vs
−0.031 calibrated), **though the optimum still sits at w=0**. Re-run all three LLM-channel
refutations with the map projected onto doubly-substochastic (≈20 min) or withdraw the claim.

---

### Stage 2 — Free precision fixes, reported as ablation rows. **No training. ~2 h.**

Two decode-time filters, both already measured:

| Filter | RME7 Δ mean F1 | Test-split Δ | Cost |
|---|---|---|---|
| Canonical WC/GU mask | **+0.0115** (recall unchanged) | +0.0153 mean, +0.0294 micro, FP −37% | 0.08 ms/seq |
| + min-helix ≥2 | **+0.0291** combined | +0.0132 mean, +0.0358 micro, FP −57% | negligible |

**[M]** `results_canonical_audit.json`

**Do NOT make the hard canonical mask the default.** It deletes 5 of 30 HCV_domain2 gold pairs —
U33·C74, U34·U73, G38·A69, G41·A66, A43·A63, the sheared G·A / U·U E-loop module of the bent IRES-II
helix, all helix-*interior*. The "+0.0115 for free, zero recall cost" is an artifact of our head
already scoring 0.000 on that molecule; the moment anything works there, the mask is a hard recall
ceiling of 0.833. It also welds the ArchiveII canonicalization convention into the pipeline, in a
project whose stated roadmap is tertiary structure and 3D coordinates (non-WC pairs are 10–20% of
PDB pair sets). **Ship it as a flagged ablation column, masked and unmasked side by side.**

**Predicted:** RME +0.01 to +0.03 on top of whatever Stage 1 delivers; 16S-LFO +0.048 (measured
on 16S specifically: 0.8589 → 0.9065 for the in-family head).
**Stop rule:** if either filter is negative on the bpRNA-new TUNE half, drop it. (The helix filter
already went **−0.0013** on the within-family test split.)

---

### Stage 3 — The attribution experiment: BPP as an input channel with a zero-init residual.
**~13–27 GPU-h + ~1.5 h precompute. This is the only stage that could put a number above pure physics.**

This is the scientific core. Everything before it is baseline-building.

**Mechanism.** Feed physics into the pair featurizer rather than averaging with it afterwards, and
make the head predict a *residual*:

- 8 extra pair-input channels: raw BPP; clipped `logit(BPP)/6`; WC mask; GU mask; row/column unpaired
  marginals; MFE indicator; **`log(j−i)/log(L)`** (the head currently has **no distance channel at
  all**, and the conv stack is translation-equivariant on the (i,j) grid).
- `proj: Linear(2·768 + 8 → 128)` (+1,024 params, 854,273 → 855,425 total, **[M]**), plus a 1×1 gate
  and a scalar `tau_phys`. `out` is **zero-initialised**, so at step 0 the model's logit is exactly
  the physics logit.
- Loss: `BCEWithLogits(z, y)` + `λ·mean(δ²)` (MXfold2's thermodynamic regulariser analogue).

**Files touched:** `compare_backbones.py` (`build_probe_head`, `ProbeHead.__init__/forward`,
`tile_logits`, `ProbeProvider._map/_map_tiled`); `physics_features.py` (add `phys_channels`,
`--precompute-corpus`); `train_probe.py` (`prep_examples`, training loop, checkpoint meta);
new `ablate_physics.py`.

**Mandatory repairs before this runs** — all three came from adversarial review and each would
invalidate the result on its own:

1. **One decoder for every arm.** The advertised "floor = ViennaRNA" is a *logit-level* identity.
   Under the decoder actually specified (nested-DP, τ=0.1) the same physics BPP scores **0.7523**,
   not the 0.7975 of MEA(γ=1) — a **0.045** artifact, ~15× the predicted effect, and it puts the
   advertised floor *below* the 0.769 reference. Fix: all arms share one decoder, its hyperparameter
   tuned per-arm on DEV only. **Do not import τ=0.1** — it was selected on the old in-family split
   with the greedy decoder.
2. **Add the missing directional gate.** As written the decision rule (D>A, |Δ|>3σ, unique-recovery
   >8%) can green-light a system *worse than doing nothing*. Require **D > E** (beats raw physics),
   signed, paired, CI excluding 0. Also: the 8% unique-recovery threshold was set at ~2× a number
   measured **on the eval set** — re-derive it from DEV.
3. **Fold physics AFTER cropping, or slice full-length consistently — and record which in the
   checkpoint meta.** A window's partition function is not a submatrix of the full-length one
   (measured corr 0.81–0.93 on a real 16S, with 18–24% of pairing mass outside a 320-nt window).
   38.7% of the band head's training sequences are cropped. A train/eval mismatch here would look
   exactly like the OOD collapse we are trying to fix.

**Arms** (identical corpus, DEV, decoder, and parameter count; 3 seeds each unless noted):

| Arm | Description |
|---|---|
| **E** | Raw ViennaRNA BPP + shared decoder. No learning. *(the floor)* |
| **A** | Physics channels only; embeddings replaced by **zeros**. Same `Linear(1544,128)`. *(the real control)* |
| **B** | Physics channels + **one-hot** nucleotide embeddings. *(the Zablocki control — mandatory)* |
| **C** | DGRNA embeddings only, no physics. *(= the clean-corpus retrain)* |
| **D** | DGRNA + physics + residual. *(the proposal)* |
| D-zero | trained D with δ forced to 0 → must reproduce E exactly |
| D-embshuf | trained D, correct physics, embeddings from a length-matched decoy, **weights frozen** |
| D-physshuf | trained D, correct embeddings, physics from a decoy |

**Run**
```bash
./.venv/bin/python physics_features.py --precompute-corpus bprna_rfam_clean.json --out /mnt/work_1/vemu9934/physics_cache
for arm in D A B C; do for s in 0 1 2; do
  ./.venv/bin/python train_probe.py --arm $arm --seed $s --n-phys 8 --dev-family-file dev_clans.json
done; done
./.venv/bin/python ablate_physics.py --ckpt probe_arm_D_s0.pt --report bprna_new_report.json
```

**Wall-clock [E, from measured per-step timings]:** precompute ≈ 47 min wall at `n_jobs=16`
(8.15 CPU-h; 99.5% of it is the ArchiveII long tail). Training: 11.1 ms/step at L=150,
46.1 ms at L=320, +0.9% vs no physics, peak 2.24 GB — 24 GB is never binding. Minimum credible
version (D and A only, 3 seeds, short tier) ≈ **13 h**; full 4-arm matrix ≈ **27 h**.

**PRE-REGISTERED predictions**
- bpRNA-new REPORT: **arm D = 0.64–0.67** against arm E ≈ 0.645 and EternaFold 0.636. **This is a
  parity prediction, not a win.**
- RME: **arm D ≈ 0.80**, delta over arm E = **+0.00 ± 0.03**.
- 16S-LFO: **arm D ≈ 0.42**, range 0.36–0.50, against a physics floor of 0.388–0.43. Lowest-confidence
  number in this document; flagged as exploratory, not part of the headline.
- **Attributed LLM contribution (D − A): +0.005, 95% interval −0.005 to +0.02.**

**Falsifier, run FIRST (~35 min at 3 seeds).** 4,000 bpRNA sequences (L≤150, family-disjoint from
DEV), 8 epochs, arms D and A, 3 seeds each. Evaluate the paired per-sequence macro-F1 delta on a
1,000-sequence family-novel slice.
**Stop rule:** if `mean(D − A) ≤ max(0.01, 3σ_seed)` with a CI covering 0, **do not spend the
27 GPU-hours.** The proposer already ran the zero-context limit of this experiment (a per-cell
logistic combiner) and it **failed**: physics 0.789, physics+our-logit 0.775. Expect this to be
close.
Two free correctness gates in the same run: (a) D-zero must reproduce E — but assert it at the
*logit* level (`max|z_init − τ·logit(P)| < 1e-6`) **plus** an F1 equality under the shared decoder,
because the naive F1 assertion is false across decoders and passes *vacuously* if the BPP is
degenerate; (b) D-embshuf must lose materially to D — if it does not, the head is ignoring the LM
and copying the physics channel, which is the single most likely failure mode.

**Success for the wrong reason.** Arm D scoring 0.66 means nothing on its own — arm E already scores
0.645. The *only* interpretable quantity is the paired D−A and D−E deltas with CIs, plus the
"gold pairs recovered by D and not by E" fraction. If D beats A but both sit below E, that is a
**negative** result and must be reported as one. Note the proposal's own on-box data predicts
A < E (a learned physics-only combiner scored 0.789 vs 0.797 for raw physics), so
"D > A with both below E" is the **modal** outcome.

---

### Stage 4 — Exploratory, funded only if Stage 3's falsifier passes

Two options, in order of evidence:

**4a. Structured max-margin hinge over whole nested structures.** Adds a gradient about *competing
registers* that per-cell BCE structurally cannot produce: loss-augmented inference by the existing
nested DP, subgradient is a sparse ±1 matrix, no differentiable DP needed. Measured DP cost with
top-K=10 pruning: 2.7/5.8/28.5 ms at L=100/150/320. **[M]**
**Preconditions:** bound `|z|` — the deployed head's `|z|` p99 is **9.6–14.1** with max 27.6 while
the physics term is hard-clipped to ±9.21 by the ε=1e-4 clip, so the "physics dominates by default"
argument is quantitatively false as parameterised. A reviewer simulated `s = z + λψ` directly:
RME 0.666/0.747/0.785 at λ=1/2/4, **all below pure physics 0.797**. **[M]** Use `mean(z²)` (whose
gradient is 2z and grows where the pathology lives) rather than a probability-space KL (whose
gradient `(q−P)` *vanishes* exactly where the head is confidently wrong). ε is an undeclared
load-bearing hyperparameter that swings the result by 0.12 — put it in the sweep.
**Predicted:** RME +0.00 ± 0.03 over Stage 3. **Stop rule:** kill if λ*=0 on DEV or if the μ=0
ablation is indistinguishable from the full loss.

**4b. Distance channels alone (already inside Stage 3) plus a soft canonical *indicator*.**
Cheap, uncontroversial, no hard mask. Essentially free.

**Not funded:** dilated receptive field (see §9), covariation channels (see §9), 52k-corpus retrain
as a standalone headline (see §9 — it runs as arm C of Stage 3 instead).

---

## 5. Ablations that must accompany any reported number

Non-negotiable. A table without these is not submittable.

1. **Arm E (raw physics under the identical decoder).** Every model number is reported as a signed,
   paired delta against E, with a bootstrap 95% CI and a per-sequence win-rate.
2. **Arm A (physics-only head, embeddings zeroed, matched parameter count).** This is the arm that
   isolates the LLM. `D − A` is *the* LLM-attribution number. Note honestly that A is
   capacity-matched on paper only: 1,536 of 1,544 input weights receive no gradient signal. That is
   the right control for "does the information help" but not for "does the capacity help" — say so.
3. **Arm B (one-hot embeddings + physics).** Zablocki et al. (Brief Bioinform 26(2):bbaf137, 2025)
   benchmarked *our exact architecture* across six frozen RNA-LMs and concluded verbatim that
   *"no RNA-LLM provides significant improvements of transfer learning over a one-hot encoding"*
   **[P]**. If DGRNA does not beat one-hot cross-family, that is the finding. B gets 3 seeds, same
   as A and D, or gate (iii) is unmeasurable against noise.
4. **D-embshuf (weight-frozen, correct physics, decoy embeddings).** Stronger than a retraining
   ablation because capacity, optimisation and calibration are all held constant.
5. **D-zero (δ forced to 0)** — asserted at the logit level *and* at F1 under the shared decoder,
   with a non-vacuous gate (a degenerate all-zero BPP passes the naive version trivially).
6. **`gold pairs recovered by ours and not by physics`** — currently **4.4%** on bpRNA-new. Report
   after every run. It is the single best leading indicator of whether a hybrid has headroom under
   the measured 0.699 oracle bound.
7. **Negative controls:** random-init head, shuffled sequence, permuted labels. All must read ≈0.
8. **Seed variance:** mean ± sd over ≥3 seeds, next to every delta. Any claim below 3σ is not made.
9. **Masked / unmasked canonical columns**, side by side, with the HCV non-WC recall ceiling stated.
10. **ΔΔG(gold − MFE) column** on every experimental eval set, and results stratified into
    ΔΔG=0 / 0<ΔΔG≤3 / ΔΔG>3. On RME this immediately shows 2 of 7 molecules are definitionally won
    by any Turner-based method.

---

## 6. Evaluation protocol

### 6.1 Tiers, and their roles

| Tier | n | Labels | Role |
|---|---|---|---|
| **bpRNA-new** (`multimolecule/bprna-new`) | 5,401 | Rfam comparative | **HEADLINE.** Cross-family. Split cluster-disjoint into TUNE 2,700 / REPORT 2,701. |
| ArchiveII leave-one-family-out | 10 folds | comparative | Attribution tier; family is the unit of analysis. |
| RME | 7 | crystal/NMR/comparative | **Development set — see §6.3.** Per-molecule panel only. |
| 16S-LFO | 30 | comparative (CRW) | Long-tier probe. Circularity-flagged. |
| pdb-rna_secondary_structure (decontaminated) | ~87 | experimental | Optional hard/PK tier. 67% pseudoknotted — score PK-stripped and PK-included separately. |
| **`multimolecule/rivas`** | 430 | — | **DO NOT USE.** 318/430 are exact duplicates of our training pool; mean 15-mer containment 0.763. **[M]** It would manufacture a fake win. |

bpRNA-new decontamination against our **entire 48,969-sequence pool**, verified three ways **[M]**
(`_audit_eval_ceiling.json`): 0 exact duplicates; mean 15-mer containment 0.0031 with **0** sequences
≥0.5; **0/5,401** MinHash-linked at Jaccard ≥0.2. It is also internally non-redundant (5,354 clusters
for 5,401 sequences) and 0% pseudoknotted, so our nested decoder is not penalised.

### 6.2 Why 7 molecules is not enough

RME's per-molecule F1 sd is **0.253**, so the 95% CI on its own mean is roughly **±0.23** — the
current 0.312 has CI [0.145, 0.494]. Minimum detectable paired effect at 80% power, α=0.05, n=7 is
**0.069** in the most favourable case (highly correlated arms) and **0.17–0.25** at realistic
between-version variance. The exact paired sign-flip permutation floor is 2/2⁷ = **0.0156**, so no
RME result can ever be reported at p<0.01 regardless of effect size, and only 1,716 distinct bootstrap
resamples exist. **[M]**
By contrast bpRNA-new at n=500 gives SE ≈ 0.0115 and resolves ~0.019 paired; at n=2,701 it resolves
~0.005–0.010. **That is why the headline moves to bpRNA-new.**

Additional structural problems with RME as an arbiter, all measured:
- On **2 of 7** molecules (ADDRSW, RPS28B) the gold **is** the Turner MFE bit-for-bit (ΔΔG = 0.00)
  and RNAstructure reproduces it exactly — those two are definitionally won by any Turner-based
  method.
- All 7 golds have **zero crossing pairs**; ADDRSW's gold omits the 1Y26 L2–L3 kissing loop that
  defines the ligand-bound add-riboswitch fold. The labels are nested canonical projections drawn
  from the same modelling tradition as the baseline.
- ASH1-E1/E2A/RPS28B have no crystal/NMR provenance note, and adding real DMS to RNAstructure makes
  ASH1-E1 *worse* (0.723 → 0.691) — the signature of a gold that is not the dominant solution
  conformer. **Audit the provenance of these three before quoting 0.769 as "pure physics".**

### 6.3 RME is a burned development set. Say so in print.

RME7 has already been used to select, at minimum: MEA over thresholding (`physics_features.py`
hardcodes RME7 as its `validate()` target and its docstring records the choice); arithmetic over
geometric mean (0.8394 vs 0.7744); 3 engines over 2 (0.8394 vs 0.7739); γ; `w_llm`; `λ`; the
canonical mask (the argmax of a 25-config × 3-arm decoder sweep whose top five span exactly the
0.011 "gain" claimed); the helix filter; and `min_helix=2`. Writing a split hash today does not
un-burn it. **Every future RME number carries the label "development set, n=7" and its paired CI.**

### 6.4 Statistics to report, always

- **Macro-F1 (per-sequence mean) primary**, micro secondary, **plus per-Rfam-family macro-F1**.
- **Paired delta versus physics** (ours − ViennaRNA and ours − EternaFold on the *identical*
  sequences, *identical* decoder), with a 10,000-resample bootstrap 95% CI and a per-sequence
  win-rate. Never two independent means.
- Family as the unit of analysis on LFO tiers (30 phylogenetically correlated 16S sequences are not
  30 independent samples).
- Mean ± sd over ≥3 seeds.
- n, and the minimum detectable effect at 80% power, printed next to every mean.
- Label coverage fraction next to every "family-disjoint" claim (see §7 item 5).

---

## 7. Pre-commitments against a second inflation

We bind ourselves to these. Each corresponds to something already done, or nearly done, in this
project.

1. **No headline from n=7.** RME is a per-molecule panel with CIs. The headline tier is
   bpRNA-new-REPORT.
2. **No mean without its paired CI and its n.** Worked example we will not repeat: the ensemble's
   +0.042 over ViennaRNA on RME has CI [−0.037, +0.142] and is carried entirely by GLYCFN; drop that
   molecule and it is −0.003.
3. **One decoder across all arms**, hyperparameter tuned per-arm on DEV only. The same ViennaRNA BPP
   scores 0.7975 / 0.7523 / 0.7494 under MEA(γ=1) / nested-DP(τ=0.1) / greedy(τ=0.1), and
   RNAstructure's 0.606 used `Fold -m 1` — a third decoder. That 0.045 spread exceeds every effect
   anyone here predicts. **τ=0.1 is a leakage-era hyperparameter and is not imported.**
4. **Checkpoint selection on a family-disjoint dev set**, with the held-out families named, selection
   metric = **macro**-F1 (not micro — a single long rRNA in dev otherwise outweighs hundreds of
   tRNAs). Note: "select on dev-F1 minus ViennaRNA-F1" is a **mathematical no-op** for argmax
   (ViennaRNA's dev score is a constant); if a physics-aware selection signal is wanted, use
   **per-sequence win-rate versus ViennaRNA**.
5. **Publish label coverage with every disjointness claim.** Rfam labels are recoverable by exact
   sequence match only: **76%** of the bpRNA half, **26%** of the ArchiveII half, **11%** (595/5,401)
   of bpRNA-new. bpRNA-new's *sequence* novelty is verified on all 5,401 by three methods and is
   airtight; its *family* novelty is verified on 11%. State both, every time. Also delete from TRAIN
   every unlabeled sequence that MinHash-clusters with a dev sequence.
6. **Drop Purine / c-di-GMP-I / Glycine from training, or do not report an RME mean.** Verified: all
   three are present in `fam_train` **[M]** — they are the Rfam families of ADDRSW, CIDGMP and
   GLYCFN. Adding `bprna_rfam_clean.json` silently converts 3 of 7 RME molecules from family-novel to
   family-present. And we do not get to have it both ways: booking a data-breadth gain on a family we
   decontaminated against is the same class of error as the 0.898.
7. **Decontaminate the physics arm too.** EternaFold is an ML model fit on Rfam-derived structures
   and Eterna chemical-mapping data. Nobody has checked bpRNA-new or RME against *its* training set.
   A paper claiming "physics beats the deep model on decontaminated data" that decontaminates only
   the deep model's corpus has an obvious hole. If in doubt, lead with the Turner-only
   (ViennaRNA + RNAstructure) result.
8. **No claim below 3× the measured seed sd**, and no single-seed bootstrap over sequences (that is
   pseudo-replication: it contains zero training-run variance).
9. **Pre-registration thresholds come from DEV, never from the eval set.** The proposed 8%
   unique-recovery gate was ~2× a number measured on bpRNA-new itself.
10. **Any physics-anchored number ships with its ablation matrix attached, permanently.** Including
    the `w_llm = 0` / `δ = 0` arm and the 4.4% unique-recovery statistic. Reporting anything above
    the measured 0.699 three-way oracle is prima facie evidence of a bug or leakage and will be
    treated as such.
11. **Disclose benchmark-class circularity up front:** golds are nested canonical projections;
    the CRW/ArchiveII 16S gold and most Rfam SS_cons labels are comparative-covariation products, so
    scoring a covariation- or alignment-fed method against them is the reactivity-circularity ban
    transposed; and **DGRNA was MLM-pretrained on public RNA sequence corpora that may contain
    bpRNA-new SEQUENCES (never their structure labels)**. Say all of this before a reviewer does.
12. **No silent failures.** Stamp `norm`/`arch`/`n_phys`/`seed`/`phys_window_policy` into every `.pt`
    and assert on load; `assert P.sum() > 0` on every partition function; and any correctness gate
    must be one a degenerate pipeline cannot satisfy.
13. **Erratum for `compare_backbones.py:415`.** Every previously published number from that path used
    a crossing-permitting greedy decoder that is not the shipped route. This is a correction, not a
    quiet edit.

---

## 8. What we should tell George

> You were right about the 0.898 — it was homolog leakage, and we have now proved it three
> independent ways (16S in TRAIN; leave-family-out collapse 0.878 → 0.261, *below* the 0.388
> thermodynamic floor; and 0.312 on a 7-molecule experimental set where pure thermodynamics gets
> 0.769). We went looking for the recovery and the honest answer is uncomfortable: **on genuinely
> cross-family data our frozen-LM head scores 0.380 while ViennaRNA scores 0.645, and every attempt
> we made to add the LM on top of physics measured zero or negative** — post-hoc probability fusion
> peaked *below* the physics baseline, an energy-space injection was monotone harmful, and a
> per-cell combiner went 0.789 → 0.775 when we added our logit. Only 4.4% of gold pairs are
> recovered uniquely by our model, and a perfect oracle over our head plus both physics engines caps
> at 0.699. So **0.89 is not reachable honestly — it does not exist in the cross-family literature
> for any method**, and our target is now parity with thermodynamics at **0.64–0.67**, which nobody
> has yet demonstrated for a frozen RNA language model. The plan is: (1) ship a physics decoder this
> week, zero training, which takes us 0.38 → ~0.66 and belongs entirely to ViennaRNA — we will say
> so; (2) spend ~13 GPU-hours on a pre-registered ablation matrix (physics-only head, one-hot head,
> LM+physics, embedding-shuffle) that measures what the LM actually adds, with a stop rule if it is
> zero. **A rigorous null is the expected outcome and we are prepared to publish it.** We also found
> two bugs you should know about: the headline evaluation path used the wrong decoder, and our
> checkpoint selection is still a second, unfixed leakage channel (100% of validation families are
> also in train).

---

## 9. Rejected ideas, and the specific objection that killed each

**9.1 Covariation / MSA channels (CovGate) — rejected.**
The single supporting measurement (16S RNAalifold 0.429 → 0.821) was decomposed by re-folding the
*same* alignments with the covariation term switched off (`cv_fact=0, nc_fact=0`): it still scores
**0.724**, so ~75% of the gain is homology-averaged Turner thermodynamics, not covariation. On
ADDRSW covariation is actively harmful (0.952 off vs 0.895 on) and on CIDGMP and GLYCFN it
contributes exactly 0. **[M]** The stated mechanism ("MI answers with whom") fails precisely where
the register failure lives: MI-APC top-1 partner accuracy is **0.00** on HCV_domain2 and 0.20 on
GLYCFN, at or below our current head (0.18 / 0.25). **[M]** 3 of 7 RME molecules have no Rfam family
at all; HCV's family has one full region with chance-level MI (AUC 0.554). The only tier where it
wins (16S) has a comparative-analysis-derived gold *and* an alignment whose columns encode that same
analysis — our own circularity ban, transposed. It also opens a new leakage channel (Rfam homolog
retrieval re-imports training sequences) and is chicken-and-egg: getting the register right requires
an alignment that already has it right. Cost: 45–84 GPU-h plus a greenfield Infernal/MMseqs2 install
(none of `cmalign`/`cmscan`/`cmbuild`/`mmseqs`/`Rfam.cm` exist on this box) plus a 35 GB download,
for a self-predicted **+0.02**, and a 1,500–4,500× inference regression (30–90 s/query vs 19.5 ms).
*Salvage:* alignment-averaged BPP is a real, large, previously unmeasured effect — but it belongs to
the physics-channel arm, not to a covariation claim.

**9.2 Dilated receptive field / SIB-Head hard constraints — rejected.**
Its own Stage-0 kill criterion **already failed** on cached data: canonical-restricted top-|gold|
precision on RME7 is **0.3134**, byte-identical to the unmasked 0.3134, against a pre-registered
threshold of 0.40. **[M]** The head has already learned chemistry — predicted probability on
canonical vs non-canonical cells is separated **4×–17×** on every molecule, and the nt-identity probe
reads 99.4%. The register statistic that *sizes* the dilation (radius 33, halo 8→33, tiled-exactness
re-gate, 1.32× tile cost) is at chance against a matched null (33.8% vs 28.6%; observed median shift
18 nt vs null 26 nt; **below** chance on HCV). **[M]** The receptive-field arithmetic is also wrong
for the head that serves 5 of 7 RME molecules: InstanceNorm2d normalises over the whole H×W map, so
measured gradient support at L=60 is **all 60 tokens**, not 11 — a global path already exists and
demonstrably does not fix register. Engineering: halo 33 + SIB head **OOMs** at B=16/L=320 on the
24 GB card and breaks the byte-exact tiling equality (measured 0.000e+00 at halo 8) that Part B rests
on. *Salvage:* the log-distance/RBF channels, which are folded into Stage 3.

**9.3 Structured-hinge energy-loss as a standalone proposal — folded into Stage 4a, not funded
separately.** Its "the model IS ViennaRNA at step 0" guarantee is false at the reported metric
(nested-DP@0.1 on the same BPP = 0.7523 vs MEA(γ=1) = 0.7975), so its only pipeline-correctness
assertion fires on the first sequence — and that assertion was the thing meant to catch the
crop/ψ-misalignment bug the author himself called the scariest failure mode. Direct simulation of the
proposed score gives RME 0.666/0.747/0.785 at λ=1/2/4, **all below pure physics 0.797** **[M]**,
because `|z|` (p99 9.6–14.1, max 27.6) outguns the ε-clipped physics term (±9.21) by 1.5–3×, and the
KL regulariser's gradient `(q−P)` vanishes exactly where the head saturates. Repairing it
(bound `z` with `mean(z²)`, share the decoder, exempt low-P cells) turns it into Stage 3 plus one
loss term — which is how it is scheduled.

**9.4 The 52k-corpus retrain as a standalone headline — demoted to arm C of Stage 3.**
Its own honest prediction is bpRNA-new ≈ 0.45–0.47, i.e. still **0.16–0.19 below physics**; the gain
over the physics bar is negative. Its RME arithmetic is internally inconsistent (0.42 is computed
from a *pre*-decontamination novelty split while the mandatory gate removes exactly those three
families; the consistent number is **0.355**, inside the current 95% CI of 0.312). Two named
artifacts do not contain what the plan needs: `clusters_thr0.2.json` holds 41,087 ArchiveII ids and
**zero** bpRNA ids, and `_audit_rfam_families.json` persists no per-sequence TRAIN family map. **[M]**
The sampler as specified (`rng.choice(..., replace=False, p=...)`) does not give the intended
marginals (largest cluster 698 draws vs a 203 target). **[M]** Cost was re-estimated at **50–84 h**
once the forgotten tiled arm, the re-embedding pass and 3 seeds are counted, not 17 h. And the corpus
adds 1,332 compact Rfam ncRNA families and **zero** mRNA-cis-element or viral-IRES families — no
mechanism reaching the RME molecules we actually fail on. *Salvage:* its hygiene half is Stage 0, and
it caught the Purine/Glycine/c-di-GMP leakage hazard, which is the single most valuable finding in
that proposal.

**9.5 E2Efold-style unrolled constraint layers — not proposed, and correctly so.**
Published cross-family F1 **0.036** on bpRNA-new (precision 0.047, recall 0.031) — the worst entry in
the RFold benchmark **[P]**. RFold's successor row/column softmax reaches 0.977 in-family and 0.616
cross-family, still below 2006-vintage CONTRAfold's 0.661. Our decoded output is *already* a valid
non-crossing matching with min-sep; the only validity gap left is chemistry, worth +0.0115.

**9.6 Hard canonical masking as a default — rejected (kept as an ablation row).** See §4 Stage 2.

**9.7 `multimolecule/rivas` as an OOD tier — rejected.** 318/430 exact duplicates of our training
pool. **[M]** Using it would manufacture a fake win of exactly the 0.898 kind.

---

## Appendix A — Where the panel disagreed, and how it was resolved

| Question | Positions | Adjudication |
|---|---|---|
| Rank physics-decode or BPP-input-channel first? | Judges 1 & 3: physics-decode. Judge 2: BPP-channel (it is the only proposal that *attributes*). | Both, in that order. Physics-decode is ~1000× cheaper and already measured; it also establishes the baseline the attribution experiment must beat. Judge 2's substantive point is honoured by making Stage 3 the scientific core. |
| Is the ViennaRNA overflow bug real? | Two reviewers measured all-zero BPP above L≈1313. One could not reproduce it on the RME 16S. | Structure-dependent, and silent. Apply the rescale fix and the `assert P.sum() > 0` unconditionally; re-measure every long-tier physics number. |
| Is "the LLM contributes 0.000" established? | PEM proposal: yes, three ways. Reviewer: the refutation runs through `decode_mea`'s `q_i`, which our uncalibrated map (row sums to 5.6) destroys by construction. | Probably true, not yet established. Re-run all three refutations after a Sinkhorn projection (~20 min). Calibrated fusion still peaks at w=0, so expect the negative to stand. |
| Is the register diagnosis sound? | Forensics: 65.4% / 33.8% enrichment. Reviewer's matched null: 28.6% chance, ~1.3σ. | The qualitative description survives; the quantitative enrichment does not. It may motivate a loss term (Stage 4a) but must not size an architecture (§9.2). |
| Is the canonical mask "free"? | Audit: +0.0115, zero recall cost. Reviewer: it deletes 5 real non-WC HCV gold pairs and the zero-recall-cost is an artifact of scoring 0.000 there. | Ablation row, not default. |

---

*Written 2026-07-23. All `[M]` numbers are reproducible from the named scripts under
`/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/`.*
