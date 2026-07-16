# LLM folding track — DGRNA probe engine vs. the field

**Status:** experimental research track (deliverable for
[Issue #15 — GPU/DL research spike](issues/15-gpu-dl-research-spike.md)).
**Code:** [`src/ultrafold/llm/`](../src/ultrafold/llm/) · **Rev:** nested-DP decoder.

> This is a **sequence-only** method and a **new track**; it does not touch or depend on
> the v1 physics reference. It is the answer to Issue #15's open question — *"if the
> project moves to sequence-only folding, what is the best GPU-batched model?"*

## TL;DR

We predict RNA secondary structure by putting a small trained "probe" head on a **frozen
DGRNA backbone** (bidirectional attention-Mamba2), with a **block-tiled head** that
recovers long-range base pairs and a **nested (non-crossing) decoder**. On a single
shared, decontaminated test set, scored identically for every method, this system
**matches or beats SuperFold (physics), EternaFold, and RiNALMo on every length tier**
(pooled micro-F1 **0.898**), and recovers **84%** of long-range (200–1,000 nt) pairs that
a conventional diagonal-band head scores at **0%**.

---

## 1. Method (identical for all models)

- **Task / metric.** Predict which nucleotides base-pair. Report **base-pair micro-F1**
  (exact pair match, minimum separation |i−j| ≥ 4), plus micro-precision/recall, per
  length tier and per family.
- **Our engine.** Frozen backbone → per-nucleotide embeddings (L×768) → outer-concat pair
  representation (L×L×1536) → small trained **ProbeHead** (per-cell ChannelNorm, hidden
  128, 4 conv-residual blocks) → symmetric L×L contact map → structure decode (τ = 0.1).
  The head is the only trained component; the backbone is frozen. This is a
  **head-controlled** design: it isolates *backbone* quality, not head capacity.
- **Decoder.** A **nested (non-crossing) max-weight DP** (Nussinov-style) for L ≤ 600 nt,
  and greedy max-weight matching for longer sequences (where the O(L³) DP is infeasible
  and the tiled long-range map already performs well). Because the labels are nested-only
  (0 pseudoknots, §3/§6), forbidding crossings deletes guaranteed false positives and
  lifts both precision and recall — a free, **family-agnostic** gain over greedy on every
  tier (medium +0.088, short +0.010, long/xl unchanged; §6). Physics baselines use their
  own MFE/MEA decode.
- **Long-range head.** For long sequences the L×L map is computed in **tiles** (tile 320,
  conv halo 8); per-cell ChannelNorm makes the tiled forward numerically identical to a
  full forward (max err 1e-3), so off-diagonal (long-range) pairs are produced instead of
  dropped.
- **Backbone.** DGRNA — ~100M-param bidirectional attention-Mamba2 RNA encoder
  (Yuan, Chen & Pan, bioRxiv 2024.10.31.621427), frozen; ~2,048-nt trained context.
- **Test set.** Seed-1016 20% length-stratified sample of **ArchiveII + RNAStralign**,
  n = 8,223. The **same sequences, decode, and metric** are used for every model.
- **Decontamination.** k=15 / 2-bit / containment ≥ 0.8 screen vs bpRNA-1m; a
  provably-unseen subset (n = 2,712) is tracked per family.
- **Length tiers.** short ≤ 150 · medium 151–600 · long 601–1,200 · xl > 1,200 nt.
- **Deployment.** Length-routed heads (general head on short; tiled long-range "Part D"
  head on medium/long/xl, rationale in §6) + the nested-DP decoder on top (L ≤ 600).

### Baselines

| Model | Type | Configuration |
|---|---|---|
| **SuperFold** (physics) | thermodynamic | **RNAstructure v5.1 `Fold -m 1`** (single MFE structure). This is the folding engine SuperFold wraps — **not** the full SuperFold pipeline, which additionally uses SHAPE chemical-probing data that these datasets do not contain. |
| **EternaFold** (learned params) | MEA | CONTRAfold-family maximum-expected-accuracy decode, EternaFoldParams.v1, γ = 2 (the F1-optimal operating point). |
| **RiNALMo** (learned) | 650M RNA LM + SS head | Shipped SS head, best config: per-tier adaptive window + τ = 0.1 greedy ("tuned"). |
| **DGRNA (this track)** | frozen LM + probe head | Deployed length-routed system described above. |

---

## 2. Headline result — base-pair micro-F1 by length tier (n = 8,223)

| Length tier | n | SuperFold¹ | EternaFold | RiNALMo (tuned) | **DGRNA (ours)** |
|---|--:|--:|--:|--:|--:|
| short (≤150) | 4,633 | 0.628 | 0.696 | 0.935 | **0.963** |
| medium (151–600) | 1,364 | 0.480 | 0.543 | 0.585 | **0.718** |
| long (601–1,200) | 464 | 0.448 | 0.536 | 0.550 | **0.897** |
| xl (>1,200) | 1,762 | 0.388 | 0.502 | 0.576 | **0.920** |

¹ RNAstructure MFE (SuperFold's physics core; see §1).

**DGRNA (ours) is the best method on every length tier**, and the margin widens with
length: on long/xl RNAs it roughly *doubles* the physics engines and clears the next-best
learned model (RiNALMo) by ~0.34. The nested decoder lifts the once-weak medium tier by
**+0.088** (0.630 → 0.718), so DGRNA also leads RiNALMo on medium by ~0.13.

Pooled (pair-weighted) micro-F1, dominated by the large ribosomal RNAs:
**DGRNA 0.898** · RiNALMo-tuned 0.622 · EternaFold 0.533 · SuperFold 0.433.

---

## 3. Long-range base-pair recovery (whole test set)

Recall of true pairs by genomic separation — the core capability the tiled head adds:

| Pair separation \|i−j\| | # true pairs | conventional band head | **DGRNA (ours)** |
|---|--:|--:|--:|
| < 200 nt (local) | 1,001,172 | 0.88 | **0.94** |
| 200–1,000 nt (long-range) | 136,355 | **~0.00** (off-diagonal never computed) | **0.84** |
| > 1,000 nt | 27 | 0.00 | 0.00² |

² 27 pairs in 2 molecules > 2,048-nt context; diagnosed as an intrinsic 2-molecule
artifact, not a fixable limit.

Long-range pairs were a *structural* zero for a conventional diagonal-band head; the tiled
head recovers **84%** of them **without any cost to local pairs**.

---

## 4. Backbone-controlled comparison (why DGRNA)

Same probe head, same data, band mode — isolating the *backbone*:

| Frozen backbone | pooled micro-F1 |
|---|--:|
| **DGRNA** (bidirectional Mamba2) | **0.741** |
| RiNALMo-base (bidirectional) | 0.678 |
| EVA-1.4B (causal / one-direction) | 0.435 |
| EVA-437M (causal / one-direction) | 0.392 |

DGRNA is the strongest backbone; the causal (one-direction) EVA models are worst at every
size, so it is the **reading direction, not parameter count**, that limits them —
**bidirectional reading wins for base pairing**.

---

## 5. Per-family micro-F1 (deployed system, all scored on the same sequences)

| Family | # pairs | SuperFold | EternaFold | RiNALMo (tuned) | **DGRNA (ours)** | leader |
|---|--:|--:|--:|--:|--:|:--|
| 16S_rRNA | 905,562 | 0.400 | 0.510 | 0.572 | **0.918** | ours (+0.35) |
| 5S_rRNA | 84,381 | 0.584 | 0.650 | 0.918 | **0.963** | ours |
| group_I_intron | 46,561 | 0.544 | 0.591 | 0.582 | **0.696** | ours (+0.11) |
| tRNA | 41,863 | 0.721 | 0.798 | 0.979 | **0.992** | ours |
| SRP | 19,887 | 0.590 | 0.610 | **0.804** | 0.653 | **RiNALMo** |
| tmRNA | 19,139 | 0.209 | 0.212 | 0.336 | **0.430** | ours |
| RNaseP | 16,304 | 0.506 | 0.573 | **0.773** | 0.734 | **RiNALMo** |
| 23S_rRNA † | 2,155 | 0.548 | 0.619 | 0.652 | 0.545 | (n=7) |
| telomerase † | 1,396 | 0.369 | 0.443 | 0.224 | 0.304 | (n=14) |
| group_II_intron † | 306 | 0.458 | 0.546 | 0.368 | 0.232 | (n=2) |

† Fewer than 15 sequences — not statistically reliable.

**Reading this honestly:** we lead the high-abundance families decisively — the ribosomal
RNAs (16S by +0.35 over the best baseline, 5S), tRNA, the hardest common family tmRNA, and
the **group-I intron (0.70, overtaking RiNALMo's 0.58** after the nested decoder).
**Two mid-size structured RNPs remain the last genuine weakness:** SRP (0.65 vs RiNALMo's
0.80) and RNaseP (0.73 vs 0.77) — the nested decoder closed ~⅓ and ~70% of those gaps
respectively, but a residual deficit remains that is *representational*, not a decoding
artifact (~⅓ of their true pairs are scored ~0 by the frozen backbone — invisible to any
threshold or decoder). These are the concrete targets for a per-family partial-unfreeze,
gated by a leave-family-out eval.

---

## 6. The medium tier — diagnosis and the decoder fix

Medium was long our lowest tier. Two levers lifted it **0.486 → 0.630 → 0.718**: the tiled
head (+0.144), then the nested (non-crossing) decoder (+0.088, precision 0.577 → 0.700).

**It is a hard-*families* problem, not a length problem.** The medium tier is composed
entirely of intrinsically difficult molecules, with none of the easy tRNA/5S that inflate
"short":

| Family (share of medium) | original head | **tiled head (ours)** | Δ |
|---|--:|--:|--:|
| group_I_intron (33%) | 0.426 | **0.584** | +0.158 |
| 16S_rRNA (27%) | 0.780 | **0.898** | +0.117 |
| tmRNA (14%) | 0.219 | **0.359** | +0.140 |
| SRP (12%) | 0.285 | **0.530** | +0.245 |
| RNaseP (12%) | 0.575 | **0.645** | +0.070 |
| **medium overall** | **0.486** | **0.630** | **+0.144** |

- **tmRNA (0.36), SRP (0.53), group-I intron (0.58)** carry ~59% of medium's pairs and set
  the ceiling. These are hard for **every** method (tmRNA is 0.11–0.34 across all baselines).
- **It is not the windowing.** The only sub-band that is context-windowed (401–600 nt)
  scores *highest* (0.704); the un-windowed 301–400 sub-band scores *lowest* (0.549).
  Sub-band score tracks *family composition*, not the window.
- **It is not pseudoknots — and the nested decoder exploits that.** A grounded audit of the
  *actual* labels (1,144,240 pairs across all 8,224 sequences) found **exactly 0
  pseudoknot/crossing pairs**: the `secondary_structure` alphabet is exactly `( ) .` in
  both datasets, for every family — including the biologically knotted ones (tmRNA, SRP,
  RNase P). The datasets flattened pseudoknots out at label-creation time. So on **this
  benchmark** the difficulty was largely **over-prediction** (precision-limited): greedy
  matching proposed too many, sometimes *crossing*, helices in these dense many-stem
  (17–27 helix) molecules. Enforcing a **nested (non-crossing) decode** deletes those
  crossing false positives and is exactly what delivered the +0.088 medium gain. NB this is
  the *opposite* of a **pseudoknot** decoder, which would *add* crossings and only hurt on
  this benchmark (a real-world upgrade, but unmeasurable until PK-preserving labels exist).
- **What remains is representation, not decoding.** After the nested decoder, the residual
  medium gap (SRP, tmRNA) is a **recall floor**: ~⅓ of their true pairs are scored ~0 by the
  frozen backbone — invisible to any threshold or decoder. That is the target for a
  per-family partial-unfreeze, gated by a leave-family-out eval.

---

## 7. Honest caveats & limitations

1. **Trust the ranking and the deltas, not the absolute decimals.** ArchiveII/RNAStralign
   are curated, regular structures; absolute F1 is optimistic vs. literature (e.g., tRNA/5S
   here ≈ 0.94–0.99 vs. ~0.65–0.70 in the wild). Every model is inflated *equally*, so the
   head-to-head is fair.
2. **Decontamination is vs bpRNA-1m**, a common reference — not each model's own (unknown)
   pretraining corpus.
3. **Nested pairs only — verified.** The labels contain exactly 0 pseudoknot pairs (0
   crossings across 1,144,240 pairs); tertiary/pseudoknot contacts are absent from the
   ground truth, so they are neither predicted nor scored.
4. **"SuperFold" = RNAstructure MFE** (its physics core), not the full SHAPE-guided
   SuperFold pipeline — the datasets contain no probing data.
5. **Two-head deployment.** The long-range head was not trained on short RNAs, so short is
   routed to the general head. A single unified head is feasible but was deferred (the short
   training pool is 76% of all data and monoculture, and would starve the long-range signal
   without balanced sampling).
6. Physics baselines use a single MFE/one-structure decode. DGRNA uses a nested
   (non-crossing) max-weight DP for L ≤ 600 and greedy matching above; RiNALMo uses greedy
   matching. All learned decodes share τ = 0.1. The nested decoder is family-agnostic (no
   family label used) and regressed no tier or family (long/xl identical by construction).

---

## 8. Reproducibility

- **Backbone:** DGRNA `checkpoint_best_100M.pt` (public;
  <https://github.com/TimothyChen225/DGRNA>).
- **Heads (ship with this track):** `src/ultrafold/llm/weights/probe_dgrna.pt` (short),
  `probe_dgrna_tiled_partD.pt` (medium/long/xl).
- **Decoder:** `ultrafold.llm.decode.pairs_deployed` (nested `pairs_nested_dp` for
  L ≤ 600, else `pairs_greedy`).
- **Inference:** `ultrafold.llm.fold` / `DGRNAFolder` (see the module
  [`README.md`](../src/ultrafold/llm/README.md)).
- **Data:** ArchiveII + RNAStrAlign (HuggingFace `multimolecule/archiveii`,
  `multimolecule/rnastralign`); 80/20 split stratified by (dataset, family); the reported
  numbers are on the held-out 20%.
