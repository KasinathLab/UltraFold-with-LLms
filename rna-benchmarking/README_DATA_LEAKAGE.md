# Data Leakage in the DGRNA Probe-Head Benchmark — Evidence Report

**Scope:** `rna-benchmarking/` (frozen DGRNA backbone + trained probe head).
**Date:** 2026-07-23.
**Purpose:** document *what went wrong with the data and how we know*. This report contains **no remediation plan** — it is the evidence record only. The plan lives in a separate document.

---

## 1. Bottom line

**Our headline number (pooled F1 = 0.898) measured memorization, not folding.** George's PR #17 review raised exactly this concern. It is confirmed, quantified at scale, and worse than the review assumed.

Four independent measurements, on four different held-out regimes, now agree:

| measurement | n | our model | sequence-only thermodynamics |
|---|---|---|---|
| Original pooled benchmark (family-stratified split) | 8,224 | **0.898** | — |
| Leave-16S-out (16S removed from training) | 80 | **0.260** | **0.388** |
| RME evidence-free external set | 7 | **0.312** | **0.769** |
| **bpRNA-new** (cross-family, decontaminated) | 500 | **0.380** | **0.606** RNAstructure / **0.636** EternaFold |

**Every time the answer key is removed, we land below sequence-only thermodynamics.** The paired delta on bpRNA-new is **−0.226 (95% CI −0.251 to −0.201)**; we beat physics on 17.2% of sequences and score exactly 0.000 on 13.2%.

The single cleanest demonstration is a same-model, same-decoder, same-day contrast:

| evaluated on | mean F1 |
|---|---|
| 50 sequences from our own cluster-disjoint test split | **0.896** |
| 7 leakage-free RME molecules | **0.308** |

Identical checkpoints, identical decoder, run minutes apart. **0.59 F1 apart.** The only variable is whether the test molecule's family was in training.

---

## 2. The mechanism

### 2.1 The split itself (confirmed in code)

`train_probe.py::split_train_test()` buckets rows by `(dataset, family)` and takes a 20% per-bucket sample as TEST, with the complement as TRAIN. **Every family — and all of its near-identical homologs — is therefore present on both sides by construction.**

ArchiveII + RNAStrAlign are dense with homologs: hundreds of 16S rRNAs from different species at >90% identity. A test 16S has dozens of near-twins in training.

Concretely: **`16S_rRNA-E.coli` — the exact molecule, the exact sequence — is in the TRAIN split.** We benchmarked on a molecule we trained on.

### 2.2 The root cause is the corpus, not the code

The split function is only half the story. The legacy corpus **cannot support a family-disjoint split at all**:

| corpus | sequences | distinct real Rfam families | clans |
|---|---|---|---|
| ArchiveII + RNAStrAlign (legacy) | 24,108 | **19** | 7 |
| bpRNA_RFAM (added later) | 28,458 | **1,332** | 110 |

Family labels recovered by exact-sequence match against `multimolecule/rfam` (20,051,822 rows carrying family and clan); 21,612 of 28,458 bpRNA sequences (75.9%) labeled. See `_audit_rfam_families.json`.

With 19 families, *any* split large enough to be worth reporting puts relatives on both sides. The stratification bug made it certain, but the corpus made it unavoidable.

### 2.3 Why the existing decontamination screen did not catch it

There is a screen (`train_probe.py:148-161`): drop a training sequence if ≥80% of its 15-mers appear in the test 15-mer universe. That catches **near-identical twins only**. Two 16S from different phyla share far less than 80% of their 15-mers, so **family homologs pass straight through**. The screen was never designed to address family leakage and should not have been trusted to.

### 2.4 Two further defects that actively reward memorization

- **In-family checkpoint selection** (`train_probe.py:163-166`, and identically at `train_probe_tiled.py:150-152`): `val_rows = shuffle(train_pool)[:val_n]`. The validation slice is drawn from the *same families* as training — measured: VAL families ⊆ TRAIN families, in every configuration. We were selecting the weights that memorize best.
- **No weight decay, no dropout, no early stopping** (`train_probe.py:177`: plain `Adam`).

---

## 3. Evidence chain

### 3.1 bpRNA-new — the powered cross-family measurement

`multimolecule/bprna-new`: 5,401 sequences from Rfam 14.2 families deliberately excluded from bpRNA-1m. Verified against our **entire 48,969-sequence training pool** on four independent criteria:

| decontamination check | result |
|---|---|
| exact duplicates | **0** |
| mean 15-mer containment | **0.0031** |
| sequences at containment ≥0.5 | **0** |
| linked by MinHash Jaccard ≥0.2 (the same criterion that built our split) | **0 / 5,401** |

Also: 0% pseudoknotted (our nested decoder is not penalized), median length 92 nt, internally non-redundant (5,354 clusters for 5,401 sequences).

Measured on a deterministic n=500 subsample (`_audit_ours_bprnanew.json`, `_audit_physics_bprnanew.json`):

| method | macro-F1 |
|---|---|
| ours (deployed tier routing) | **0.380** (95% CI 0.357–0.402) |
| RNAstructure `Fold` seq-only | 0.606 |
| EternaFold | **0.636** |

By tier: short (≤150 nt, band head) ours 0.399 vs physics 0.620; medium ours 0.266 vs 0.521. **The n=7 RME result was not a small-sample fluke** — it reproduces at n=500 with a tight confidence interval.

Note the correct bar is **EternaFold (0.636)**, not RNAstructure. Any future comparison must use the stronger baseline.

### 3.2 Complementarity — how little we actually contribute

Of 11,627 gold pairs on the n=500 bpRNA-new sample (`_audit_headroom.json`):

| recovered by | pairs | share |
|---|---|---|
| **only by us** | **517** | **4.4%** |
| only by RNAstructure | 4,276 | 36.8% |
| by both | 4,027 | 34.6% |
| by neither | 2,807 | 24.1% |

A perfect per-sequence oracle choosing between our model and EternaFold scores 0.658 — only **+0.022** over EternaFold alone. An oracle over the **two physics engines** scores 0.685. *The two thermodynamic methods are more complementary to each other than our model is to either of them.* Naive combination hurts: union 0.541, intersection 0.411, both below physics alone.

### 3.3 Leave-16S-out

`probe_lfo_16S.pt` (trained with 16S excluded) scored on the 16S test set (`shape_benchmark/eval_lfo_honest.py`, n=80; physics on the same 30):

| | micro-F1 | macro-F1 |
|---|---|---|
| Deployed head (16S **in** training) | 0.878 | 0.876 |
| Physics floor (RNAstructure seq-only) | 0.388 | 0.407 |
| LFO head (16S **held out**) | **0.260** | 0.294 |

**Memorization premium = +0.62.** The LFO head lands *below* the physics floor: 23S and 5S rRNA remained in training, yet almost no rRNA-general skill transferred. A pre-registered prediction of 0.55–0.70 for this head was wrong — the collapse is far more complete than we expected.

### 3.4 The RME external set

Seven RNAs with both chemical-probing reactivity and an independent reference structure, from `lulab/RME`: 3 riboswitches (ADDRSW, CIDGMP, GLYCFN), a viral IRES domain (HCV_domain2), 3 yeast mRNA elements (ASH1-E1, ASH1-E2A, RPS28B). Decontaminated against the full training universe (≤1.9% 15-mer overlap), all fully nested.

| RNA | ours | RNAstructure seq-only | RNAstructure +evidence | UltraFold +evidence |
|---|---|---|---|---|
| ADDRSW | 0.698 | 1.000 | 1.000 | 0.955 |
| CIDGMP | 0.233 | 0.690 | 0.769 | 0.815 |
| GLYCFN | 0.353 | 0.535 | 0.762 | 0.736 |
| HCV_domain2 | **0.000** | 0.868 | 0.868 | 0.909 |
| ASH1-E1 | 0.232 | 0.723 | 0.691 | 0.353 |
| ASH1-E2A | 0.087 | 0.566 | 0.600 | 0.407 |
| RPS28B | 0.581 | 1.000 | 1.000 | 0.905 |
| **MEAN** | **0.312** | **0.769** | **0.813** | **0.726** |

Worst of four methods on unseen RNA. HCV = 0.000 is a genuine out-of-distribution failure, not a bug: 21 cells ≥0.5, max probability 0.984, top-5 predictions all false, median gold pair ranked 237 of 4,186 candidates.

### 3.5 The diagnostic signature

We are **best exactly where physics is worst** (16S: ours 0.88 vs physics 0.35) and **worst exactly where physics is best** (small riboswitches: ours ~0.31 vs physics 0.77). A model that had learned to fold would track *difficulty*. Ours tracks *what it memorized*.

Length is ruled out: short RNAs were our best tier in-distribution (0.963), and the RME molecules are all short (<200 nt) yet score 0.312. Same length regime, opposite result. The only variable is family novelty.

---

## 4. Alternatives tested and rejected

1. **Decoder miscalibration.** Swept τ on RME: 0.312 (τ=0.1) → 0.316 (best global τ); an **oracle picking the best τ per RNA** reaches only 0.352. A full 25-variant decoder sweep (threshold / greedy / nested-DP × 5 τ values × with/without canonical mask) tops out at **0.323**. HCV stays 0.000 at every τ. Decoding is worth ≈ +0.011; the collapse is a representation failure.
2. **A rigged physics floor.** If the RME references were themselves thermodynamics-derived, physics would be unfairly advantaged. Rejected three ways: RME documents them as accepted crystal/comparative structures; physics reproduces only **2 of 7** golds exactly (it would be ~7/7 if they were MFE-derived); and reactivity strongly anti-correlates with gold pairing (paired 0.13–0.21 vs unpaired 0.48–0.69).
3. **Pseudoknot penalty.** All 7 RME golds are fully nested (0 crossing pairs), bpRNA-new is 0% pseudoknotted, and RNAstructure is also a nested predictor. Not a differentiator.
4. **Length / tier routing.** Forcing the band head everywhere gives 0.327; forcing the tiled head everywhere gives 0.308; deployed routing gives 0.312. Routing is not the bug.

---

## 5. A claim we withdraw

We previously reported that *"~80% of training pairs are 16S, so 16S dominates the gradient."* **That framing is wrong and we retract it.** Verified in code and independently re-verified:

- 16S is 70.7% of TEST sequences but only **13.7% of the TRAIN pool**. The dominant training family by sequence count is **group I intron at 40.3%**.
- The loss (`train_probe.py:191-192`) is `BCEWithLogits`, **mean-reduced per sequence, one `opt.step()` per sequence**. Pair count does not flow into gradient weight — a 1,500-nt 16S and a 70-nt tRNA contribute equally.

"80% of pairs are 16S" is a **micro-F1 metric artifact** (micro weights by pair count; TEST is 70% long 16S), not a training-dynamics problem. This matters because it invalidates the remedies it implied — 16S-capping and inverse-frequency sampling both address a problem that does not exist.

---

## 6. Two near-misses worth recording

### 6.1 Our own "clean" split has zero unseen families

`split_clusterdisjoint_thr0.2.json` was built to fix the leak, and it does enforce cluster disjointness (0 straddling clusters, asserted). But:

```
test-only families = set()          # empty
train-only families = set()         # empty
test composition: 5S 2532, tRNA 1959, 16S 1023, group_I 445, SRP 303,
                  tmRNA 219, RNaseP 183, 23S 7, telomerase 7, group_II 2
```

**Not one family appears only in test**, and 67% of the test set is 5S + tRNA. It removes near-identical twins but leaves every test sequence with same-family relatives in training — the same regime that produced 0.898.

It is a legitimate tier for *"generalization to new members of known families"* and should be reported as such. It **cannot** adjudicate cross-family generalization, which is the actual failure. Had we reported a headline from it, we would have published a second inflated number.

### 6.2 A candidate benchmark that would have manufactured a fake win

While surveying held-out sets, `multimolecule/rivas` (430 sequences) looked like an attractive external tier. It is not:

| set | n | exact dups in our train pool | mean 15-mer containment |
|---|---|---|---|
| `rivas` | 430 | **318** | **0.763** |
| `pdb-rna_secondary_structure` | 106 | 4 (+15 at ≥0.8) | 0.225 — and 67% pseudoknotted |
| `casp-rna` | 12 | 0 (2 at ≥0.8) | 0.207 |
| **`bprna-new`** | **5,401** | **0** | **0.003** |

**74% of `rivas` is already in our training set.** Reporting it would have produced another 0.898-class artifact. This is recorded because the failure mode is not "we wrote a bad split function once" — it is that contaminated evaluation sets look exactly like clean ones until you measure.

---

## 7. A benchmark-construction bug caught along the way

RME ships `.prob` files that look like reactivity but are **posterior P(paired) computed *from* the reference structure** — inverted in sense *and* circular. Feeding them as SHAPE crushed the reactivity-fed tools to F1 ≈ 0 while sequence-only scored 1.000, which is what exposed the error.

Fixed by using raw reactivity (`dat/data/SHAPE.test.data`). `prep_rme.py` now contains a permanent **sense-check that refuses to write inverted data** (paired must be less reactive than unpaired).

**Generalized lesson: circularity is the dominant benchmark-design risk in this project.** Never score a reactivity-aware engine against a structure derived from that same reactivity.

---

## 8. What we should stop claiming

| stop saying | because |
|---|---|
| "F1 0.898" as a headline | measured on a family-stratified split containing the test molecules' homologs, and `16S_rRNA-E.coli` itself |
| "our model beats thermodynamics" | it is −0.226 below EternaFold on cross-family data (95% CI −0.251 to −0.201) |
| "16S gradient dominance explains it" | retracted — see §5 |
| "cluster-disjoint = leakage-free" | `split_clusterdisjoint_thr0.2.json` has zero test-only families — see §6.1 |
| "the decoder is the problem" | full decoder sweep is worth +0.011 — see §4.1 |
| any single-number headline | the within-family and cross-family numbers differ by ~0.5 F1; one number without the other is misleading in either direction |

Reporting requirement going forward: **every number must carry its tier label and a physics column computed on the identical sequences**, reported as a paired per-sequence delta with a confidence interval — not two independent means.

---

## 9. Reproducing this report

| artifact | what it shows |
|---|---|
| `shape_benchmark/prep_rme.py` | builds the 7-molecule leakage-free set; contains the inverted-data sense check |
| `shape_benchmark/run_bench.py` | 4-method head-to-head on RME (§3.4) |
| `shape_benchmark/eval_lfo_honest.py` | leave-family-out with macro-F1 + physics floor (§3.3) |
| `shape_benchmark/results_bench.json` | RME per-molecule results |
| `shape_benchmark/results_lfo_honest_16S_rRNA.json` | leave-16S-out numbers |
| `shape_benchmark/results_canonical_audit.json` | the 0.896 vs 0.308 same-model contrast (§1) |
| `_audit_eval_ceiling.py` / `.json` | decontamination of every candidate held-out set (§3.1, §6.2) |
| `_audit_ours_bprnanew.json`, `_audit_physics_bprnanew.json` | bpRNA-new n=500 measurement (§3.1) |
| `_audit_headroom.json` | complementarity / oracle bounds (§3.2) |
| `_audit_rfam_families.py` / `.json` | Rfam family+clan recovery, 19 vs 1,332 families (§2.2) |
| `cluster_ids.py`, `build_split.py` | MinHash/LSH clustering and the cluster-disjoint split (§6.1) |

### Caveats on this report's own claims

- The bpRNA-new family-disjointness claim rests on **sequence-level** evidence (0 exact duplicates, 0.003 mean containment, 0/5,401 cluster links), which is airtight. A weaker accession-prefix heuristic labelled only 80 of 5,401 sequences and suggested 11 shared families; this is almost certainly an artifact of mapping whole genomic contigs to families, and it contradicts the exact-sequence result (zero family overlap over 595 labelled sequences) — but it is **unresolved** and should be settled with Infernal/`cmscan` against Rfam CMs before the disjointness claim is published.
- Run-to-run variance is **unmeasured**: `torch` is seeded nowhere in either trainer. No delta in this report smaller than ~0.02 should be treated as established until that is fixed.
- `instance`-norm and `channel`-norm checkpoints have **byte-identical `state_dict` keys** and nothing in the `.pt` records which is which. Every number here used the sidecar `.json` to route correctly, but this is a live silent-misload hazard.
