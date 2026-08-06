# Data Leakage in the DGRNA Probe-Head Benchmark — Findings, Diagnosis, and Retraining Plan

**Status:** Steps 0, 1 and 2 complete — the clean, de-leaked, family-broadened training set is built and the trainer is wired to use it. **No retraining has started** (Step 3); this document is the pre-training write-up for review.
**Date:** 2026-07-22
**Scope:** `rna-benchmarking/` (DGRNA frozen backbone + probe head)

---

## 1. Executive summary

**Our headline number (pooled F1 = 0.898) was inflated by family leakage, and the model underneath does not generalize.** George's review of PR #17 raised exactly this; it is confirmed, quantified, and worse than expected.

Three independent measurements now agree:

| measurement | our model | sequence-only thermodynamics (physics floor) |
|---|---|---|
| Old pooled benchmark (family-stratified split) | **0.898** | — |
| Leave-16S-out (16S held out of training) | **0.260** | **0.388** |
| External leakage-free set (7 RME RNAs, never seen) | **0.312** | **0.769** |

**Whenever the answer key is removed, we fall below sequence-only thermodynamics.** The 0.898 measured memorization, not folding.

---

## 2. What went wrong with the data

### 2.1 The mechanism (confirmed in code)

`train_probe.py::split_train_test()` buckets rows by `(dataset, family)` and takes a 20% per-bucket sample as TEST, with the complement as TRAIN. **Every family — and its near-identical homologs — is therefore present on both sides by construction.**

ArchiveII + RNAStrAlign are full of homologs: hundreds of 16S rRNAs from different species that are >90% identical. A test 16S has dozens of near-twins in training. The model learns to recognize the family, not to fold RNA.

Concretely: **`16S_rRNA-E.coli` — the exact molecule and exact sequence — is in the TRAIN split.** We benchmarked on a molecule we trained on.

### 2.2 Why the existing decontamination did not catch it

There *is* a decontamination screen (`train_probe.py:148-161`): drop a train sequence if ≥80% of its 15-mers appear in the test 15-mer universe. That removes **near-identical twins only**. Two 16S from different phyla share far less than 80% of their 15-mers, so **family homologs pass straight through**. The screen was never designed to fix family leakage.

### 2.3 A correction to our own earlier explanation

We initially reported that "~80% of training pairs are 16S, so 16S dominates the gradient." **That framing is wrong and we withdraw it.** Verified in code:

- 16S is 70.7% of TEST sequences but only **13.7% of the TRAIN pool**. The dominant training family by sequence count is **group I intron at 40.3%**.
- The loss (`train_probe.py:191-192`) is `BCEWithLogits` **mean-reduced per sequence, one `opt.step()` per sequence**. Pair count does **not** flow into gradient weight — a 1500-nt 16S and a 70-nt tRNA contribute equally.

So "80% of pairs are 16S" is a **micro-F1 metric artifact** (micro weights by pair count, and TEST is 70% long 16S), **not** a training-dynamics problem. This materially changed the plan: it removes the justification for 16S-capping and inverse-frequency sampling, and it means **macro-F1 alone neutralizes the 16S weighting for free**.

### 2.4 Two further defects that reward memorization

- **In-family checkpoint selection** (`train_probe.py:170`): `val_rows = shuffle(train_pool)[:val_n]` — the validation slice is drawn from the *same families* as training. We were literally selecting the weights that memorize best.
- **No weight decay** (`train_probe.py:177`): plain `Adam`.

---

## 3. Evidence chain (how we proved it)

### 3.1 A leakage-free external benchmark

We built a fair, evidence-on benchmark (`shape_benchmark/`) on RNAs that have **both** chemical-probing reactivity **and** an independent reference structure, sourced from `lulab/RME`: 3 riboswitches (adenine/ADDRSW, c-di-GMP/CIDGMP, glycine/GLYCFN), a viral IRES domain (HCV_domain2), and 3 yeast mRNA elements (ASH1-E1, ASH1-E2A, RPS28B).

All 7 were **decontaminated against our full 32,016-sequence training universe**: no exact match, no containment, **≤1.9% 15-mer overlap**. They are genuinely unseen, and they are all **fully nested** (no pseudoknots), so our nested decoder is not unfairly penalized.

| RNA | ours (seq-only) | RNAstructure seq-only | RNAstructure +evidence | UltraFold +evidence |
|---|---|---|---|---|
| ADDRSW | 0.698 | 1.000 | 1.000 | 0.955 |
| CIDGMP | 0.233 | 0.690 | 0.769 | 0.815 |
| GLYCFN | 0.353 | 0.535 | 0.762 | 0.736 |
| HCV_domain2 | **0.000** | 0.868 | 0.868 | 0.909 |
| ASH1-E1 | 0.232 | 0.723 | 0.691 | 0.353 |
| ASH1-E2A | 0.087 | 0.566 | 0.600 | 0.407 |
| RPS28B | 0.581 | 1.000 | 1.000 | 0.905 |
| **MEAN** | **0.312** | **0.769** | **0.813** | **0.726** |

We are the **worst of the four methods** on unseen RNA.

HCV = 0.000 was verified as a **real out-of-distribution failure, not a bug**: the model confidently predicts 21 pairs (contact-map max probability 1.0) in a completely different register from the gold (`(1,77),(2,76)…` vs `(14,88),(15,87)…`), zero overlap, and not an off-by-one.

### 3.2 Leave-16S-out

`probe_lfo_16S.pt` (trained with 16S excluded) had never been evaluated. Scored on the 16S test set (`shape_benchmark/eval_lfo_honest.py`, n=80; physics on the same 30):

| | micro-F1 | macro-F1 |
|---|---|---|
| Deployed head (16S **in** training) | 0.878 | 0.876 |
| Physics floor (RNAstructure seq-only) | 0.388 | 0.407 |
| LFO head (16S **held out**) | **0.260** | 0.294 |

**Memorization premium = +0.62.** Note the LFO head lands *below* the physics floor: 23S and 5S rRNA remained in training, yet almost **no rRNA-general skill transferred**. (A pre-registered prediction of 0.55–0.70 for the LFO head was wrong — the collapse is far more complete than expected.)

### 3.3 The diagnostic signature

Our model is **best exactly where physics is worst** (16S: ours 0.88 vs physics 0.35) and **worst exactly where physics is best** (small riboswitches: ours ~0.31 vs physics 0.77). A model that had learned to fold would track *difficulty*; ours tracks *what it memorized*.

Length is ruled out as an explanation: **short RNAs were our best tier in-distribution (0.963)**, and the RME RNAs are all short (<200 nt) yet score 0.312. Same length regime, opposite result — the only variable is family novelty.

---

## 4. What we ruled OUT (alternative explanations tested and rejected)

1. **Decoder miscalibration.** `tau` was tuned on the leaked distribution, so we swept it on RME: mean F1 0.312 (τ=0.1) → 0.316 (best single global τ). Even an **oracle that picks the best τ per RNA** reaches only 0.352, against a 0.769 physics floor. HCV stays 0.000 at *every* τ. The collapse is a representation failure, not a threshold artifact.
2. **A rigged physics floor.** If the RME reference structures were themselves thermodynamics-derived, physics would get an unfair advantage. Rejected on three grounds: RME documents them as accepted crystal/comparative structures; physics reproduces only **2 of 7** golds exactly (it would be ~7/7 if they were MFE-derived); and reactivity strongly anti-correlates with gold pairing (paired 0.13–0.21 vs unpaired 0.48–0.69), confirming real biology. `delta-to-physics` is a fair target.
3. **Pseudoknot penalty.** All 7 RME golds are fully nested (0 crossing pairs), and RNAstructure is also a nested predictor. Not a differentiator.

### Bug caught while building the benchmark (worth knowing)

RME ships `.prob` files that look like reactivity but are **posterior P(paired) computed *from* the reference structure** — inverted in sense *and* circular. Feeding them as SHAPE crushed the reactivity-fed tools to F1 ≈ 0 while sequence-only scored 1.000, which is what exposed the error. Fixed by using the raw reactivity (`dat/data/SHAPE.test.data`), and `prep_rme.py` now contains a **sense-check that refuses to write inverted data** (paired must be less reactive than unpaired).

**Generalized lesson: circularity is the dominant benchmark-design risk here.** Never score a reactivity-aware engine against a structure derived from the same reactivity.

---

## 5. The plan

### Step 0 — cheap pre-checks ✅ DONE
Rule out the alternative explanations above before investing in a retrain. Both came back clean and *reinforced* the diagnosis (see §4).

### Step 1 — honest measurement ✅ DONE
Built `shape_benchmark/eval_lfo_honest.py`: reports **macro-F1** (mean per-sequence/per-family, so long 16S cannot dominate) **alongside a physics-floor column** on the identical sequences. Produced the leave-16S-out numbers in §3.2.

### Step 2 — the actual fix: a leakage-free, broadened training set ✅ DONE

**2a ✅ `--holdout-ids-file` added to `train_probe.py`.** Critical gap: the short RNAs where we fail route to the **band head**, trained by `train_probe.py`, which had **only** `--holdout-family`. The hook existed solely in `train_probe_tiled.py`, so no cluster-based fix could have reached the failing regime.

**2b ✅ `cluster_ids.py` — sequence-identity clustering.** No `cd-hit`/`mmseqs` is installed, so this is in-house: **k=11** k-mers (shorter k is far more tolerant of mismatches — one mismatch destroys 15 k-mers at k=15 but only 11 at k=11, so remote homologs are actually caught), MinHash (64 permutations), LSH banding (32×2), exact Jaccard against each bucket anchor, union-find connected components. Exact duplicates (22% of the pool) collapsed first. Jaccard is cached so multiple thresholds can be compared:

| Jaccard threshold | clusters (of 32,016 unique) | largest cluster |
|---|---|---|
| 0.2 (chosen) | 5,160 | 6,768 |
| 0.3 | 7,075 | 4,258 |
| 0.5 | 10,562 | 3,158 |

We chose **0.2** deliberately: the looser 0.5 threshold removes twins but keeps cousins.

**2c ✅ `build_split.py` — cluster-disjoint, family-stratified split.** Two options were measured:

- **Option A** — keep the existing test set, drop training sequences whose cluster touches test: train 32,900 → **5,438 (16.5% kept)**, with only 82 16S sequences left. *This number is itself evidence of how much of our training data was homologous to test.*
- **Option B (adopted)** — assign **whole clusters** to one side. Same leakage guarantee, ~6× the data:

```
train = 34,407   test = 6,680
clusters: 1,603 train / 3,557 test — 0 straddling (hard-asserted)
train tiers: short 18,574 | medium 5,534 | long 2,105 | xl 8,194
```

Known imperfection: 16S lands at 8.0% test (vs the 20% target) because its clusters are large and lumpy; other families hit 19–20%. Flagged, not yet tuned.

**2d ✅ `prep_bprna.py` — broaden with bpRNA.** De-leaking makes the number *honest* but teaches the model nothing; **family breadth is the only lever that adds capability.** bpRNA_RFAM carries the riboswitch/ribozyme/sRNA families we currently fail on. Every filter is load-bearing:

| filter | remaining | why |
|---|---|---|
| bpRNA total | 102,318 | |
| `bpRNA_RFAM_` prefix only | 43,273 | **excludes `bpRNA_CRW` (55,600 comparative rRNA)** — would re-import the exact 16S bias we are removing |
| ≤150 nt | 33,745 | the short tier, where our 0.31 failures live (band head) |
| nested-only (drop PK labels) | 31,638 | our decoder is nested-only; PK labels are unlearnable noise (21.4% of bpRNA) |
| exact-unique | 29,079 | |
| **decontaminated vs TEST + RME** | **28,458** | 621 dropped |

**Decontamination used the same criterion as the split**, not a containment cutoff: bpRNA candidates were clustered *together with* the cluster-disjoint TEST set and the RME golds (k=11 MinHash/LSH, Jaccard ≥ 0.2), and any candidate landing in a cluster that touches test/RME was dropped. This is better-founded than a 15-mer containment threshold, which misses clan-level homology — the silent way to contaminate the one honest number we have (RME 15-mer containment vs the bpRNA universe: **HCV_domain2 100%, CIDGMP 60.3%, ADDRSW 53.3%**).

Result: 28,458 clean sequences, length min 19 / median 90 / max 150.

**2e ✅ trainer wiring.** `train_probe.py` gained two flags so the above is actually consumable:
- `--split-file` — use the explicit cluster-disjoint split instead of the leaky family-stratified one.
- `--extra-train-file` — append the bpRNA breadth corpus to the train pool (tier-filtered).

### Step 2 outcome — final training-set composition

| | sequences |
|---|---|
| Old (leaky, family-stratified) train pool, short+medium | 24,104 |
| New **cluster-disjoint** train (ArchiveII+RNAStrAlign) | 24,138 |
| **+ bpRNA_RFAM breadth (decontaminated)** | **28,458** |
| **= TOTAL TRAIN** | **52,596** (2.2×) |
| cluster-disjoint TEST (short+medium) | 5,851 |

| family | n | share |
|---|---|---|
| **bpRNA_RFAM (novel families)** | 28,458 | **54.1%** |
| 5S_rRNA | 10,170 | 19.3% |
| tRNA | 7,843 | 14.9% |
| group_I_intron | 1,781 | 3.4% |
| 16S_rRNA | 1,425 | **2.7%** |
| SRP | 1,226 | 2.3% |
| tmRNA | 880 | 1.7% |
| RNaseP | 738 | 1.4% |
| telomerase / 23S_rRNA | 75 | 0.1% |

**rRNA fell from ~87% of training pairs to 22% of training sequences, and the majority of training is now families the model has never seen.** Note that de-leaking cost essentially no data (24,104 → 24,138) because we re-split by whole clusters rather than deleting straddlers.

### Step 3 — retrain ⛔ NOT STARTED (awaiting review)

**Train a fresh head from random init — never warm-start** from `probe_dgrna.pt` / `probe_dgrna_tiled_partD.pt`. Those weights encode the memorization; continuing from them carries it forward and makes any improvement uninterpretable.

Retrains are cheap (0.85M-parameter head on cached fp16 embeddings, frozen backbone), so this runs as an **ablation ladder** for attribution rather than one bundled run:

| run | isolates |
|---|---|
| A — current head, current data | baseline (leaked) — already have |
| B — fresh head, cluster-disjoint split, same families | how much was pure leakage |
| C — B + bpRNA_RFAM breadth | how much new-family signal actually buys |
| D — C + cross-family checkpoint selection + AdamW/dropout | training-hygiene contribution |
| E — D + thermodynamic prior channel | the physics-informed jump |

**B vs C is the key comparison.** Also planned: cross-family checkpoint selection on **rotated** held-out validation families (not a fixed set — SRP is pathological in our notes), replacing the in-family validation slice.

Step 2 leaves run C ready to launch as a single command:

```bash
.venv/bin/python train_probe.py \
    --split-file split_clusterdisjoint_thr0.2.json \
    --extra-train-file bprna_rfam_clean.json \
    --out probe_cleanC.pt
```

(Run B is the same command without `--extra-train-file`.)

---

## 6. Honest expectations

- **Our reported in-distribution number will drop sharply** (0.898 → likely ~0.55–0.75 on the cluster-disjoint test). That is leakage surfacing, not a regression — but it will read as one if anyone quotes the pooled figure.
- **Expected out-of-distribution result: ~0.50 (range 0.42–0.60), likely still below the 0.77 physics floor.** The literature (Szikszai et al. on generalization; RiNALMo at 0.544 on homology-free Archive-NoFam) indicates sequence-only deep models converge *toward*, not past, the thermodynamic baseline on novel families.

Per-run forecast on the RME external set (current model = 0.312, physics floor = 0.769):

| run | expected RME F1 | reasoning |
|---|---|---|
| B — de-leak only | **0.28–0.35** (≈flat) | De-leaking teaches nothing; it makes the number honest, not the model better |
| C — + bpRNA breadth | **0.45–0.58** | The real jump: training is now 54% riboswitch/ribozyme/sRNA — the same neighbourhood as RME |
| D — + hygiene | **0.50–0.62** | Cross-family checkpoint selection stops us selecting the memorizer |
| E — + thermo prior | 0.60–0.68 | Physics-informed, but physics then becomes the ceiling |

Two things make this forecast *earned* rather than optimistic: we deliberately dropped the 621 bpRNA sequences homologous to RME/test, so any gain must be genuine cross-family transfer; and the downside case (**~0.35–0.40**, if the frozen DGRNA embeddings simply lack family-general folding signal) is exactly what **run B vs run C** is designed to detect. Either outcome is informative.
- **Statistical power is our weakest point.** The clean external set is 4–7 RNAs; a 0.31 → 0.45 move there is *inside the noise*. Enlarging the OOD set (`bpRNA-new`, clan-decontaminated) should be a hard gate, with seeds and confidence intervals, before any gain is claimed.

**Proposed success criterion.** Not "beat physics" — that sits at roughly the known ceiling for this model class, so we could execute perfectly and still "fail." The claimable win is **collapsing the memorization gap**: today 0.963 in-distribution vs 0.31 out. Reaching ~0.45 OOD *with an honest in-distribution number in the same neighbourhood* demonstrates the model stopped memorizing and started generalizing. That is a defensible result; 0.898 is not.

---

## 7. What we should stop claiming

- **Do not report pooled micro-F1 as a generalization claim**, and drop 0.898 as a target. Report macro-F1 on cluster-disjoint / leave-family-out / external-OOD tiers, always beside the physics floor.
- **Do not fine-tune the DGRNA backbone** (`lora_dgrna.py`, `train_lora.py`) on the old corpus — it would relocate memorization from an auditable 0.85M head into 100M opaque weights. Defensible only *after* the clean split exists.
- **Do not add SHAPE/DMS yet.** On a memorizing base it is a crutch, and its evaluation on a leaked split would be inflated too. Fix generalization first; SHAPE is the phase that can genuinely *exceed* physics, because it adds new experimental information rather than a better prior.
- **Do not add bpRNA without clan-decontamination** against the RME eval, or we manufacture a fake improvement.

---

## 8. Open risks

1. **k-mer clustering catches near-twins but not remote homologs.** Two 16S from distant phyla share few 11-mers even at Jaccard ≥ 0.2. Properly certifying family novelty needs Infernal/Rfam covariance models, which are **not installed**. So cluster-disjoint is a **lower bound on leakage removal** — the external OOD set and the ever-present physics floor are the backstops.
2. **bpRNA_RFAM has no per-sequence family label** (only a source-DB prefix in the id), so distant homologs can still leak across its own splits.
3. **Small n** on the clean external set (see §6).
4. **Capping/removing 16S shrinks the dominant in-distribution signal** — in-distribution 16S F1 will fall. Expected, not a regression.
5. **The frozen DGRNA embeddings may simply lack family-general folding signal.** If so, better data yields a smoother mediocre head (+0.05 rather than +0.15). The B-vs-C comparison is what tests this.

---

## 9. File map

| file | purpose |
|---|---|
| `cluster_ids.py` | k=11 MinHash/LSH sequence clustering → `clusters_thr*.json` |
| `build_split.py` | cluster-disjoint, family-stratified split → `split_clusterdisjoint_thr0.2.json` |
| `prep_bprna.py` | bpRNA_RFAM breadth corpus, decontaminated vs TEST+RME → `bprna_rfam_clean.json` |
| `clusters_thr0.2.json` | id → cluster assignment (5,160 clusters over 32,016 unique seqs) |
| `split_clusterdisjoint_thr0.2.json` | `{train_ids, test_ids}` — 34,407 / 6,680, 0 straddling clusters |
| `bprna_rfam_clean.json` | 28,458 clean novel-family training sequences |
| `train_probe.py` | band head (short ≤150 nt); **now has `--holdout-ids-file`, `--split-file`, `--extra-train-file`** |
| `train_probe_tiled.py` | tiled head (longer); already had `--holdout-ids-file` |
| `shape_benchmark/prep_rme.py` | RME → benchmark format, with the reactivity sense-check |
| `shape_benchmark/prep_16S.py` | E. coli 16S SHAPE + comparative gold |
| `shape_benchmark/run_bench.py` | 3-way SHAPE/DMS benchmark (ours vs RNAstructure vs UltraFold) |
| `shape_benchmark/eval_lfo_honest.py` | leave-family-out with macro-F1 + physics floor |
| `shape_benchmark/results_bench.json` | the leakage-free results in §3.1 |
| `shape_benchmark/results_lfo_honest_16S_rRNA.json` | the leave-16S-out results in §3.2 |
| `FINALIZED_BENCHMARK.md` | **superseded** — the leaked 0.898 numbers |
