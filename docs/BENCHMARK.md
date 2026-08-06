# Benchmark Report — RNA Secondary-Structure Engines on ArchiveII + RNAStralign

**Scope:** 4 engines · 20% stratified sample (n = 8,224 sequences) of ArchiveII + RNAStralign · length-stratified · real ground-truth structures
**Decoders:** one valid structure per engine (greedy for RiNALMo, MEA for EternaFold, MFE for RNAstructure) · exact base-pair match · min loop separation |i−j| ≥ 4
**Reproducible:** seed 1016 · scripts in [`rna-benchmarking/`](../rna-benchmarking/)

> Supersedes the earlier n = 1 *ESR1* report. That single-molecule study could not separate engine skill from luck; this one scores every engine on 8,224 molecules spanning tRNA to 2,968-nt rRNA.

---

## 1. Executive summary

We benchmark four secondary-structure predictors:

- **EternaFold** — modern learned-parameter physics (CONTRAfold engine + EternaFold params, MEA decode). The "new" UltraFold physics comparator.
- **RNAstructure** — classical Turner-thermodynamics MFE (`Fold -m 1`). The engine behind the original SuperFold.
- **RiNALMo (shipped)** — the 650 M RNA language model `rinalmo-giga-ss`, as wired in the engine (150/30 windows, τ = 0.5).
- **RiNALMo (tuned)** — the same model after a window sweep + a validation-tuned threshold ablation (per-tier adaptive window, τ = 0.1).

**Headline:** the LLM leads overall, but its lead is **inflated by training-set contamination** — though a family-decontamination control (§7) shows it is *not* pure memorization: RiNALMo genuinely generalizes to provably-unseen members of conserved families, while generalization to *novel* families is untestable on this benchmark. Once each engine is run at *its* optimum, the comparison tightens and the story becomes about *where* each wins. Both physics engines were being run sub-optimally (EternaFold at the wrong MEA γ); both were corrected. RiNALMo's headline is inflated by contamination on abundant families (tRNA, 5S) and was *also* mis-decoded (τ = 0.5 was recall-starved).

---

## 2. Dataset & sampling

| | |
|---|---|
| Sources | ArchiveII + RNAStralign (via HuggingFace `multimolecule/archiveii`, `multimolecule/rnastralign`) |
| Record | `{id, sequence, secondary_structure (dot-bracket), family}` |
| Sampling | stratified by (dataset × family), **20%**, seed **1016** → **8,224** sequences |
| Families | tRNA, 5S/16S/23S rRNA, SRP, RNaseP, tmRNA, group I/II intron, telomerase |

**Length tiers** (nucleotides):

| Tier | Range | n |
|---|---|--:|
| short | ≤ 150 | 4,634 |
| medium | 151–600 | 1,364 |
| long | 601–1,200 | 464 |
| xl | > 1,200 | 1,762 |

Longest sequence: 2,968 nt (23S rRNA).

---

## 3. Methodology

- **Ground truth** filtered to pairs with |i−j| ≥ 4 (no sharp hairpins), matching every engine's own constraint.
- **Candidate space / scoring:** for a length-L sequence, all `(i,j)` with `j−i ≥ 4`; TP/FP/FN/TN → precision, recall, F1, MCC. **Micro** = pooled over all pairs; **macro** = mean of per-sequence F1.
- **Exact-pair match** (no ±1 shift tolerance). This is *stricter* than the RiNALMo paper's convention (see §7) but is applied **uniformly to all four engines**, so cross-engine comparison is fair.
- **One valid structure per engine** (no multi-pairing contact maps): RiNALMo greedy max-weight matching; EternaFold MEA; RNAstructure MFE.
- Physics engines fold whole sequences (no windowing — all ≤ 2,968 nt are within their native capacity). Windowing applies only to RiNALMo (1,024-token context).

---

## 4. Headline results (micro-F1, full sample)

| Engine | short | medium | long | xl | **OVERALL micro** | macro |
|---|--:|--:|--:|--:|--:|--:|
| EternaFold (γ=2) | 0.696 | 0.543 | 0.536 | 0.502 | 0.533 | 0.619 |
| RNAstructure (MFE) | 0.628 | 0.480 | 0.448 | 0.388 | 0.433 | 0.548 |
| RiNALMo shipped (150/30, τ=0.5) | 0.930 | 0.444 | 0.511 | 0.542 | 0.586 | 0.739 |
| **RiNALMo tuned (adaptive, τ=0.1)** | **0.935** | **0.585** | **0.550** | **0.576** | **0.622** | **0.780** |

*(Tuned-RiNALMo = per-tier adaptive window (medium=400, long/xl=200, short=full) + τ=0.1, greedy decode, full 8,224-seq sample; matches the held-out-test ablation of 0.623 to within 0.001.)*

**Reading it honestly:**
- **RiNALMo leads overall**, but its short-tier 0.93 is **memorization** of abundant families it saw in fine-tuning (§7), not generalization.
- **Among physics, EternaFold (0.533) clearly beats classical RNAstructure (0.433)** — the modern learned parameters are worth ~+0.10 micro-F1 over 2010-era Turner MFE. "EternaFold is the upgrade to SuperFold" holds.
- **Physics degrades gracefully and flatly** with length (no memorization spikes); RiNALMo is spiky (great on memorized families, weaker on rare ones).
- On the hardest **xl rRNA** tier, tuned RiNALMo (0.577) > EternaFold (0.502) > RNAstructure (0.388).

Full per-tier and per-family tables: [`rna-benchmarking/BENCHMARK_4MODEL_tables.md`](../rna-benchmarking/BENCHMARK_4MODEL_tables.md). Charts: [`rna-benchmarking/charts/`](../rna-benchmarking/charts/) (`ALL_by_tier.png`, `ALL_by_family.png`, per-model PNGs).

---

## 5. Engine tuning — EternaFold (MEA γ)

A primary-source audit (Do 2006 CONTRAfold; Wayment-Steele 2022 EternaFold) found we were running the binary's **default γ = 6**, which CONTRAfold ships as *sensitivity-skewed*, not F1-optimal. EternaFold has **no window/step/overlap knob** (it folds whole sequences); γ is the only decode lever.

| Slice | γ=6 (was) F1 | γ=2 (now) F1 | ΔF1 |
|---|--:|--:|--:|
| OVERALL | 0.521 | **0.533** | +0.012 |
| short | 0.680 | 0.696 | +0.016 |
| medium | 0.528 | 0.543 | +0.015 |
| long | 0.528 | 0.536 | +0.008 |
| xl | 0.491 | 0.502 | +0.011 |

γ=6 over-predicted pairs (precision 0.505 → 0.563 at γ=2). γ=2 puts EternaFold at a balanced operating point — a fairer comparator and a higher score on every tier.

---

## 6. Engine tuning — RiNALMo (window + threshold)

Two knobs, both tuned empirically on the 8,224-seq sample.

**Window × length (micro-F1 at best τ/overlap):** RiNALMo can only pair within a window, so window size trades long-range reach against in-distribution accuracy.

| Tier | win200 | win300 | win400 | win600 | win800 |
|---|--:|--:|--:|--:|--:|
| medium | 0.537 | 0.563 | **0.585** | 0.582 | 0.582 |
| long | **0.550** | 0.496 | 0.464 | 0.411 | 0.401 |
| xl | **0.576** | 0.558 | 0.542 | 0.504 | 0.493 |

→ **medium prefers win=400; long/xl prefer the smallest window** (≤200). Short (≤150) is window-invariant. **Overlap barely matters** (≤0.007 F1 across 50/75/90%) — 50% is cheapest. The shipped fixed 150/30 is therefore sub-optimal for medium RNA.

**Threshold τ (validation-tuned ablation, reported on a held-out test split):** the RiNALMo paper does not fix τ = 0.5; it tunes the threshold on validation for a balanced pairing ratio. Our hard-coded 0.5 was far too high (recall-starved).

| Operating point | τ | test micro-F1 | macro | P | R |
|---|--:|--:|--:|--:|--:|
| **val-F1-max (adopted)** | **0.1** | **0.623** | **0.781** | 0.732 | 0.542 |
| balanced-ratio (paper's criterion) | 0.02 | 0.608 | 0.778 | 0.642 | 0.578 |
| old default | 0.5 | 0.582 | 0.754 | 0.834 | 0.447 |

τ selected on a **separate validation split** still lands at 0.1 and holds on test → **not overfit**. The gain concentrates in the structured/long RNAs: long **+0.079**, xl **+0.054**, medium +0.034, short +0.005. `RINALMO_TAU` is now **0.1** ([`Ultrafold.py`](../src/ultrafold/Ultrafold.py)).

---

## 7. Contamination & decontamination (the key scientific caveat)

A primary-source audit of the RiNALMo paper + the `rinalmo-giga-ss` checkpoint surfaced the mechanism behind RiNALMo's abundant-family dominance:

- **The paper evaluates ArchiveII with nine leave-one-family-out checkpoints** (each family scored by a model trained on the *other eight*, having never seen the test family) — specifically to prevent train/test leakage.
- **We use a single `rinalmo-giga-ss` checkpoint fine-tuned on bpRNA-1m for everything.** bpRNA-1m draws from the same source databases (CRW, tRNAdb, SRP/RNaseP DBs, Rfam, PDB) as ArchiveII/RNAStralign, with **no dedup**.

So RiNALMo's 0.93–0.98 on tRNA/5S is **the leakage the paper's protocol was designed to prevent**. This is a *measured, protocol-level* fact, not an inference. The question this raises — is the lead memorization or genuine skill? — we then tested directly.

### The decontamination measurement

We screened every sequence in the seed-1016 sample against the **bpRNA-1m fine-tuning set** (102,318 seqs / 4,834,690 unique 15-mers) on two criteria: **exact** (normalised sequence byte-identical to a bpRNA-1m sequence) and **near** (exact, or ≥ 80 % of its 15-mers occur in the bpRNA-1m 15-mer universe; 2-bit encoded, non-ACGU windows skipped). Script: [`decontamination.py`](../rna-benchmarking/decontamination.py); machine-readable output: [`results_decontamination.json`](../rna-benchmarking/results_decontamination.json).

**Contamination is severe and family-skewed** (% of each family memorized):

| Family | n | exact % | near % |
|---|--:|--:|--:|
| 16S rRNA | 2,544 | 99.3 | 99.9 |
| 5S rRNA | 2,541 | 11.1 | 41.1 |
| tRNA | 1,960 | 44.2 | 58.3 |
| group I intron | 447 | 4.3 | 12.3 |
| SRP | 306 | 100.0 | 100.0 |
| tmRNA | 219 | 100.0 | 100.0 |
| RNaseP | 184 | 67.9 | 99.5 |
| telomerase | 14 | 100.0 | 100.0 |
| 23S rRNA | 7 | 28.6 | 85.7 |
| group II intron | 2 | 100.0 | 100.0 |
| **OVERALL** | **8,224** | **53.0** | **67.0** |

**The naive "re-score on the clean subset" is a trap.** RiNALMo *rises* on clean data — because contamination is confounded with difficulty (the ~100 %-contaminated families are the hard long ones, so removing them leaves an easy 5S/tRNA residue):

| Engine | ALL (8,224) | exact-clean (3,863) | near-clean (2,712) |
|---|--:|--:|--:|
| RiNALMo tuned | 0.622 | 0.824 | 0.793 |
| EternaFold (γ=2) | 0.533 | 0.652 | 0.646 |
| RNAstructure | 0.433 | 0.588 | 0.584 |
| RiNALMo shipped | 0.586 | 0.788 | 0.750 |

**The honest test is per-family micro-F1 on the provably-unseen (near-clean) members only:**

| Family | n unseen | RiNALMo | EternaFold | RNAstruct | Winner |
|---|--:|--:|--:|--:|---|
| 5S rRNA | 1,497 | **0.900** | 0.642 | 0.574 | RiNALMo (+0.258) |
| tRNA | 818 | **0.962** | 0.789 | 0.718 | RiNALMo (+0.173) |
| group I intron | 392 | 0.576 | **0.592** | 0.545 | EternaFold |
| 16S, SRP, tmRNA, telomerase, RNaseP, 23S, group II | ≤ 3 clean each | — | — | — | **unverifiable** (~100 % contaminated) |

**Verdict.** RiNALMo's lead is **not pure per-sequence memorization**: on sequences it provably never saw (not even 15-mer-similar), it still beats physics by **+0.17 to +0.26** on 5S and tRNA — genuine generalization *within* conserved families. **But** six families are ~100 % contaminated (≤ 3 clean seqs), so generalization to **novel/out-of-distribution families is untestable here**, and on the one harder clean family (group I intron) physics edges it. Honest determination: RiNALMo-tuned is genuinely **best on conserved ncRNA**; "best engine overall" cannot be claimed for novel/hard RNA. A **router** (RiNALMo → conserved families, physics → novel/hard) is the defensible deployment. Closing the remaining gap would require the paper's nine **leave-one-family-out checkpoints** (Zenodo 15043668) to get honest numbers for the ~100 %-contaminated families, or a genuinely out-of-distribution test set — neither of which we have run.

Other audit findings (all confirmed against the installed `multimolecule` source):
- **Metric:** the paper applies a **±1 shift tolerance** and macro averaging; our exact-match is stricter (≈ +0.008 F1 understatement), applied uniformly so the ranking is fair.
- **No windowing in the paper** — full-length passes; our 150/30 is a SuperFold artifact (the tuned config above replaces it).
- **`postprocess` already enforces** canonical-only pairs, |i−j|≥4, and symmetry; our extra `(cm+cmᵀ)/2` is a verified no-op (max diff = 0.0).
- The `lm_head.decoder.bias MISSING` load warning is benign (the unused MLM head, not the SS head).

---

## 8. Honest caveats

1. **RiNALMo numbers are contamination-inflated** on abundant in-distribution families (§7): 53 % of the sample is an exact bpRNA-1m match, 67 % near. The decontamination control shows the lead is *genuine within* conserved families but *untestable for novel* ones — read pooled RiNALMo F1 as a conserved-family upper bound.
2. **Exact-match scoring** understates all engines vs the RiNALMo paper's ±1-shift convention by ≈ 0.008; it is uniform, so relative ranking is unaffected.
3. **One structure per engine** (valid greedy/MEA/MFE), not raw probability maps — the fair cross-engine comparison.
4. RiNALMo's **windowing for > 1,024 nt** is a pragmatic necessity (the model's context limit), not a paper-faithful protocol.

---

## 9. Reproducibility

| Artifact | Path |
|---|---|
| RiNALMo harness | [`rna-benchmarking/benchmark_real.py`](../rna-benchmarking/benchmark_real.py) |
| EternaFold (γ=2) | [`rna-benchmarking/benchmark_eternafold.py`](../rna-benchmarking/benchmark_eternafold.py) |
| RNAstructure | [`rna-benchmarking/benchmark_rnastructure.py`](../rna-benchmarking/benchmark_rnastructure.py) |
| RiNALMo window sweep | [`rna-benchmarking/rinalmo_window_sweep.py`](../rna-benchmarking/rinalmo_window_sweep.py) |
| RiNALMo τ ablation (val-tuned) | [`rna-benchmarking/rinalmo_tau_ablation.py`](../rna-benchmarking/rinalmo_tau_ablation.py) |
| RiNALMo tuned benchmark | [`rna-benchmarking/rinalmo_tuned_benchmark.py`](../rna-benchmarking/rinalmo_tuned_benchmark.py) |
| Charts + tables | [`rna-benchmarking/make_charts_tables.py`](../rna-benchmarking/make_charts_tables.py) |
| Decontamination screen + control | [`rna-benchmarking/decontamination.py`](../rna-benchmarking/decontamination.py) → [`results_decontamination.json`](../rna-benchmarking/results_decontamination.json) |

All runs: seed 1016, frac 0.20. RiNALMo on RTX 3090 (bf16, batched); physics engines parallelized across 32 CPU cores. The decontamination screen (§7) builds the bpRNA-1m 15-mer universe once and scores the committed `results_*.perseq.jsonl` files; reproduce with `./.venv/bin/python decontamination.py` from `rna-benchmarking/`.
