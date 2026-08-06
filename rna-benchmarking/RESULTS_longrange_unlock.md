# DGRNA + block-tiled head: the long-range unlock (2026-06-30)

One-day arc: pick the best RNA backbone for long RNAs, diagnose why *all* backbones missed
long-range base pairs, and break that ceiling. End state: **long-range pairs go from a
structural 0% to 68% recovered in valid folds, with no near-pair cost.**

Plain-language framing used throughout: each model = a **brain** (the frozen backbone that
reads the RNA into per-letter vectors) + a **mouth** (a small trained head that turns those
vectors into a base-pairing grid). We froze every brain and gave them all the *same* mouth, so
the contest measures the brain, not the mouth. "Far pair" = two letters that pair while sitting
>200 letters apart in the sequence.

---

## 1. Head-controlled 4-way backbone comparison (band mode, the published table)

Method: frozen backbone -> per-letter embeddings -> outer-concat (L×L×2D) -> identical trained
ProbeHead -> contact map -> greedy max-weight matching decode (tau 0.1, |i-j|>=4). Test = the
seed-1016 20% length-stratified ArchiveII+RNAStralign sample. Long/xl tiers windowed to a
200-wide diagonal band (the memory-tractable baseline).

micro-F1 by length tier | pooled:

| Brain (frozen) | short | medium | long | xl | **Pooled** |
|---|---|---|---|---|---|
| **DGRNA** (RNA, bidirectional Mamba2) | 0.953 | 0.486 | **0.788** | **0.752** | **0.741** |
| RiNALMo-base (RNA, bidirectional) | 0.960 | 0.583 | 0.655 | 0.650 | 0.678 |
| EVA-1.4B (RNA, causal/one-direction) | 0.961 | 0.381 | 0.391 | 0.357 | 0.435 |
| EVA-437M (RNA, causal/one-direction) | 0.941 | 0.333 | 0.379 | 0.318 | 0.392 |

Provably-unseen (decontaminated vs bpRNA-1m) per family micro-F1:

| Brain | 5S_rRNA | tRNA | group_I_intron |
|---|---|---|---|
| DGRNA | 0.943 | 0.991 | 0.433 |
| RiNALMo-base | 0.955 | 0.981 | 0.610 |
| EVA-1.4B | 0.959 | 0.973 | 0.459 |
| EVA-437M | 0.934 | 0.959 | 0.396 |

**Findings.** DGRNA wins pooled and dominates the long/xl tiers -> best backbone for long RNA.
EVA (causal, reads one direction) is worst at every size: 1.4B barely beats 437M, so it is the
*direction*, not the size, that limits it -> reading-both-ways beats reading-one-way for base
pairing. RiNALMo stays a strong all-rounder (wins medium and the hard group-I family).

---

## 2. The diagnosis: the ceiling was the MOUTH, not the brain

Two structural caps hid all far pairs, and both live in the head, not the embedder:
- **Training cap:** the head was trained on sequences random-cropped to <=320 nt, so it *never
  saw* a positive pair more than ~316 apart.
- **Eval cap:** long/xl were scored in a 200-wide diagonal band; off-diagonal cells were never
  even computed (stay 0). Result: |i-j|>200 recall = a structural **0.0000** for every brain.

Meanwhile the embedder is not the bottleneck: DGRNA reads the longest RNA we have (2,968 nt) in
**0.02 s using 0.36 GB** of a 24 GB GPU. So the whole-sequence signal was there; the mouth threw
it away. Full L×L for L=2,968 would need ~54 GB -> a naive full head is impossible -> tiling.

---

## 3. The block-tiled head

Tile the full L×L grid into small blocks (tile=320) with a conv halo (halo=8 >= receptive-field
radius 5), compute every upper-triangle block from one full-sequence embedding, stitch, then
mirror-symmetrize **in logit space** (`triu(1)+transpose`, the head's own convention). Peak GPU
~O(tile^2), independent of L. Additive: default-off `--tiled` flag; the band-mode table above is
untouched.

Correctness gates (all pass): (A) machinery — a sane-magnitude ChannelNorm/IN->Identity head
tiles to full-forward within 1e-5, proving the crop/halo/symmetrization assembly; (B) coverage —
every strict-upper cell written exactly once, off-diagonal blocks never leak into the lower
triangle. Two bugs were caught here before shipping: a `(cm+cm.T)/2` symmetrization that *halved*
every off-diagonal cell, and a mis-specified gate (removing InstanceNorm from the *trained* head
makes its activations explode to ~1e7 and float32 conv non-reproducible — an artifact, not a bug).

---

## 4. The unlock: Part A (no retrain) -> B (tile-native) -> C (longer reads) -> D (finish the curve)

Same 2,149 held-out long+xl sequences (387 long, 1,762 xl), |i-j|>200, 120,162 far GT pairs:

| metric | band | A (existing head) | B (reads ≤1,000) | C (reads ≤2,048) | **D (24ep+data+cov)** |
|---|---|---|---|---|---|
| far recall — greedy (valid fold) | 0.000 | 0.309 | 0.677 | 0.795 | **0.860** |
| far recall — threshold @ tau 0.1 | 0.000 | 0.435 | 0.762 | 0.908 | **0.914** |
| far recall — threshold @ tau 0.5 | — | — | 0.664 | 0.834 | **0.871** |
| far mean-AP (calibration-free) | 0.0003 | 0.076 | 0.544 | 0.733 | **0.809** |
| far-AP vs chance (0.0001) | ~1× | ~750× | ~5,400× | ~7,300× | **~8,100×** |
| near recall — greedy (self-check) | — | 0.838 | 0.934 | 0.958 | **0.967** |
| within-context far recall (le2048, 119,947 pairs) | 0.000 | — | 0.763 | 0.909 | **0.915** |
| tiling exactness (tiled-vs-full max err) | — | 0.72 (IN) | 0.001 (ChNorm) | 0.001 | **0.001** |

- **Part A** (existing InstanceNorm head, no retrain): proved DGRNA's reach is real — far recall
  0% -> 43% just by tiling. Cost: near recall dipped 4.6 pt (InstanceNorm couples tiles) and a
  few far false positives stole bases from near pairs under greedy.
- **Part B** — two coupled fixes, both requiring a retrain:
  1. **ChannelNorm** (per-cell LayerNorm over channels, affine=False) replaces InstanceNorm ->
     each cell normalizes independently -> tiling becomes *exact* (0.001 vs 0.72). The near cost
     vanishes by construction (near recall 0.838 -> 0.934, now >= band).
  2. **Tile-native training** (`train_probe_tiled.py`): embed the whole (<=1000 nt) sequence once,
     train on (row-block, col-block) tiles *including off-diagonal far positives* the head never
     saw before. Best val tiled micro-F1 0.560 @ epoch 10.
- **Part C** (2026-07-01, `probe_dgrna_tiled_longread.pt`, `--max-embed 2048`): the ONLY change vs
  Part B is doubling the training read length (1,000 -> 2,048). Part B's 1,000-nt crop was *severing
  far positives* during training (a pair whose partner fell outside the 1,000 window was dropped);
  reads to 2,048 keep those clasps whole, so the head finally trains on them. Far recall jumped
  0.762 -> **0.908** (threshold) / 0.677 -> **0.795** (greedy), far mean-AP 0.544 -> **0.733**, and
  near recall *also* rose 0.934 -> **0.958**. All within-context (le2048) far pairs; the >2,048
  sliver stayed flat (0.316 -> 0.256, 2-molecule noise — §7 diagnosis confirmed). Best val tiled
  micro-F1 0.594 @ epoch 10, and the val curve had NOT plateaued -> more epochs is the obvious
  cheap follow-on (Part D).
- **Part D** (2026-07-02, `probe_dgrna_tiled_partD.pt`): a design-panel-vetted run (3 lenses +
  synthesis). The panel killed the tempting `--max-embed 2968` as a *verified no-op* (train pool
  p99=1,552 < 2,048, so 2,048 already keeps ~99.5% of reads un-cropped) and instead spent the budget
  on the levers that move: **epochs 12->24** (Part C was under-trained — best @ ep10 of 12, still
  climbing), **tiles-per-seq 6->8** (+33% far coverage/epoch), **train-n 2,000->2,860** (nearly all
  the decontam pool). Held FIXED for apples-to-apples: max-embed 2,048, val-n 60 + seed 1016 (the val
  set is `train_pool[:60]` — moving it breaks comparability), pos-weight 50, lr 1e-3. Added a far-only
  val micro-F1 log (the pooled metric is near-dominated and could mask a far plateau). Result: best
  val micro-F1 **0.691 @ epoch 22** (vs C's 0.594), and on the held-out test set far mean-AP
  0.733 -> **0.809**, greedy far recall 0.795 -> **0.860**, threshold far recall up at EVERY tau
  (τ0.5: 0.834 -> **0.871**), near recall 0.958 -> **0.967**. The gain is mostly *calibration* (far
  preds now survive higher thresholds); recall is nearing a ceiling (le2048 0.909 -> 0.915). The
  >2,048 sliver stayed flat (0.256 -> 0.237, dead). Caveat: best val was @ ep22 of 24 (near the
  cutoff), a mild diminishing-returns signal -> one more epoch-extension is the only remaining lever,
  with small expected recall gain. **Part D is the best head.**

**Result: far recall went 0% -> 91% (threshold) / 86% (valid folds), near recall rose to 97%, far
predictions are well-calibrated (mAP ~8,100× chance), and near+far are both high simultaneously. The
single biggest lever after tiling was not cropping away the long-range positives during training
(B->C); finishing the under-trained curve with more data+coverage (C->D) mostly sharpened
calibration.**

> Note (correction, 2026-07-01): §7's crop-invariance diagnosis correctly closed the *>2,048*
> sliver, but the initial extrapolation "therefore don't retrain on longer reads at all" was wrong.
> Longer reads gave a large *within-context* far-recall win (the crop-test never addressed that
> regime). Part C is the receipt.

---

## 4b. Full head-to-head benchmark: DGRNA (Part D) vs the field (2026-07-02)

Part D had only ever been scored on far-pair recall (long+xl). This is its FIRST full-tier benchmark
on the exact shared test set the competitors used — seed-1016 20% ArchiveII+RNAStralign, n=8,223,
tau 0.1 greedy, identical decode/metrics (`results_partD_fullbench.json`). "SuperFold" = RNAstructure
v5.1 Fold (MFE), the physics engine SuperFold wraps — **not** true SuperFold (our data has no SHAPE).

micro-F1 by length tier:

| Tier | n | SuperFold (RNAstr MFE) | EternaFold (MEA g2) | RiNALMo (tuned) | DGRNA orig band | **DGRNA Part D** | **DGRNA deployed** |
|---|--:|--:|--:|--:|--:|--:|--:|
| short  | 4633 | 0.628 | 0.696 | 0.935 | 0.953 | 0.470 ⚠️ | **0.953** |
| medium | 1364 | 0.480 | 0.543 | 0.585 | 0.486 | **0.630** | **0.630** |
| long   |  464 | 0.448 | 0.536 | 0.550 | 0.788 | **0.897** | **0.897** |
| xl     | 1762 | 0.388 | 0.502 | 0.576 | 0.752 | **0.920** | **0.920** |

**DGRNA (deployed) beats SuperFold-physics, EternaFold, and RiNALMo on every length tier.** Two findings:

1. **Part D unexpectedly FIXED medium** (0.486 -> 0.630, worst-of-learned -> best-of-field). Medium eval
   routing is identical between the two heads (≤400 full-forward, 401-600 windowed@400), so the +0.144
   is pure head quality: tile-native training taught the head the 200-400 mid-range pairs the original
   320-crop head never saw. Whole-set span recall now 0.869 (<200) / **0.832 (200-1000)** / 0.0 (>1000,
   27-pair dead sliver).
2. **Part D can't do short** (0.470, was 0.953): its `--tiers` was `medium,long,xl` — it NEVER trained on
   short (≤150). Family view confirms: collapse is entirely 5S_rRNA (0.34) + tRNA (0.78), the two short
   families. **Decision (2026-07-02): deploy length-routed — original band head on short, Part D on
   medium/long/xl.** A unified all-tier head ("Part E") was scoped but declined: the short decontam pool
   is 9,200 seqs (76% of all training data) and monoculture (tRNA+5S), so a raw add would starve the far
   tiers; the old head already scores 0.953 on short, so routing is good enough. Would need balanced
   sampling (cap short ~1,500 + keep all 2,860 far) if ever revisited.

Caveat unchanged: absolute scores optimistic (ArchiveII regular structures); every model scored
identically here, so ours-vs-theirs is fair. Medium is still the floor (0.630) -> §4c investigates why.

---

## 5. Honest caveats

- **Trust ranking + relative deltas, not decimals.** Absolute scores are optimistic (short ~0.95,
  tRNA ~0.99 vs literature ~0.65-0.70); ArchiveII families are regular structures.
- **Decontamination is vs bpRNA-1m**, not each model's own pretraining corpus.
- **>2,048-context far recall is only 0.316** (vs 0.763 within context) — but that is 215 pairs
  (0.18% of all far GT), and **DIAGNOSED 2026-06-30 as a 2-molecule artifact, not a fixable limit**
  (see §7). Only 2 held-out seqs exceed 2,048 nt; a crop-invariance probe shows those pairs do NOT
  recover when re-embedded at low positions, so it is neither the embedder's ~2,048 context nor the
  head's 1,000-nt read cap — they are intrinsically hard long-span pairs in the two biggest rRNAs.
- Far pairs here are **nested** base pairs (ArchiveII labels are 0% pseudoknot), not tertiary
  contacts.

---

## 6. Artifacts

- `compare_backbones.py` — `tile_logits`, `ProbeProvider._map_tiled`, `--tiled/--tile/--halo`,
  `build_probe_head(norm=...)` with `ChannelNorm`, `--norm` flag. Band mode unchanged/default.
- `train_probe_tiled.py` — tile-native ChannelNorm trainer (batched, incremental best-ckpt save).
- `tiled_experiment.py` — gates + far-isolated metrics (far mean-AP, threshold/greedy far recall,
  near self-check, by-trained-context split).
- Heads: `probe_dgrna.pt` (band/Part A), `probe_dgrna_tiled.pt` (Part B ChannelNorm).
- Results: `results_tiled_dgrna.json` (Part A), `results_tiled_dgrna_partB.json` (Part B).

## 7. The >2,048 sliver — DIAGNOSED and CLOSED (2026-06-30, `diagnose_context.py`)

The parked "train on longer reads" plan was checked *before* spending ~2 h retraining, with a
15-min no-retrain probe on the Part B head (`results_context_diagnosis.json`). Verdict: **do not
retrain, and do not do RoPE context extension for this** — neither fix is indicated.

- **It is a 2-molecule artifact.** Only **2** held-out seqs exceed 2,048 nt (L=2,904 and 2,968).
  The "gt2048 recall 0.316 / 215 pairs" came entirely from those two, so it is noise, not a trend.
- **Crop-invariance rules out the embedder's ~2,048 context cap.** Re-embed the missed j>2,048 far
  pairs inside a shorter window so the *same nucleotides* sit at low positions:

  | same pairs, read as | far recall |
  |---|---|
  | full length (positions >2,048) | 0.231 |
  | cropped into ≤2,048 context | 0.254 |
  | cropped into ≤1,000 context | 0.239 |

  Flat — relocating into the embedder's (and head's) fully-trained range recovers nothing. Confound
  is clean: 120/120 in-context good pairs survive a 1,000-crop, so the probe is trustworthy.
- **Not the head's 1,000-nt read cap either:** crop-to-1,000 is the head's exact training regime and
  the pairs still fail → longer-read retraining would very likely not move them.
- **1a recall-by-deepest-position is jagged, not a cliff** (j 1,000–1,500 is the *best* bucket at
  0.916, n=6,762) → recall is dominated by which molecule/family a pair lives in, not by absolute
  position. The high-j misses are intrinsically hard long-span nested pairs in the two biggest rRNAs.

Lesson: a cheap check-first probe (crop-invariance) closed the task and saved a 2 h+ retrain. The
general RoPE context-extension idea remains valid for *other* motivations, just not for this sliver.
