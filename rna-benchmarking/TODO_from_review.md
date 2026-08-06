# TODO — changes from George's PR #17 review + Issue #18

Source: George Stephenson's review on [gsstephenson/UltraFold#17](https://github.com/gsstephenson/UltraFold/pull/17)
and [Issue #18](https://github.com/gsstephenson/UltraFold/issues/18). Compiled 2026-07-16.

**Do them roughly in this order.** Phase 0 is a gate George set on purpose — don't skip it.
Phases 1–4 are the *required changes* for the honest write-up in your own repo. Phase 5 (Issue #18)
is the next project, only after 1–4. Phase 6 is a "don't" item.

---

## Phase 0 — The gate (do this FIRST, before running anything)
- [ ] **Write down your predicted leave-family-out (LFO) F1 for 16S, 5S, and tRNA — and *why* — before you run it.** George cares about the prediction + your reaction more than the number. Commit it to a file (or a comment on the PR) so it's timestamped before the result.

## Phase 1 — Honest evaluation (the core required change)
- [ ] **Report the provably-unseen subset (n = 2,712) F1 as a headline number** — it already exists in your pipeline; surface it.
- [ ] **Report a family-balanced macro-F1** as the headline instead of the pair-weighted pooled 0.898 (which is ~80% 16S rRNA alone — verified: 905,562 / ~1.14M pairs).
- [ ] **Run leave-family-out (LFO)** on the lead families (16S, 5S, tRNA): retrain the probe head with each family held out of training, test on it, report.
- [ ] **Rewrite the benchmark doc's fairness framing.** Delete the "every model is inflated equally, so the head-to-head is fair" claim — it's the flawed reasoning. Family-regularity only helps the method that *trained* on those families (yours); RNAstructure/EternaFold never train. Lead with the honest numbers; keep pooled 0.898 only as a clearly-labeled secondary figure.

## Phase 2 — Keep the paper and the code in sync (the tiling)
- [ ] **Wire `tile_logits` into the deployed `fold()` path** for long sequences (L > ~600) with a proper conv halo — OR — **correct the docs** to say the deployed path is a full-map forward and **add a length/memory guard** so >1200 nt doesn't silently OOM.
- [ ] **Add an equivalence check**: tiled forward == full-map forward on a medium sequence (proves the "tiling exact" claim; ChannelNorm).

## Phase 3 — Reproducibility
- [ ] **Ship the eval / training / split scripts** so every table in the report reproduces from scratch (the seed-1016 split, the decontamination screen, the per-tier/per-family/LFO/provably-unseen evals).
- [ ] **Checksum the weights** — record md5/sha256 of `probe_dgrna.pt` and `probe_dgrna_tiled_partD.pt` in the repo.

## Phase 4 — Tests
- [ ] **Add unit tests for the decoder** (`decode.py` is pure NumPy — the easiest thing to test): nested-DP correctness, greedy, `min_sep` enforcement, symmetrization, and `pairs_to_dotbracket` (nested + crossing-dropped-balanced cases).

## Phase 5 — Relocate to your own repo (first author)
- [ ] **Stand up your own repo** for the DGRNA sequence-only folder, **you as first author**, with its own README / LICENSE / CITATION. George offered to help set it up.
- [ ] **Coordinate closing PR #17** against UltraFold (George plans to close it; the work moves over).
- [ ] Carry Phases 1–4 into that repo (the honest numbers + reproducibility + tests are the price of the write-up).

## Phase 6 — Issue #18: DGRNA priors → UltraFold (the NEXT project, after 1–4)
Goal: DGRNA *assists* (not replaces) UltraFold by supplying **calibrated long-range pairing priors**
where the windowed, probing-directed pipeline is blind. Reuses your calibrated probe head.
- [ ] Generate DGRNA's **calibrated** L×L pairing map for the full sequence (reuse the probe head — **not** raw attention).
- [ ] Extract **high-confidence long-range pairs** (|i − j| beyond the fold window, ≤600 nt max-pair-distance) as soft priors.
- [ ] Feed them in as a **separate, clearly-labeled soft channel** alongside the SHAPE/DMS restraint — **never overwrite the measured reactivity**. Soft priors (or high-confidence-only on a real probability threshold), **not** blanket hard constraints.
- [ ] Merge as usual; the DMS evidence stays the primary driver; keep priors in trimmed interiors away from window seams.
- [ ] **Validate on an external known-structure + DMS-MaP benchmark** (NOT ESR1 — no ground truth). Baselines: probing-directed UltraFold alone, and RNAstructure-alone with `-md` + ShapeKnots.
- [ ] Metric: does adding the priors improve MCC / sensitivity / PPV of the reactivity-directed consensus (especially long-range) **without** degrading well-determined regions?
- [ ] **Gate:** report a statistically significant improvement over probing-directed UltraFold on held-out targets before it ships as more than experimental. **A null result is an acceptable, honest outcome.**
- [ ] Ensure **no regression** on the golden outputs when the prior is off (the default).

## Phase 7 — Don't
- [ ] **Hold off on PR #16.** Forcing raw averaged attention as *hard* constraints and overwriting experimental SHAPE with model-derived reactivity are both unsafe. #18 is the correct version of that idea.
