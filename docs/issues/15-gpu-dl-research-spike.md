# GPU / deep-learning research spike (gated by restraint support)

<!-- labels: research, low, performance -->
<!-- milestone: v3.0 -->

## Summary
Investigate whether a GPU-native engine can ever fit UltraFold — explicitly as a **research
direction**, not a near-term efficiency fix. The 2024–2026 conclusion: there is **no maintained,
restraint-aware, EternaFold-equivalent GPU partition-function engine** to drop in today.

## Why GPU is not the cheap win
- EternaFold/CONTRAfold has **no GPU path** at inference (its multi build parallelizes *training*).
- GPU-native deep-learning models (UFold, MXfold2, RhoFold+, RNAformer, …) are **sequence-only**:
  they cannot ingest the SHAPE/DMS reactivities that are the point of the pipeline, and most emit
  contact maps, not calibrated base-pair probabilities for the Shannon step.
- `JAX-RNAfold` (GPU, differentiable) is a sequence-*design* tool — no restraints, no BPP.
- `RNAstructure partition-cuda` uses Turner params (not EternaFold) and its CUDA-build SHAPE
  support is unconfirmed.
- The cheap same-science speedups are CPU: parallelism (Issue 02) then linear-time (Issue 14).

## Spike questions
- [ ] Track restraint-conditioned models (e.g. a future RibonanzaNet variant that *consumes*
      input reactivities rather than predicting them) — does one emerge that fits?
- [ ] If the project ever deliberately moves to sequence-only folding, what is the best
      GPU-batched model for windowed inference (and how to produce a usable BPP)?
- [ ] Quantify achievable throughput vs parallelized EternaFold + LinearPartition before
      committing engineering.

## Decision gate
Pursue only if (a) a restraint-aware GPU engine becomes available, **or** (b) leadership decides
to fork a sequence-only mode. Any such change is a **new method/version** with full re-validation,
not a drop-in — and breaks the "faithful reference" framing.

## Update — prototype for spike question (b)
An experimental **sequence-only** folder now exists as a separate track:
[`src/ultrafold/llm/`](../../src/ultrafold/llm/) — a frozen DGRNA language model + trained
probe head, benchmarked in [docs/llm_dgrna_head.md](../llm_dgrna_head.md). It answers *"what
is the best GPU-batched model for sequence-only folding?"* (best method on every length tier
on a shared decontaminated benchmark; recovers long-range pairs a band readout misses). It is
deliberately kept **separate from the v1 physics reference** and does **not** consume
restraints, so it does not resolve spike question (a). The decision gate above is unchanged —
whether to adopt a sequence-only mode remains a leadership call.

## References
GPU/efficiency study "Lever B"; SOTA survey (DL models are sequence-only).
