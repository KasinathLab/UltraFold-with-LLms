# UltraFold · LLM folding track (experimental)

> Sequence-only RNA secondary-structure prediction with a **frozen DGRNA language
> model** + a small trained **probe head** — no SHAPE/DMS restraints required.

![status: experimental](https://img.shields.io/badge/status-experimental-orange)
![track: research spike](https://img.shields.io/badge/spike-issue%20%2315-blueviolet)
![requires: CUDA](https://img.shields.io/badge/requires-CUDA-informational)

This is the research-spike deliverable for
[`docs/issues/15-gpu-dl-research-spike.md`](../../../docs/issues/15-gpu-dl-research-spike.md):
a **sequence-only, GPU, deep-learning folding mode**. As Issue #15 requires, it is a
**new method on its own track** — it does **not** touch, depend on, or change the
frozen v1 physics reference. Use it when you have **no chemical-probing data** (the
restraint-directed engines need a SHAPE/DMS profile; this one needs only sequence).

---

## Why this exists

The physics engines (`--engine eternafold|rnastructure`) are directed by per-nucleotide
SHAPE/DMS reactivities. When you only have a **sequence**, none of that applies. Modern
RNA language models learn base-pairing signal from sequence alone; this track turns a
frozen one into a folder that, on a shared decontaminated benchmark, is the **best
method on every length tier** and — most importantly for large RNAs — recovers
**long-range** pairs that a conventional diagonal-band readout scores at ~0%.

## How it works

```
sequence
  → frozen DGRNA embeddings              (L, 768)     backbone.py   (bidirectional Mamba2)
  → outer-concat pair representation     (L, L, 1536)
  → length-routed probe head → logits    (L, L)       head.py       (ChannelNorm conv head)
  → sigmoid → symmetrize
  → nested-DP / greedy decode                          decode.py     (τ = 0.1, min-sep 4)
  → pairs · dot-bracket · contact matrix
```

- **Frozen backbone.** [DGRNA](https://github.com/TimothyChen225/DGRNA) — ~100M-param
  bidirectional attention-Mamba2 RNA encoder (Yuan, Chen & Pan, bioRxiv
  2024.10.31.621427), never fine-tuned. The head is the **only** trained part (~0.85M
  params), so results reflect *backbone* quality, not head capacity.
- **Length routing.** short (≤150 nt) → general band head (`probe_dgrna.pt`); longer →
  tiled long-range **Part D** head (`probe_dgrna_tiled_partD.pt`). Per-cell **ChannelNorm**
  makes tiled inference numerically identical to a full-map forward, so off-diagonal
  (long-range) pairs are produced instead of dropped.
- **Decoder.** Optimal non-crossing (nested) DP for L ≤ 600, greedy above. Because the
  benchmark labels are nested-only, forbidding crossings deletes guaranteed false
  positives — a free, family-agnostic gain.

## Results (headline)

Base-pair micro-F1 on a seed-1016, decontaminated 20% sample of ArchiveII + RNAStrAlign
(n = 8,223), every method scored identically. Full tables, per-family breakdown, and
honest caveats: [`docs/llm_dgrna_head.md`](../../../docs/llm_dgrna_head.md).

| Length tier | SuperFold¹ | EternaFold | RiNALMo (tuned) | **DGRNA (this track)** |
|---|--:|--:|--:|--:|
| short (≤150)     | 0.628 | 0.696 | 0.935 | **0.963** |
| medium (151–600) | 0.480 | 0.543 | 0.585 | **0.718** |
| long (601–1,200) | 0.448 | 0.536 | 0.550 | **0.897** |
| xl (>1,200)      | 0.388 | 0.502 | 0.576 | **0.920** |
| **pooled**       | 0.433 | 0.533 | 0.622 | **0.898** |

¹ RNAstructure MFE (SuperFold's physics core, run without SHAPE — the datasets have no
probing data). Long-range (200–1,000 nt) pair recall: band head ~0% → **84%** here.

## Requirements

This track is **not** installed by the core `requirements.txt` (which stays a lean
numpy/pandas/matplotlib stack). It needs a GPU ML stack and the external DGRNA model:

```bash
pip install -r requirements-llm.txt        # torch, transformers, mamba-ssm, flash-attn, ...
```

**DGRNA is a dependency, not vendored here** (it has its own license):

1. Make `import DGRNA` work — clone <https://github.com/TimothyChen225/DGRNA> and put it
   on `PYTHONPATH`, or set `DGRNA_PATH=/path/to/DGRNA`.
2. Place the checkpoint at `~/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt`
   (from the DGRNA repo's released weights).

Requires **CUDA** (mamba-ssm triton kernels + flash-attn); runs in bf16. The head
weights (`weights/*.pt`, 3.3 MB each) ship with this track; the ~100M DGRNA backbone is
downloaded separately per step 2.

## Quickstart

```python
from ultrafold.llm import fold

out = fold("GGGCGCUAGCUUGGACG...")   # any RNA/DNA string; T→U handled
print(out["dotbracket"])              # nested dot-bracket
print(out["pairs"])                   # 0-indexed (i, j) base pairs
print(out["head"])                    # 'short' or 'long' (which head ran)
```

Fold many sequences efficiently (load the backbone once):

```python
from ultrafold.llm import DGRNAFolder
folder = DGRNAFolder()                # device auto-detected; tau=0.1
for name, seq in sequences:
    out = folder.fold(seq)
```

The decoder alone (pure NumPy, no torch/DGRNA) is importable for scoring or reuse:

```python
from ultrafold.llm import pairs_deployed, pairs_to_dotbracket
```

## Files

| File | What |
|---|---|
| `backbone.py` | Load frozen DGRNA; per-residue embedder. DGRNA referenced, not vendored. |
| `head.py`     | `ProbeHead` / `ConvBlock` / `ChannelNorm` + `tile_logits`. The trained head. |
| `decode.py`   | Nested-DP + greedy decoders, dot-bracket / matrix helpers. Pure NumPy. |
| `predict.py`  | `fold()` / `DGRNAFolder` — sequence → structure with length routing. |
| `weights/`    | Trained head checkpoints (`probe_dgrna.pt`, `probe_dgrna_tiled_partD.pt`). |

## Limitations (read these)

- **Nested pairs only.** The training/eval labels contain 0 pseudoknots; this track
  predicts and is scored on nested pairs only.
- **Absolute F1 is optimistic.** ArchiveII/RNAStrAlign are curated, regular structures;
  trust the *ranking* and *deltas*, not the absolute decimals (all methods inflate equally).
- **No restraints.** This does not consume SHAPE/DMS — it is the sequence-only counterpart
  to the physics engines, not a replacement for probing-directed folding.
- **Two mid-size RNPs still trail RiNALMo** (SRP, RNase P) — a representational recall
  floor, documented in `docs/llm_dgrna_head.md`.

## Attribution

Built on **DGRNA** (Yuan, Chen & Pan, bioRxiv 2024.10.31.621427,
<https://github.com/TimothyChen225/DGRNA>). DGRNA is not redistributed here; install it
separately under its own license. UltraFold is GPLv3 (see repository `LICENSE`).
