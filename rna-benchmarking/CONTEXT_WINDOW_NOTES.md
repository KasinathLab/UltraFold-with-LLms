# RiNALMo Context-Window Extension — Ideas & Open Experiment

**Status:** parked idea (2026-06-22). Captured from the multi-molecule benchmark
discussion so it isn't lost. Not yet acted on.

## Why this came up

In the 20% ArchiveII+RNAStralign benchmark, RiNALMo-giga-ss's accuracy got
**worse as it was given more context** on long RNA:

| Tier | RiNALMo native (≤1022 full / 1000-nt windows) | RiNALMo 150/30 (small window) |
|---|--:|--:|
| long (601–1200 nt) | F1 0.36 | **F1 0.51** |
| xl (>1200 nt) | F1 0.44 | **F1 0.54** |

The small 150-nt window **beats** the large window on long molecules. So the
model's context limit (1024) forces the 150/30 windowing — but naively giving it
*more* context currently **hurts**, because it was never trained to resolve
long-range structure.

## Key architecture fact

RiNALMo uses **rotary position embeddings (RoPE)** — confirmed in the model
config: `"position_embedding_type": "rotary"`, `"max_position_embeddings": 1024`,
33 layers / hidden 1280 / 20 heads (giga, ~650M).

RoPE means **1024 is a soft training limit, not a hard architectural cap** (no
fixed learned position table to resize). Memory is NOT the blocker: ≤1022-nt
inference used only ~2.6 GB; a 3000-nt forward pass fits on a 24 GB 3090 with
FlashAttention.

## Ways to extend the context (increasing cost)

1. **RoPE interpolation (cheapest, ~hours).** Rescale rotary frequencies so
   positions 0–3000 map into the trained 0–1024 range — linear position
   interpolation / NTK-aware scaling / YaRN. A few lines on the rotary module +
   bump `max_position_embeddings`. Zero or light fine-tuning. Runs at full length,
   quality degrades.
2. **Continued fine-tuning at longer context (robust, days).** Raise the cap, then
   continue training on long RNAs (16S/23S) with their structures and long-range
   supervision. RoPE adds no params, so it's "just" more training. **This is where
   the dual-3090 box pays off.**
3. **Raise the cap and feed longer sequences as-is.** RoPE extrapolates (poorly)
   beyond trained length without crashing.

## The load-bearing caveat

> Increasing the window **alone** will most likely NOT improve accuracy — and may
> hurt — because the model doesn't yet know what to do with the extra context.
> Context extension is **necessary but not sufficient**; it only helps if paired
> with long-RNA fine-tuning (option 1/3 **plus** 2).

## Cheap experiment to run FIRST (before any fine-tuning)

Apply RoPE position-interpolation and re-fold **only the xl tier** (1,762 long
RNAs) at a 2,048–3,000-nt window. Compare F1 to the existing 150/30 and native
numbers.

- interpolated-long **beats** 150/30  → context *was* the bottleneck → fine-tuning
  (option 2) is worth it.
- interpolated-long **does not** beat 150/30 → problem is **training, not context**
  → a bigger window won't help; don't invest in long-context fine-tuning blindly.

~1 hour of GPU time. Decisive either way. **This is the recommended next step on
the LLM side.**

## Pointers

- Benchmark harness: `benchmark_real.py` (RiNALMo, `--ctx/--win/--step` control the
  window — the experiment = bump these + add a RoPE-scaling hook in
  `Ultrafold._rinalmo_ss_contactmap` / `_load_rinalmo_ss`).
- Results that motivate this: `results_native.summary.json` (full-context),
  `results_product.summary.json` (150/30).
