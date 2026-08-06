# SRP per-family LoRA — why attempt #1 failed (and what we're doing about it)

**Status:** ❌ Attempt #1 **diverged** → ✅ **v2 stable** (fix worked; +0.212 on LCO SRP-medium) →
❌ **fails the cross-provenance memorization test.** The LoRA lifts SRP that *resembles* training
(LCO +0.21, homol +0.10) but is **flat on the one genuinely-novel large SRP** (`2xkv_B` +0.018) — the
pre-registered memorization-amplification signature. Stability fixed, no collateral damage (tmRNA
canary held), but the *scientific* target (novel SRP) is not solved — as the data-thinness argument
predicted. **Parked.** See [v2 results](#v2-results).

**Date:** 2026-07-10 · **Files:** `train_lora.py`, `lora_dgrna.py`,
`../_tmp/.../scratchpad/log_lora_srp.log`, `LORA_PREREGISTRATION.md`

---

## TL;DR

We tried to nudge the frozen DGRNA backbone (via LoRA adapters) so it could "see" the ~30% of SRP
base-pairs that its frozen features currently miss. The run **diverged at epoch 2** and never
recovered. The crash was caused by **missing gradient clipping + too-hot adapter learning rate +
2× adapter scaling** — all fixable. But even a stable run is limited by data: there is essentially
**one** genuinely-novel large SRP 3D structure in existence to train a general skill from and to
grade it on. So this is parked-or-one-retry, not a big campaign.

---

## Explain-like-I'm-12 version

### What we were trying to do
Our system has two parts:
- A big **"reader" brain** (the frozen DGRNA model) that turns an RNA into numbers describing each letter.
- A small **"guesser"** (the head) that reads those numbers and says *"letter 5 pairs with letter 40."*

For one stubborn family — **SRP** — we found earlier that about **30% of the real pairs are invisible
in the reader's numbers.** The information just isn't there, so no matter how clever the little
guesser is, it can't find pairs the reader never wrote down. The only way to help is to **change the
reader brain itself.**

### The tool: LoRA (the sticky-notes trick)
Retraining a 100-million-piece brain is huge and risky. **LoRA** sticks a few tiny **adjustable
sticky notes** onto the frozen brain — little correction dials that say *"when you read this, nudge
the numbers this way."* Only the ~1M sticky-note pieces learn; the 100M-piece brain stays frozen.
The notes start **blank** (they change nothing) and slowly learn to reveal the hidden pairs.

### What went wrong: it crashed
| epoch | "how wrong" (loss) | test score | what happened |
|---|---|---|---|
| 0 | 0.14 | 0.36 | 🟢 warming up, slightly better than before (0.34) |
| 1 | 0.08 | 0.34 | 🟢 still learning |
| 2 | **0.18** | **0.00** | 💥 **fell off a cliff** |
| 3–7 | 0.25–0.29 | ~0.01 | 🔴 never recovered |

For two rounds it learned nicely (the "how wrong" number went down). Then in round 3 the sticky notes
went haywire, the brain's numbers turned to garbage, and the test score dropped to **zero** — it
couldn't find a single correct pair. It never came back. The best saved checkpoint (0.36) is from
round 0, *before* it had really learned anything, so it's basically the old frozen system with a tiny
bump — **not a real result.**

This is a **"the training crashed"** failure, not a **"the idea is impossible"** failure.

### Why it crashed — the bike-down-a-hill picture
1. **No brakes (the big one).** Good training has a speed-limiter called *gradient clipping*: "never
   take a step bigger than THIS." Our script **didn't have one**, so one weird example produced a
   giant push and the notes flew off the road.
2. **Pedaling too hard.** The step-size dial (`lora-lr` = 1e-3) is fine for the little guesser but too
   aggressive for nudging a live reader brain.
3. **The notes were shouting.** We set their influence to **2×** (`alpha/r` = 64/32), amplifying every
   wobble.

All three are fixable in about an hour: add brakes, pedal gentler, turn the notes down to a whisper.

### Why it may not be worth chasing anyway (the data problem)
To honestly prove we taught a *general* new SRP skill (not just memorization), we need SRP structures
the model has **never seen**. In the entire world of solved 3D structures there is essentially **one**
genuinely-new full-size SRP molecule (`2xkv_B`); everything else is tiny fragments or near-copies of
training data. So even a perfect run would be learning a general skill from almost no independent
examples and grading it on ~1 molecule — like claiming you can cook any dish after practicing and
being tested on a single recipe. Meanwhile the **safe wins we already banked** (per-family threshold
+ no-crossing decoder) lifted medium-tier RNAs **0.63 → 0.72** with none of this risk.

---

## Technical diagnosis

### The divergence signature
- Loss decreased monotonically epochs 0→1 (0.139 → 0.083), then **jumped** to 0.182 (ep2) and rose to
  0.291 (ep3) before crawling back to 0.246 (ep7) — never recovering the ep1 level.
- Val micro-F1 (pairs_deployed@0.1, on 259 held-out leave-cluster-out SRP-medium) collapsed
  0.356 → 0.344 → **0.000** and stayed at ~0.01. A hard collapse to near-zero output usefulness.
- Best saved = epoch 0 (0.356), i.e. adapters barely off zero → effectively the frozen baseline (0.342).

### Contributing causes (code-level)
1. **No gradient clipping** in `train_lora.py`'s step loop (`opt.zero_grad(); loss.backward();
   opt.step()` with no `clip_grad_norm_`). Primary suspect for the abrupt epoch-2 blow-up.
2. **`lora-lr` = 1e-3** applied to adapters that perturb a *live* bf16 backbone — hot. (The frozen
   head trained stably at lr 1e-3 in `log_lco_frozen.log`, but there the backbone was fixed and
   embeddings were cached; a live backbone is a different, stiffer optimization problem.)
3. **`alpha/r` = 64/32 = 2.0** doubles the adapter contribution, amplifying instability.
4. Possible aggravators under review: `pos_weight` = 50 (large positive-class gradient), bf16 autocast
   through the live backbone with fp32 LoRA params, no LR warmup, coupled head+adapter optimization
   (head at 1e-3 chasing a moving backbone).

### The comparison baselines (for the eventual clean run)
- **Honest LCO target = 0.342** (`results_lco_frozen_baseline.json`): a fresh head trained with the
  held-out clusters *excluded*, scored with the deployed decoder. This is what a real LoRA must beat.
- Do **not** compare against 0.79 (`baseline_medium_val` in `results_lco_srp.json`) — that's the
  deployed/memorized head scored on its own homologs, inflated.
- Pre-registered novel-SRP / homol-SRP / tmRNA-canary sets and pass/fail rules: `LORA_PREREGISTRATION.md`.
- Paired eval harness (frozen vs LoRA, same structures, one process): `scratchpad/post_lora_eval.py`.

---

## The fix

A 5-agent diagnosis workflow (3 independent lenses → synthesis → adversarial verify; verdict:
**sound**) pinned the mechanism and produced the config below. Applied to `train_lora.py`
(compile-clean) and relaunched as **v2** (`lora_srp_v2.pt`, `log_lora_srp_v2.log`).

### What actually caused the blow-up (corrected)
All three lenses agreed: the ep1→ep2 jump was a **single unbounded optimizer step irreversibly
corrupting the shared live backbone** — after which the head just re-fits the ruined features (train
loss re-descends) while val stays dead at 0. The **real stabilizer is the ~10× smaller effective
adapter step**, not the clip. Under Adam the effective weight-perturbation per step is
`lora_lr × (alpha/r)`: v1 was `1e-3 × 2.0 = 2e-3`; v2 is `2e-4 × 1.0 = 2e-4`. Cumulative adapter
drift over the full run drops from ~8 (which tipped over at ~epoch 2) to ~3.2 — comfortably below the
empirical divergence threshold.

> **Two honest corrections from the adversarial pass** (don't repeat the sloppy version):
> 1. **Gradient clipping is largely inert under Adam** (Adam is ~scale-invariant to uniform gradient
>    scaling). It's kept as a cheap **NaN/inf tripwire**, not the thing preventing divergence. So do
>    **not** later argue "clipping makes it safe to raise `lora-lr`" — that's unsound.
> 2. **`pos_weight`=50 was almost certainly not the driver** (Adam cancels uniform scaling). Kept at
>    50 for strict parity with the frozen baseline, not because it was dangerous.

### v2 config
| knob | v1 (diverged) | v2 (fixed) | why |
|---|---|---|---|
| adapter LR (`--lora-lr`) | 1e-3 | **2e-4** | the actual stabilizer (~5× smaller step) |
| `alpha` (`--alpha`) | 64 | **32** | scaling `alpha/r` 2.0 → 1.0 (halves perturbation, capacity unchanged) |
| grad clip (`--clip`) | none | **1.0** | NaN tripwire + rare-spike cap |
| LR warmup (`--warmup-steps`) | none | **300 steps** | smooths the early transient (Adam 2nd-moment still biased) |
| NaN/inf guard | none | **skip step** | non-finite loss *or* grad-norm → nothing committed to the backbone |
| head LR (`--lr`) | 1e-3 | 1e-3 (unchanged) | the only proven-stable rate; decoupled from adapters |
| `pos_weight`, `epochs`, `rank`, seed | 50, 8, 32, 1016 | **unchanged** | preserve apples-to-apples parity with `probe_lco_frozen.pt` (0.342) |

**Parity caveat:** warmup now also touches the head group (eval-neutral over 300 steps), so head
dynamics aren't byte-identical to the frozen baseline — but data/split/holdout/decoder/`pos_weight`/
epochs/seed are all unchanged, so `LoRA_val` vs frozen `0.342` remains a valid comparison.

**Deliberately NOT done on the first retry:** AdamW `weight_decay`=1e-2 on the LoRA group (the one
genuinely-missing safeguard per the verifier — directly bounds adapter magnitude). Held back because
the 10× LR cut already tames accumulation, and adding a restoring force risks over-regularizing the
small signal we're trying to detect. It's the **documented next lever** if v2 drifts.

### Abort rules (healthy vs. relapse)
- **Healthy:** train loss decreases smoothly (no >1.5× upward jump between epochs); val ≥ 0.342 from
  ep0 and ideally climbs past the old ep0 best of 0.356.
- **Abort/failure:** val hits 0.000 or drops below ~0.30 at any epoch (the old collapse), or `nstep`
  prints far below 2000 (persistent non-finite gradients). Signal is visible by ep2–3.

### Launch (v2)
```
./.venv/bin/python train_lora.py --epochs 8 --train-n 2000 --tiles-per-seq 4 \
  --rank 32 --alpha 32 --lr 1e-3 --lora-lr 2e-4 --pos-weight 50 \
  --clip 1.0 --warmup-steps 300 --seed 1016 \
  --holdout-ids-file .../scratchpad/results_lco_srp.json \
  --lco-json .../scratchpad/results_lco_srp.json \
  --out .../scratchpad/lora_srp_v2.pt
```
Then `post_lora_eval.py` for the pre-registered verdict against `LORA_PREREGISTRATION.md`.

## v2 results

### Leave-cluster-out SRP-medium (same-provenance, de-duplicated) — ✅ big lift, stable
| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| SRP-val micro-F1 | 0.342 | 0.381 | 0.496 | 0.525 | 0.472 | 0.490 | 0.503 | **0.554** |

Best **0.554** (epoch 7), **+0.212** over the frozen clean baseline 0.342 (whose 95% CI topped at
0.361 — so this is far beyond noise). Loss descended smoothly 0.127 → 0.018; **no divergence.** The
stability fix worked and the adapters clearly learn SRP structure that transfers to held-out clusters.

> **What this does and doesn't prove:** the LCO set removes *near-duplicate* training clusters, so a
> +0.21 lift here means the LoRA generalizes across SRP clusters — but it is still same-provenance
> (our ArchiveII/RNAStralign pool). It does **not** by itself rule out that the model is exploiting
> SRP-family regularities it saw relatives of. The memorization-vs-generalization verdict is the
> cross-provenance RNA3DB novel-SRP test below.

### Cross-provenance verdict (RNA3DB, gold 3D labels) — ❌ FAILS the pre-registered bar

Paired frozen-vs-LoRA on identical structures (`results_post_lora_eval.json`), LoRA-tiled vs frozen-tiled:

| set | frozen-tiled | LoRA-tiled | Δ | read |
|---|--:|--:|--:|---|
| D. LCO SRP-med (n=259) | 0.340 *(clean)* | 0.551 | **+0.211** | big lift, moderate-novelty SRP |
| A. Novel-SRP group (n=5) | 0.711 | 0.789 | +0.077 | inflated by pseudoreplicates ↓ |
| B. Homol-SRP (n=18) | 0.587 | 0.684 | **+0.098** | memorization detector rose **most** |
| C. tmRNA canary (n=29) | 0.756 | 0.770 | +0.014 | held ✓ (no collateral damage) |

**Novel-SRP per structure (the decisive decomposition):**
| structure | novelty | frozen-tiled | LoRA-tiled | Δ |
|---|--:|--:|--:|--:|
| **2xkv_B** (the one genuinely-novel *large* SRP) | cont 0.27 | 0.435 | 0.453 | **+0.018 (flat)** |
| 2j28_8 | cont 0.37 | 0.943 | 0.873 | **−0.070 (worse)** |
| 2pxf/2pxk/2pxv_B (3 copies of one 49-mer) | cont 0.49 | 0.62–0.77 | 0.914 | +0.15…+0.29 |

**Verdict = the pre-registered FAILURE signature (memorization amplification):** HOMOL-SRP rose
(+0.098) while the genuinely-novel `2xkv_B` stayed ≈ 0.43 (+0.018), and the novel-group lift (+0.077)
is *smaller* than the homol lift (+0.098) **and** entirely carried by three copies of one 49-nt
fragment. The benefit is a **gradient that decays with novelty**: huge on moderate-novelty SRP
(LCO +0.21), largest on exact homologs (+0.098), and **~zero on the one genuinely-novel large
molecule**. Against the **deployed** system (short SRP route to the `orig` head), the novel-SRP group
is a *tie* (frozen-orig 0.794 vs LoRA-tiled 0.789) — the LoRA adds nothing on truly-novel SRP over
what we already ship.

**The two real positives** (do not throw these away):
1. **Stability fix worked perfectly** — v1's hard divergence → a clean, monotone, non-diverging run.
2. **tmRNA canary held** (0.756 → 0.770) — the backbone LoRA did **not** damage the one other family
   we checked. (Caveat: only tmRNA was canaried; a full all-family/all-tier sweep is required before
   any deployment, because a backbone LoRA changes the embeddings *every* head consumes.)

**Bottom line:** the LoRA is a genuine, large win for SRP that *resembles* known SRP, but it does
**not** solve genuinely-novel SRP — exactly the outcome the data-thinness argument predicted. The
pre-registration did its job: the headline **+0.21 LCO** would have looked like victory; the
memorization-aware readout shows it is homology-assisted, not new-structure discovery.

### Decision
- **Not deployed as a "novel-SRP fix"** — it isn't one (tie vs the shipped system on `2xkv_B`).
- The moderate-novelty gain is real; deploying it would need a **full-family canary sweep** first
  (only tmRNA checked). Parked unless we specifically want better performance on
  SRP-similar-to-training and are willing to run that sweep.
- Artifacts kept: `lora_srp_v2.pt` (best epoch 7, LCO 0.554), `results_post_lora_eval.json`.

---

## Reproduce / files
- Trainer: `train_lora.py` (live-backbone LoRA). Adapters: `lora_dgrna.py`.
- Diverged run log: `scratchpad/log_lora_srp.log`; diverged ckpt: `scratchpad/lora_srp.pt` (do not use).
- Frozen clean baseline: `scratchpad/probe_lco_frozen.pt` (0.342), split in `scratchpad/results_lco_srp.json`.
- Verdict harness: `scratchpad/post_lora_eval.py` → `scratchpad/results_post_lora_eval.json`.
