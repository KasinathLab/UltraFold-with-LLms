# RNet preflight and proposed runs

All 35,112 cached profiles verified; 34,878 official RNet predictions and 234 approved MISSING profiles.
RNet generation took 954 seconds. Conditioning uses predicted 2A3/SHAPE, column 0, not DMS or measured SHAPE.
RiNALMo LoRA passed actual-data gradients at lengths 30, 120, 300, 601 and 1014, including all 66 query/value sites.
Foundation parameters remained byte-identical. Zero-initialized LoRA and MISSING adapter bypass were exact.
Longest RiNALMo gradient step peaked at 14.02 GiB on the 24 GB GPU. DGRNA gradient/timing gates also passed.

## Proposed experiment matrix

| Backbone | LoRA | Encoding | Physics | New runs |
|---|---|---|---|---|
| DGRNA | ON | none, binary, continuous | ON and OFF | 6 |
| RiNALMo | ON | none, binary, continuous | ON and OFF | 6 |
| RiNALMo | OFF | none, binary, continuous | ON and OFF | 6 |

All 18 runs start fresh: one seed, three historical epochs and orders, identical matched split and frozen BPP bytes.
RiNALMo candidate: rank 32, alpha 32, zero dropout, query/value in every layer; 5,406,720 LoRA parameters.
Binary encoding preserves rank binarization; continuous retains raw floats without clipping.
Select only by full matched-dev structural macro-F1, corrected decoder, tau .5 and min separation 4.
Six repeatedly inspected RNAs remain a development diagnostic. RNet prior training exposure remains unknown.

## Estimated runtime

Pilot interpolation plus an allowance for I/O, dev decoding and checkpointing estimates **61.5–123.1 hours** for all 18 runs serially.
This is an estimate, not an observed full experiment; frozen RiNALMo conditions may be faster.
See experiment_plan.json for exact candidate settings, measured timings and caveats.

## Training gate

Full training has not started. The pasted recovery handoff explicitly requires approval after preflight.
Pilot updates are discarded and cannot initialize any production run.
