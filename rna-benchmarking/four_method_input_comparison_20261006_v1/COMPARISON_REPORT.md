# Fixed-model comparison: dev1756 and Weeks22

Status: **COMPLETE**. Structural macro-F1; higher is better. No training or checkpoint reselection.

## Validation: 1,756 RNAs

| Input | Model | All (n=1756) | S (n=1707) | M (n=43) | L (n=6) |
|---|---|---|---|---|---|
| Sequence only | DGRNA | 0.7110 | 0.7187 | 0.4670 | 0.2819 |
| Sequence only | RiNALMo | 0.8503 | 0.8586 | 0.5955 | 0.3379 |
| Sequence only | SuperFold | 0.5191 | 0.5227 | 0.4053 | 0.3093 |
| Sequence only | UltraFold | 0.5359 | 0.5387 | 0.4550 | 0.3362 |
| Sequence + RNet | DGRNA | 0.7214 | 0.7288 | 0.4875 | 0.2782 |
| Sequence + RNet | RiNALMo | 0.8546 | 0.8627 | 0.6026 | 0.3398 |
| Sequence + RNet | SuperFold | 0.5230 | 0.5268 | 0.4096 | 0.2494 |
| Sequence + RNet | UltraFold | 0.5259 | 0.5288 | 0.4393 | 0.3413 |

## Weeks: all 22 RNAs

| Input | Model | All (n=22) | S (n=13) | M (n=5) | XL (n=4) |
|---|---|---|---|---|---|
| Sequence only | DGRNA | 0.7263 | 0.8234 | 0.6710 | 0.4801 |
| Sequence only | RiNALMo | 0.7015 | 0.7436 | 0.6995 | 0.5671 |
| Sequence only | SuperFold | 0.6881 | 0.7450 | 0.6736 | 0.5213 |
| Sequence only | UltraFold | 0.7378 | 0.7846 | 0.7650 | 0.5517 |
| Sequence + RNet | DGRNA | 0.7325 | 0.8301 | 0.6476 | 0.5214 |
| Sequence + RNet | RiNALMo | 0.7039 | 0.7450 | 0.7053 | 0.5687 |
| Sequence + RNet | SuperFold | 0.7066 | 0.7731 | 0.6308 | 0.5854 |
| Sequence + RNet | UltraFold | 0.7304 | 0.7943 | 0.7010 | 0.5596 |
| Sequence + measured SHAPE | DGRNA | 0.7266 | 0.7960 | 0.7097 | 0.5224 |
| Sequence + measured SHAPE | RiNALMo | 0.7022 | 0.7393 | 0.7094 | 0.5728 |
| Sequence + measured SHAPE | SuperFold | 0.8374 | 0.8650 | 0.8235 | 0.7653 |
| Sequence + measured SHAPE | UltraFold | 0.6904 | 0.6480 | 0.7887 | 0.7052 |

## Reading these tables

- Length tiers: S ≤300 nt, M 301–600, L 601–1,000, XL >1,000. Empty tiers are omitted independently for each panel.
- Each RNA has equal weight in each macro-F1 average. Dev has no confirmed measured-SHAPE input condition.
- DGRNA uses the saved binary LoRA + physics ON checkpoint (03); RiNALMo uses the continuous LoRA + physics ON checkpoint (11). The same weights are used across every input condition. Sequence-only marks the whole SHAPE profile MISSING; the sequence-derived BPP input remains active.
- RNet means the official sequence-predicted 2A3/SHAPE channel. It is not experimentally measured or derived from a known structure. Dev reuses the locked RNet cache; Weeks profiles are computed from each complete original sequence, including the four long RNAs.
- All measured Weeks values are authentic published inputs. No fitting, normalization to the reference, or checkpoint selection is done on this panel. Previously verified learned-model scores are reused when checkpoint, input, and scoring identities agree.
- All four long Weeks RNAs use the same 1,000-nt/stride512 windows for the learned models, with whole-RNA binary ranks and covered-pair averaging. Entire original references, including pseudoknots, are scored. The short nested decoder cannot predict crossing pairs. For ecoli_23S, 13 reference pairs fall outside every neural window and remain in the scoring reference.
- SuperFold denotes this repository's Python3 implementation of SuperFold assembly with the RNAstructure engine, not the unmodified upstream Python2 executable. UltraFold uses the genuine EternaFold engine and PLUS_POTENTIALS parameters. Both retain native energy/assembly settings. Benchmark copies skip downstream plotting; UltraFold also fixes two execution failures: no-evidence constraints use native BPSEQ, and assembly recognizes the engine's existing unknown-base encoding. These fixes do not fabricate reactivity or fit parameters. Exact source versions are recorded per result.
- Native input preprocessing differs by method: RNAstructure applies its SHAPE pseudoenergy; EternaFold treats negative reactivities as missing. Raw profiles and exact commands are saved. The unused map-format error column is a placeholder, not an experimental uncertainty measurement.
- With user approval, SuperFold encodes unsupported ambiguity symbols as N (unknown) for eight dev RNAs in both input conditions. Original sequences and profiles are preserved; every changed position is recorded. No ambiguous position is assigned a specific A/C/G/U base.
- The datasets are internal dev and a previously inspected public transfer panel. The Weeks short panel includes one exact training match and four containment matches; neither panel is proven family/pretraining independent. The starting RiNALMo checkpoint already had structure fine-tuning. Scores describe these particular checkpoints and panels, not a controlled comparison of pretraining or architecture alone.
- Missing or failed runs are never scored as empty predictions or dropped to inflate an average. A cell has no reported average until all expected RNAs in that column are complete.

## Evidence

See `protocol.json`, `input_lock.json`, per-RNA `results/`, native input/log/CT files in `native/`, `comparison.tsv`, `verification.json`, and worker logs. Original training checkpoints and earlier evaluations are preserved.
