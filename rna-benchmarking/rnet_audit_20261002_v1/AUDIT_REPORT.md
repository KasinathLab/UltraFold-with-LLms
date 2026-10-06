# Audit before RNet reactivity experiments — 2026-10-02

Scope: existing matched DGRNA D1–D6 and frozen RiNALMo C1–C6 training, their saved dev outputs, dataset/epoch orders/BPP, and current SuperFold/UltraFold result membership. Existing experiment files were not modified. No new model was trained or downloaded.

## Verified correct

- Canonical dataset SHA-256 equals the historical split manifest: `3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899`.
- Train ID SHA-256: `f05a5500562631526525128dd2a561b532ce15f19f91e396b6ebea030ec60c6a`; dev ID SHA-256: `ce35fde12a00849ace40c2e446754288dd96f94ec617646ac434d40bc2458024`.
- 33,356 train and 1,756 dev IDs; no duplicate IDs, missing records, split ID overlap, or exact/T–U normalized sequence overlap. Every matched RNA is within the 1022-nt cutoff (actual maximum 1014).
- Each of the three filtered epoch orders contains every train ID exactly once, no dev IDs, and correct sequence lengths.
- All 35,112 matched BPP files match their recorded hashes. Their original sequence hashes match the current dataset. Both backbones' BPP manifests are identical; the established cache has 28,332 EternaFold-cached and 6,780 ViennaRNA-computed entries.
- Every saved dev row for D1–D6, C1–C6, SuperFold and UltraFold has a gold pair count consistent with the current dataset and min separation 4. Membership and lengths agree. Recomputed contact F1 agrees within serialization rounding.
- All selected best checkpoints correspond to the maximum recorded dev macro-F1 (epoch 3). Saved module tensors are finite. All 124 DGRNA LoRA tensors changed from their shared initialization in all six conditions. All enabled early/late adapter tensors changed. These establish saved-weight updates, not an exhaustive replay of every training step.
- Both backbones' binary encoders produce identical values on the entire matched dataset and six-real input vectors despite a source cutoff disagreement.
- All 35,112 RNAs tokenize to L+2 RiNALMo tokens without truncation under the current local tokenizer.

## Wrong / requires correction

1. **Decoder identity and structural interpretation.** The executed runners and DGRNA repair reevaluator define `decode_pairs_deployed` as independent sigmoid thresholding at 0.5, retaining upper-triangle contacts separated by at least 4. This differs from `benchmark_real.pairs_deployed`, which uses nested dynamic programming at L<=600 and one-partner greedy matching above 600. A six-position counterexample mechanically demonstrates the difference. The saved counts prove that at least 307 D5 dev predictions contain more than floor(L/2) pairs; D1 has 711 such rows, C5 has 263. These are valid contact-evaluation measurements, but cannot be reported as valid secondary-structure outputs. The structural comparison with native SuperFold/UltraFold must be qualified and rebuilt under an explicit common output-validity/scoring contract.
2. **Misleading gate assertion.** `PROFESSOR_12WAY_FINAL_GATE_V3.py` calls the local threshold decoder "canonical pairs_deployed" without testing equivalence. Existing pass labels do not clear this issue.
3. **Missing-value cutoff discrepancy.** DGRNA's executed encoder uses >-900, while RiNALMo uses >-500 and the handoff says >-500 for both. A synthetic -700 counterexample produces different masks. The measured matched and six-real vectors produce no encoding disagreement, so no effect on those saved results was found. A common policy must be explicit for future runs.
4. **RiNALMo aggregate runtime undercounts resumed training.** Final condition runtimes include only work performed after restart (C1–C4 near zero; C5 only its final epoch). Sum per-epoch runtimes to estimate complete runs instead.
5. **Historical final-gate error.** The RiNALMo master log records `NameError: math is not defined` in the final consistency gate after training completed. The current gate source includes the missing import. The failed log cannot serve as evidence of a successful final gate; this audit independently checks the relevant saved artifacts.
6. **Unused DGRNA parameter.** `proj_seq.bias` is declared trainable but its factored forward never uses it; it is unchanged in all six checkpoints. The separate shared bias is used. This is a dormant parameter/count issue, not evidence of disconnected LoRA or reactivity.

## Data requiring an explicit policy

- 225 train and 9 dev sequences contain symbols outside A/C/G/U. Both existing backbones preserve residue length; DGRNA maps X to its unknown token. RNet handling is not verified. Do not silently drop RNAs or substitute concrete bases.
- ASH1-E1 (train) has an empty `secondary_structure` string and 44 valid pair labels. Its sequence and pairs match `shape_benchmark/data/ASH1-E1/gold.json`. Existing trainers use `pairs`, so this is an incomplete redundant field rather than evidence of an all-zero training target.
- There are 31 zero-pair training records and no zero-pair dev records. Gold pair coordinates, uniqueness and one-partner constraints are otherwise valid in the matched data.
- The original split explicitly says INTERNAL_DEV_LENGTH_STRATIFIED and NOT PROVEN FAMILY/CLAN DISJOINT. The dataset's `family` field records source/length categories, not verified biological families. Near-homology, foundation pretraining exposure and RNet training exposure remain unproven.
- Historical numerical discrepancies remain unresolved. In particular the DGRNA loader already calls `.eval()`, which contradicts a prior report's proposed train/eval explanation. This audit does not assert a numerical cause or exact replay of old training-time outputs.

## Safe to reuse

Dataset membership, valid `pairs` targets, split/epoch-order manifests, verified BPP bytes, model foundations, and checkpoints for reevaluation. Retain historical outputs as contact results with their actual decoder identity. Their integrity does not establish absence of all code bugs.

## Proposed protocol correction — not applied

Suggested exact replacement wherever current reports equate the threshold decoder with `pairs_deployed`:

> DGRNA D1–D6 and RiNALMo C1–C6 were evaluated using independent sigmoid contact thresholding at tau=0.5 with minimum separation 4. This is not benchmark_real.pairs_deployed. These scores measure contact prediction; validity-constrained secondary-structure performance requires separate checkpoint reevaluation.

Before RNet training, lock whether valid-structure macro-F1 becomes the primary checkpoint-selection metric while preserving contact F1 as a secondary metric. Reevaluating only the old best checkpoint would not establish which historical epoch is best under a different decoder. Check all epochs when making that claim. Existing source-of-truth documents require user approval before editing.

## Runtime estimate

Hardware currently observed: one idle RTX 3090, 24 GB.

- Historical DGRNA D5: 1.821 GPU hours for three training epochs, excluding some evaluation/setup. Budget about two hours per equivalent run.
- Historical frozen RiNALMo C5: 1.117 hours including dev evaluation. This is not a measured RiNALMo LoRA runtime.
- Planning budget for binary/continuous comparisons, no-reactivity controls, matching RiNALMo frozen controls, RNet cache generation and validation: approximately 1–2 elapsed days for an initial single-seed pass; roughly 3–5 days for three seeds. These are provisional allocations, not benchmarked predictions.
- RNet inference, RiNALMo LoRA memory/speed, and corrected decoder evaluation require bounded representative pilots before a firm ETA. Failures or protocol corrections add work. No full training run is authorized by this report itself.

Machine-readable evidence is in `audit_results.json`, `historical_results.json`, `checkpoint_audit.json`, `encoder_audit.json`, `token_alignment_audit.json`, and `ambiguous_sequences.json`. The recorded claim status is REQUIRES_PROTOCOL_REVIEW, not BUG_FREE.
