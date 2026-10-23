# Four-method input comparison

This is evaluation only. It never retrains a model, creates an optimizer, chooses a new checkpoint, or tunes against Weeks.

## Fixed scope

- DGRNA checkpoint `03_DGRNA_loraON_binary_physicsON/best.pt`.
- RiNALMo checkpoint `11_RiNALMo_loraON_continuous_physicsON/best.pt`.
- SuperFold assembly through this repository's Python3 RNAstructure engine.
- UltraFold assembly through its EternaFold engine.
- All 1,756 original matched dev IDs: sequence-only and sequence + predicted RNet.
- All 22 Weeks RNAs: sequence-only, sequence + predicted RNet, and sequence + measured SHAPE.
- Tiers: S ≤300, M 301–600, L 601–1,000, XL >1,000; omit empty tiers independently in each panel.

The same selected neural weights are used across inputs. Sequence-only means MISSING SHAPE, with the existing sequence-derived physics BPP retained. The four long Weeks RNAs use the previously evaluated common 1,000-nt/stride512 neural windows. Whole reference structures are scored.

## Preparation and executed gates

`prepare.py` verifies the original training input lock, preserves RNA identities, generates full-sequence Weeks RNet predictions, and freezes the baseline source and input hashes. It copies current pipeline code; only a return after final consensus CT writing is added to skip downstream plotting. Folding and assembly functions are unchanged. Baselines use native parameters without tuning. All-MISSING profiles represent absent SHAPE rather than fabricated measurements.

The executed supported-input baseline gate passed 50 cases covering both engines, all available tiers, all input modes, the longest Weeks RNA, all nine dev ambiguous RNAs in UltraFold, and the N-only dev RNA in SuperFold. Eight dev RNAs have IUPAC symbols RNAstructure cannot read. The user approved encoding those unsupported symbols as N (unknown) in SuperFold sidecar profiles; all 16 predictions across the two input conditions subsequently passed. Original sequences and profiles are preserved with explicit position mappings. A native failure never becomes an empty prediction. The learned-model gate passed, including missing-signal inference and the long-window path. Saved dev/RNet and Weeks/measured scores are reused only after checking exact checkpoint identities and recomputing metrics from saved pairs.

Two native execution failures were fixed only in isolated benchmark copies: all-MISSING SHAPE plus inferred EternaFold constraints now uses standard BPSEQ, and EternaFold assembly recognizes its own unknown-base encoding while retaining original sequences. Energy parameters and inferred constraints are not fitted or replaced. Original code copies, failed attempts, and lock revisions are preserved.

## Detached execution

The detached supervisor ran in tmux session `rna-four-method-20261006-v1`. Neural evaluation completed first. The baseline batch completed all 7,140 scheduled predictions without failure, using 24 RNA workers and four native window workers for long RNAs. Closing SSH leaves an active tmux job running; the remote PC must remain on and awake.

Current state: **14,312/14,312 predictions are complete and verified**. All 20 conditions across dev1756 and Weeks22 are complete. The resumed baseline batch reused its earlier results and finished all 16 remaining predictions without failures. The final verification reparsed native structures, recomputed all metrics, checked locked inputs and checkpoints, and confirmed every encoded position against its original profile. No evaluation job remains running.

`protocol.json` records `superfold_ambiguity_encoding: N_UNKNOWN_USER_APPROVED` and the approval time. `ambiguity_policy_approval.json` records the changed hashes. Previous protocol, lock, reporting code, and notes are preserved under `lock_revisions/`; original data, checkpoints, and baseline source snapshots are unchanged. No model training was run.

`status.json`, `baseline_progress.json`, and `learned_progress.json` record live progress. `baselines_full.log` and `learned_full.log` hold child output. The supervisor does not silently restart on failure; inspect failed jobs before rerunning. A rerun preserves completed per-RNA results and puts fresh native attempts in separate directories.

`summarize.py` renders current tables, marking incomplete conditions pending. `summarize.py --verify` requires complete coverage, rechecks source/checkpoint hashes, reparses native CTs, recomputes all metrics, checks all nine dev whole-MISSING RNet profiles against sequence-only predictions, and generates the final side-by-side PNG/PDF tables.

This remains an internal-dev/public-transfer comparison, not a blind test. Native preprocessing of negative SHAPE differs by engine; raw profiles and commands are retained. RiNALMo's starting checkpoint was already structure-fine-tuned. Historical runs, original input data, and their checkpoint bytes remain preserved.
