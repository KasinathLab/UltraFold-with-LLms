# DGRNA validation decoder calibration

The frozen Broader DGRNA epoch-3 checkpoint is queued for a 34-configuration sweep.

- Calibration uses 3,124 validation RNAs with 217 reference pseudoknot RNAs.
- Confirmation uses the remaining 2,818 RNAs with 217 reference pseudoknot RNAs, separated by split groups.
- Controls are original greedy decoding and RiNALMo-transferred prune/rescue.
- Grid varies greedy threshold 0.40/0.50/0.60/0.70, rescue physics weight 0.25/0.50, pruning cutoff 0.70/0.90, and two/three contiguous pairs per crossing stem.
- Require higher verified pseudoknot F1, no lower structure F1, and no higher false-call rate against DGRNA's transferred prune/rescue.
- One candidate is locked before confirmation. This is internal validation because these panels were inspected in earlier work.
- Full physics in the head is retained, including numeric RNet input to RNAstructure. The DGRNA SHAPE adapter uses the original binary encoding.

Generic Blanca jobs 30233479 (smoke), 30233480 (calibration), and 30233481 (selection) use blanca-curc-gpu/blanca-ivc with preemptable QoS and exclude every current BioKEM node. The accounting account remains blanca-biokem as required for generic access. The GPU script also checks its allocated node against the live exclusion list.

The smoke test gates all calibration work. A qualifying candidate automatically submits confirmation and a report with the same exclusions. No results are available yet. Slurm has not provided a reliable generic-Blanca start time. Test-only Alpine requests estimated December 15.
