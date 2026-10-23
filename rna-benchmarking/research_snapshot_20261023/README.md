# Verified research snapshot — October 23, 2026

See [project update](../PROJECT_UPDATE_20261023.md) for the experiment, findings and limits.

- `run_snapshot.json` is dated observed progress, not a live monitor.
- `frozen_bypass_comparison.pdf` presents the completed frozen comparison only.
- `frozen_bypass_summary.tsv` / `.json` contain overall and nonempty length tiers.
- `frozen_bypass_per_rna.tsv` includes F1/precision/recall differences against both references.
- `frozen_bypass_predictions.jsonl` retains 10,668 scored prediction records with 0-based pairs.
- `frozen_source_result_hashes.json` identifies the original local per-RNA result files.
- `verification.json` records export checks against independently verified source metrics.
- `publish_snapshot.py` rebuilds these compact exports from restored local artifacts;
  it reads experiments and does not alter training, physics or model parameters.

Six full training runs remain in progress at publication. Those results are not
presented as complete. Raw matrices, caches and weights are not included in Git.
