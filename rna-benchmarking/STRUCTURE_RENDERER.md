# Reusable RNA structure comparison renderer

`render_structure_comparison.py` reads existing structures and writes a vector PDF.
It does not train, predict, fold, or choose checkpoints. Input conditions and models
are selectable; drawing a published reference is separate from locating a paper's
original illustration.

## Existing comparison results

Run from the repository root with the existing environment:

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/render_structure_comparison.py \
  --run-dir rna-benchmarking/four_method_input_comparison_20261006_v1 \
  --panel weeks --inputs measured \
  --output rna-benchmarking/structure_figures/weeks_measured.pdf \
  --svg-dir rna-benchmarking/structure_figures/svg
```

This selects all four methods and all 22 Weeks RNAs, with one comparison page per
RNA. Nothing is selected implicitly for `--inputs`. Replace `measured` with
`sequence rnet measured` to include all three conditions. This is a configurable
example, not a decision about the final report's scope.

- `--models DGRNA RiNALMo`: show only selected methods in this order.
- `--rna SAM_I_riboswitch_T_tengcongensis ecoli_23S`: select exact RNA IDs.
- `--detail-pages`: append a full-page diagram of every structure after each overview.
- `--layout circle`: use circular position diagrams rather than NAVIEW fold diagrams.
- `--base-label-limit 160`: show nucleotide letters only for RNAs this short or shorter.
- `--overwrite`: replace earlier rendered outputs. Source inputs cannot be overwritten.

The renderer requires NumPy, Matplotlib, and ViennaRNA's `RNA` module for NAVIEW.
They are already installed in `rna-benchmarking/.venv`; circular layout needs only
NumPy and Matplotlib. No additional tools or downloads are required.

## Portable input for another model or dataset

Provide a JSON manifest with sequence, reference, and predictions:

```json
{
  "pair_index_base": 0,
  "rnas": [
    {
      "id": "example",
      "sequence": "ACGUACGUACGU",
      "reference": {"pairs": [[0, 11], [1, 10]]},
      "predictions": [
        {"model": "Model A", "input": "sequence", "pairs": [[0, 11]]},
        {"model": "Model B", "input": "sequence", "dot_bracket": "((........))"}
      ]
    }
  ]
}
```

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/render_structure_comparison.py \
  --manifest inputs.json --output comparisons.pdf
```

Every structure must specify exactly one of:

| Field | Meaning |
|---|---|
| `pairs` | Explicit integer pairs; `pair_index_base` is 0 by default or 1 when declared. |
| `dot_bracket` | Full sequence-length string; supports `()`, `[]`, `{}`, `<>`, and `A/a` through `Z/z`. |
| `ct_path` | One-structure CT file with conventional 1-based numbering; path relative to the manifest. |

A structure can override the manifest's `pair_index_base` for its own pair list.
Internal pairs are 0-based, while figure nucleotide labels are 1-based. The
sequence retains its original symbols and positions. CT matching tolerates T/U
equivalence and original ambiguous positions encoded as native N/X; canonical
mismatches fail.

## What the figures mean

- The published reference occupies the left column; predictions use the remaining grid.
- Each structure gets its own coordinates using only its own supplied pairs.
- NAVIEW needs a nested structure. A maximum-size noncrossing subset supplies its
  layout scaffold; all original pairs, including pseudoknots, remain in the drawing.
  Connections outside the scaffold are dotted and their count is stated.
- Prediction connections are green for correct pairs and orange for extra pairs.
  The aligned arc strip underneath also shows missed reference pairs in blue,
  below the sequence line. That strip uses the same numbering for every model.
- Metrics are recomputed from exact pairs with minimum separation 4 by default,
  matching the saved comparison's rules, including empty-structure conventions.
  Drawing retains all supplied pairs even if a pair falls outside the metric filter.
- Large RNAs omit base letters to limit crowding. Vector output allows zooming;
  full-page detail diagrams give the same entire RNA more space. They are not
  cropped domains or original paper illustrations.

## Outputs and checks

For `comparisons.pdf`, the renderer also writes:

- `comparisons.manifest.json`: original pair lists, layout scaffold pairs, source
  hashes, metrics, renderer/version information, and page-to-RNA mapping.
- `comparisons.scores.tsv`: per-RNA/input/model metrics.
- Optional per-page SVG files in `--svg-dir`.

Missing predictions fail rather than becoming empty folds or reference copies.
Duplicate partners, out-of-range pairs, malformed brackets, CT identity/reciprocity
errors, result identity mismatches, and mismatched saved metrics also fail. All
selected inputs are validated before opening the output PDF. Original evaluation
inputs, checkpoints, and saved predictions are read without modification.

Run the scientific input/layout checks:

```bash
rna-benchmarking/.venv/bin/python -m unittest discover \
  -s rna-benchmarking -p test_structure_comparison_renderer.py
```

Preview examples are kept separate from the final Weeks report. The final choice
of input conditions and whether to include original paper figures remains open.

## Side-by-side pseudoknot comparison PDFs

For multi-panel side-by-side NAVIEW diagrams highlighting crossing pairs in color
(following `professor_results_20261114_v1/structures_only.py` and `interpret_results.py`),
use `render_pk_side_by_side.py` (which imports `layout()` and `draw_structure()` from
`render_structure_comparison.py`):

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/render_pk_side_by_side.py \
  --manifest inputs.json --output comparisons_side_by_side.pdf
```

Ordinary pairs are drawn in slate gray, reference crossing pairs in dashed blue,
verified recovered crossing pairs in solid green, and unverified/extra crossing pairs
in dashed orange. Each panel label displays the model name, whole-structure F1, and
verified crossing pairs recovered. `--scores-json` (optionally paired with `--panel-json`)
is also supported for flat score tables.
