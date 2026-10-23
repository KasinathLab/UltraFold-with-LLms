# Original pages 3 and 4: binary versus continuous

Two pages, in original order:

1. SAM-I riboswitch (original full-report page 3).
2. Lysine riboswitch (original full-report page 4).

Each includes the published reference, DGRNA binary/continuous (top row), and
RiNALMo binary/continuous (bottom row). Every prediction uses measured Weeks
SHAPE, LoRA ON, physics ON, the saved dev-selected checkpoint, and the existing
0.5 threshold and nested decoder. No inference, retraining, checkpoint selection,
threshold fitting, or reference-derived SHAPE is performed.

Sources are conditions 03, 05, 09, and 11 in the existing RNet-trained experiment.
`input_manifest.json` records exact pairs, checkpoint hashes, probability hashes,
and original source records. `verification.json` records all eight checks.
`loop_contact_audit.json` records the scores and absence of the reference's
four SAM-I and six lysine loop-contact pairs in the final structures.

On SAM-I, both encodings give each family equal F1, but DGRNA has three different
false pair choices. RiNALMo has exactly identical pair lists there. On lysine,
binary scores higher for both families. All eight predictions omit these
loop-contact pairs.

Use the reusable renderer to reproduce the PDF:

```bash
rna-benchmarking/.venv/bin/python rna-benchmarking/render_structure_comparison.py \
  --manifest rna-benchmarking/weeks_pages3_4_encoding_comparison_20261007_v1/input_manifest.json \
  --output rna-benchmarking/weeks_pages3_4_encoding_comparison_20261007_v1/pages3_4_binary_vs_continuous.pdf \
  --svg-dir rna-benchmarking/weeks_pages3_4_encoding_comparison_20261007_v1/svg --overwrite
```
