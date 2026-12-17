"""Produce a matched comparison from scored records."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def summarize(rows):
    by_model = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    result = []
    for model, values in by_model.items():
        positive = [r for r in values if r["reference_pk_pairs"]]
        negative = [r for r in values if not r["reference_pk_pairs"]]
        f1 = mean(r["structure_f1"] for r in values)
        pk = f'{mean(r["verified_pk_f1"] for r in positive):.3f}' if positive else "—"
        recovered = f'{sum(r["recovered_pk_pairs"] for r in positive)}/{sum(r["reference_pk_pairs"] for r in positive)}' if positive else "—"
        false_calls = f'{sum(r["predicted_pk_pairs"] > 0 for r in negative)}/{len(negative)}' if negative else "—"
        result.append(f"| {model} | {len(values)} | {f1:.3f} | {pk} | {recovered} | {false_calls} |")
    return [
        "| Method and input | RNAs | Base-pair F1 | Verified pseudoknot F1 | Verified pairs recovered | False calls |",
        "|---|---:|---:|---:|---:|---:|",
        *result,
    ]


def main():
    data = json.loads((ROOT / "scores.json").read_text())
    rows = data["rows"]
    targets = {r["target"] for r in rows}
    lines = [
        "# Nucleo and Spyder-Fold on the Weeks Lab panel",
        "",
        f"ODYSSEUS produced matched scores for {len(targets)} of 21 nonviral RNAs.",
        "",
        *summarize(rows),
        "",
    ]
    if data["missing"]:
        lines += ["Targets without comparable Nucleo predictions", "",
                  *[f"- {target}" for target in data["missing"]], ""]
    if any(r["length"] > 600 for r in rows):
        for label,predicate in (("Up to 600 nt", lambda n:n<=600),("Above 600 nt",lambda n:n>600)):
            selected = [r for r in rows if predicate(r["length"])]
            if selected:
                lines += [f"## {label}", "", *summarize(selected), ""]
    lines += [
        "Nucleo used its public post-CASP checkpoint, one seed, five diffusion samples, and the top structure by mean pLDDT. The prediction command received sequence only. The saved measured-SHAPE methods used experimental profiles. The RNet methods predicted their profiles from sequence. The earlier sequence-only checkpoints also appear as historical controls.",
        "",
        "FR3D called canonical cis Watson–Crick and GU pairs from the Nucleo coordinates. All methods used the same observed positions, minimum pair separation of four, and canonical-pair filter. Verified pseudoknot F1 requires the exact crossing partner and averages over positive RNAs. False calls count negative RNAs with at least one predicted crossing.",
        "",
        "Weeks is a previously inspected panel. Nucleo checkpoint exposure to these RNAs was not audited. This is a secondary-structure comparison on the same RNA sequences.",
        "",
        "[Per-target scores and predictions](scores.json) · [Nucleo release](https://github.com/RNA-Structure-AI-HHMI/nucleo) · [Documented conditioning inputs](https://github.com/RNA-Structure-AI-HHMI/nucleo/blob/main/docs/conditioning.md)",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
