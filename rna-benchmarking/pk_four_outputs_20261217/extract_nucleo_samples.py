"""Extract base pairs from all 5 Nucleo diffusion samples for the 17 short Weeks RNAs."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
NUCLEO_DIR = BENCH / "nucleo_weeks_20261215"
WEEKS_JSON = BENCH / "four_method_input_comparison_20261006_v1/panels/weeks.json"
CANONICAL = {"AU", "UA", "CG", "GC", "GU", "UG"}
BASE_ATOMS = {
    "A": set("N9 C8 N7 C5 C6 N6 N1 C2 N3 C4".split()),
    "G": set("N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4".split()),
    "C": set("N1 C2 O2 N3 C4 N4 C5 C6".split()),
    "U": set("N1 C2 O2 N3 C4 O4 C5 C6".split()),
}


def annotate_cif(cif_path, sequence):
    import gemmi
    from fr3d.classifiers.NA_pairwise_interactions import annotate_nt_nt_in_structure, load_structure

    model = gemmi.read_structure(str(cif_path))[0]
    chains = [(c.name, [r for r in c if r.name in BASE_ATOMS]) for c in model]
    chains = [(name, residues) for name, residues in chains if residues]
    assert len(chains) == 1
    chain, residues = chains[0]
    assert "".join(r.name for r in residues) == sequence
    mapping = {r.seqid.num: i for i, r in enumerate(residues)}
    assert len(mapping) == len(sequence)

    actual = model[chain]
    observed = set()
    for residue in actual:
        if residue.seqid.num not in mapping:
            continue
        pos = mapping[residue.seqid.num]
        atoms = {atom.name for atom in residue if atom.occ > 0}
        if BASE_ATOMS[residue.name] <= atoms:
            observed.add(pos)

    structure, messages = load_structure(str(cif_path))
    if structure is None:
        raise ValueError(messages)
    interactions, *_ = annotate_nt_nt_in_structure(structure, {"basepair": ["cWW"]})
    pairs = set()
    for left, right, _ in interactions.get("cWW", []):
        a, b = left.split("|"), right.split("|")
        if a[1:3] != ["1", chain] or b[1:3] != ["1", chain]:
            continue
        i, j = sorted((mapping[int(a[4])], mapping[int(b[4])]))
        if i in observed and j in observed and j - i >= 4 and sequence[i] + sequence[j] in CANONICAL:
            pairs.add((i, j))
    return sorted(observed), sorted(pairs)


def main():
    source = json.loads(WEEKS_JSON.read_text())
    rows = sorted(
        (r for r in source if "virus" not in r["id"].lower() and r["length"] <= 600),
        key=lambda r: (r["length"], r["id"]),
    )
    assert len(rows) == 17

    runs = [NUCLEO_DIR / "smoke", NUCLEO_DIR / "short"]
    records = []
    for row in rows:
        name, seq = row["id"], row["sequence"]
        pred_dir = None
        for run in runs:
            cand = run / name / "seed_101/predictions"
            if cand.is_dir():
                pred_dir = cand
                break
        assert pred_dir is not None, f"Missing Nucleo predictions for {name}"
        summaries = sorted(pred_dir.glob("*_summary_confidence_sample_*.json"))
        assert len(summaries) == 5, f"Expected 5 samples for {name}, got {len(summaries)}"

        samples = []
        for summary_path in summaries:
            sample_idx = int(summary_path.stem.split("_")[-1])
            cif_path = summary_path.with_name(
                summary_path.stem.replace("_summary_confidence_sample_", "_sample_") + ".cif"
            )
            plddt = float(json.loads(summary_path.read_text())["plddt"])
            obs, pairs = annotate_cif(cif_path, seq)
            assert len(obs) >= 0.90 * len(seq)
            samples.append(
                dict(
                    sample_idx=sample_idx,
                    plddt=plddt,
                    cif=str(cif_path.relative_to(BENCH)),
                    observed=obs,
                    pairs=pairs,
                )
            )
        samples.sort(key=lambda s: -s["plddt"])
        records.append(
            dict(
                id=name,
                length=len(seq),
                sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                samples_ranked_by_plddt=samples,
            )
        )
        print(f"{name:32s} len={len(seq):3d} top_plddt={samples[0]['plddt']:.2f} pair_counts={[len(s['pairs']) for s in samples]}")

    out_path = ROOT / "nucleo_weeks17_samples.json"
    out_path.write_text(json.dumps({"rows": records}, indent=2) + "\n")
    print(f"Saved {len(records)} Nucleo 5-sample targets -> {out_path}")


if __name__ == "__main__":
    main()
