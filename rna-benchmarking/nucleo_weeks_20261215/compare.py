"""Build inputs and score Nucleo and saved Spyder-Fold folds on Weeks Lab RNAs."""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
BASE = BENCH / "four_method_input_comparison_20261006_v1"
spec = importlib.util.spec_from_file_location("casp17_comparison", BENCH / "casp17_nonviral_20261215/compare.py")
casp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(casp)
annotate, CANONICAL, write = casp.annotate, casp.CANONICAL, casp.write


def panel():
    source = json.loads((BASE / "panels/weeks.json").read_text())
    rows = [r for r in source if "virus" not in r["id"].lower()]
    assert len(rows) == 21 and all(set(r["sequence"]) <= set("ACGU") for r in rows)
    return sorted(rows, key=lambda r: (r["length"], r["id"]))


def prepare():
    rows = panel()
    inputs = [{"name": r["id"], "sequences": [{"rnaSequence":
               {"sequence": r["sequence"], "count": 1}}]} for r in rows]
    short = [x for x,r in zip(inputs, rows, strict=True) if r["length"] <= 600]
    write(ROOT / "smoke.json", short[:1])
    write(ROOT / "short.json", short[1:])
    write(ROOT / "long.json", inputs[len(short):])


def extract(cif, sequence):
    import gemmi

    model = gemmi.read_structure(str(cif))[0]
    chains = [(c.name, [r for r in c if r.name in "ACGU"]) for c in model]
    chains = [(name, residues) for name,residues in chains if residues]
    assert len(chains) == 1
    chain, residues = chains[0]
    assert "".join(r.name for r in residues) == sequence
    mapping = {r.seqid.num: i for i,r in enumerate(residues)}
    assert len(mapping) == len(sequence)
    return annotate(cif, sequence, chain, mapping)


def rank_one(name, runs):
    for run in runs:
        manifest = run / name / "top_1_by_plddt/manifest.tsv"
        if manifest.exists():
            with manifest.open() as f:
                entries = list(csv.DictReader(f, delimiter="\t"))
            assert len(entries) == 1 and int(entries[0]["rank"]) == 1
            path = Path(entries[0]["cif"])
            if not path.is_absolute():
                path = manifest.parent / path
            assert path.exists(), path
            return path
        predictions = run / name / "seed_101/predictions"
        summaries = sorted(predictions.glob("*_summary_confidence_sample_*.json"))
        if len(summaries) != 5:
            continue
        candidates = []
        for summary in summaries:
            cif = summary.with_name(summary.stem.replace("_summary_confidence_sample_", "_sample_") + ".cif")
            try:
                confidence = json.loads(summary.read_text())["plddt"]
            except (json.JSONDecodeError, KeyError):
                break
            if not cif.is_file() or not math.isfinite(confidence):
                break
            candidates.append((confidence, cif))
        if len(candidates) == 5:
            return max(candidates, key=lambda item: item[0])[1]
    return None


def score(runs):
    sys.path.insert(0, str(BENCH / "pseudoknot_decode_20261102_v1"))
    from decode import crossing_events
    sys.path.insert(0, str(BENCH / "weeks_rinalmo_v31_20261203/v3_run"))
    from pk_audit import metrics

    historical = json.loads((BENCH / "professor_results_20261114_v1/per_rna_predictions.json").read_text())
    assert historical["pair_index_base"] == 0
    dgrna = {r["rna_id"]: r["predicted_pairs"] for r in historical["records"]
             if r["panel"] == "Weeks22_measured" and r["model"] == "DGRNA_fresh_output_after_training"}
    archive = BENCH / "weeks_rinalmo_v31_20261203/pk_prune_rescue_v1/per_rna_results.tar.gz"
    with tarfile.open(archive) as f:
        broader = {r["id"]:r for r in json.load(f.extractfile("transfer/00250.json"))
                   if r["panel"] == "Weeks21_measured"}
    rows = panel()
    broader_rnet_path = ROOT / "broader_rnet_predictions.json"
    broader_rnet = json.loads(broader_rnet_path.read_text()) if broader_rnet_path.exists() else {}
    results = []
    missing = []
    for row in rows:
        name, sequence = row["id"], row["sequence"]
        path = rank_one(name, runs)
        if path is None:
            missing.append(name)
            continue
        observed, nucleo = extract(path, sequence)
        assert len(observed) >= .90 * len(sequence)
        keep = lambda a,b: a in observed and b in observed and b-a >= 4 and sequence[a]+sequence[b] in CANONICAL
        gold = {tuple(p) for p in row["pairs"] if keep(*p)}
        assert gold
        assert {tuple(p) for p in broader[name]["reference_pairs"]} == {tuple(p) for p in row["pairs"]}
        ge = crossing_events(gold)
        models = {
            "Nucleo post-CASP · sequence": nucleo,
            "RiNALMo Broader · measured SHAPE": broader[name]["predictions"][0],
            "RiNALMo Broader + rescue · measured SHAPE": broader[name]["predictions"][1],
            "DGRNA Original + PK · measured SHAPE": dgrna[name],
        }
        key = hashlib.sha256(name.encode()).hexdigest()[:16]
        for family in ("RiNALMo", "DGRNA"):
            saved = json.loads((BASE / "results/weeks/sequence" / family / (key+".json")).read_text())
            assert saved["rna_id"] == name and saved["sequence_sha256"] == hashlib.sha256(sequence.encode()).hexdigest()
            models[family+" earlier · sequence"] = saved["predicted_pairs"]
            if family in broader_rnet:
                models[family+" Broader · RNet from sequence"] = broader_rnet[family][name]
        for model,pairs in models.items():
            pred = {tuple(pair) for pair in pairs if keep(*pair)}
            whole, pk, _, recovered, called, total = metrics(pred, gold, ge, crossing_events)
            results.append(dict(target=name, length=len(sequence), model=model, observed=len(observed),
                                structure_f1=whole, verified_pk_f1=pk, recovered_pk_pairs=recovered,
                                predicted_pk_pairs=called, reference_pk_pairs=total,
                                reference=sorted(gold), predicted=sorted(pred)))
    write(ROOT / "scores.json", {"rows":results, "missing":missing})
    print(f"Paired coverage {len(rows)-len(missing)}/{len(rows)}")
    if results:
        for model in dict.fromkeys(r["model"] for r in results):
            group = [r for r in results if r["model"] == model]
            pos = [r for r in group if r["reference_pk_pairs"]]
            neg = [r for r in group if not r["reference_pk_pairs"]]
            print(model, round(mean(r["structure_f1"] for r in group),4),
                  round(mean(r["verified_pk_f1"] for r in pos),4) if pos else None,
                  f'{sum(r["recovered_pk_pairs"] for r in pos)}/{sum(r["reference_pk_pairs"] for r in pos)}',
                  f'{sum(r["predicted_pk_pairs"] > 0 for r in neg)}/{len(neg)}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("runs", type=Path, nargs="*")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        score(args.runs)
