"""Compare frozen Broader checkpoints and Nucleo CASP17 rank-one predictions."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent
BROAD = BENCH / "weeks_rinalmo_v31_20261203"
TARGETS = {"R2304": "11EH", "R2306": "10ZU", "R2307": "10ZT"}
CANONICAL = {"AU", "UA", "CG", "GC", "GU", "UG"}
BASE_ATOMS = {
    "A": set("N9 C8 N7 C5 C6 N6 N1 C2 N3 C4".split()),
    "G": set("N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4".split()),
    "C": set("N1 C2 O2 N3 C4 N4 C5 C6".split()),
    "U": set("N1 C2 O2 N3 C4 O4 C5 C6".split()),
}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def annotate(path, sequence, chain, mapping):
    import gemmi
    from fr3d.classifiers.NA_pairwise_interactions import annotate_nt_nt_in_structure, load_structure

    actual = gemmi.read_structure(str(path))[0][chain]
    observed = set()
    for residue in actual:
        if residue.seqid.num not in mapping:
            continue
        position = mapping[residue.seqid.num]
        assert residue.name == sequence[position]
        atoms = {atom.name for atom in residue if atom.occ > 0}
        if BASE_ATOMS[residue.name] <= atoms:
            observed.add(position)
    structure, messages = load_structure(str(path))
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
    return observed, pairs


def prepare(screen_tools):
    import gemmi

    out = ROOT / "inputs"
    panel = []
    for target, pdb in TARGETS.items():
        sequence = (out / (target+".fa")).read_text().splitlines()[1].strip()
        assert set(sequence) <= set(BASE_ATOMS) and len(sequence) == 100
        ref = out / (pdb+".cif")
        model = out / (target+"_TS488_1.pdb")
        residues = [r for r in gemmi.read_structure(str(ref))[0]["A"] if r.name in BASE_ATOMS]
        # The deposited scaffold has a single jump in observed label numbering.
        # Both flanks must match the CASP RNA exactly in their pinned positions.
        breaks = [i for i in range(1, len(residues))
                  if residues[i].label_seq != residues[i-1].label_seq + 1]
        assert len(breaks) == 1
        left = breaks[0]
        gap = len(sequence) - len(residues)
        assert (left, gap) == (67, 4)
        positions = [*range(left), *range(left+gap, len(sequence))]
        ref_map = {r.seqid.num: i for r, i in zip(residues, positions, strict=True)}
        model_map = {i+1: i for i in range(len(sequence))}
        ref_obs, gold = annotate(ref, sequence, "A", ref_map)
        pred_obs, pred = annotate(model, sequence, "0", model_map)
        assert len(ref_obs & pred_obs) >= 90 and gold and pred
        panel.append(dict(id=target, pdb=pdb, sequence=sequence,
                          observed=sorted(ref_obs & pred_obs), reference=sorted(gold),
                          nucleo=sorted(pred), reference_sha256=sha(ref), nucleo_sha256=sha(model)))

    strict = BENCH / "george_v31_review_20261201/19_training_v3_1/data"
    paths = [BROAD / "v3_candidate/train.jsonl.gz", strict / "train.jsonl.gz",
             BENCH / "george_arm_a_dataset_20261125_v1/data/train.jsonl.gz",
             BENCH / "pseudoknot_retraining_20261103_v1/dataset.json",
             BENCH / "dataset_35374_plus_22_WITH_SHAPE.json"]
    # Matching the entire historical collection is conservative for exposure.
    protected = set()
    for path in paths:
        if path.suffix == ".gz":
            with gzip.open(path, "rt") as stream:
                protected.update(json.loads(line)["sequence"].upper().replace("T", "U") for line in stream)
        else:
            protected.update(row["sequence"].upper().replace("T", "U") for row in read(path))
    common = ModuleType("common")
    common.thread_cap = lambda: 8
    sys.modules["common"] = common
    sys.path.insert(0, str(screen_tools))
    from r2driver_qc import rule2

    queries = [r["sequence"] for r in panel]
    stats, hits = rule2(queries, sorted(protected), True, print, block_units=50000, tag="CASP17")
    assert stats["bad_witnesses"] == 0
    for i, row in enumerate(panel):
        q = row["sequence"]
        row["overlap"] = dict(exact=q in protected,
                              containment=any(min(len(q), len(s)) >= 30 and (q in s or s in q)
                                              for s in protected),
                              similarity=any(h["qi"]==i and h["status"]==1 for h in hits),
                              undecided=any(h["qi"]==i and h["status"]==2 for h in hits))
    write(ROOT / "panel.json", dict(rows=panel, overlap_references=len(protected), search=stats,
                                   exposure_files={str(p.relative_to(BENCH)):sha(p) for p in paths}))


def run():
    import numpy as np
    import torch

    for folder in (BENCH / "physics_bypass_comparison_20261023_v1",
                   BENCH / "physics_bypass_comparison_20261023_v1/src",
                   BENCH / "pseudoknot_decode_20261102_v1",
                   BROAD / "v3_run"):
        sys.path.insert(0, str(folder))
    import bypass
    import decode
    from pk_audit import metrics
    from pk_prune import prune_pairs
    from pk_rescue import rescue_pairs
    from pk_weight import window_probabilities
    import physics as native
    import rnet_pipeline as pipeline

    pipeline.R.BENCH = BENCH
    pipeline.CSRC = BENCH / "rinalmo professor 6way repair/source_evidence"
    pipeline.DSRC = BENCH / "professor unified dgrna rinalmo/dgrna/source_evidence"

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rnet = pipeline.module("casp_rnet", BENCH / "rnet_preflight_20261002_v1/rnet_common.py")
    rnet.base_identity()
    model, _ = rnet.load_model()
    panel = read(ROOT / "panel.json")["rows"]
    inputs = ROOT / "features"
    inputs.mkdir(exist_ok=True)
    native.C.RUN = inputs
    (inputs / "bpp").mkdir(exist_ok=True)
    for row in panel:
        seq = row["sequence"]
        profile = inputs / (row["id"]+".profile.npy")
        validity = inputs / (row["id"]+".valid.npy")
        np.save(profile, rnet.infer(model, [seq])[0])
        np.save(validity, np.ones(len(seq), dtype=np.uint8))
    del model
    torch.cuda.empty_cache()
    for row in panel:
        seq, key = row["sequence"], row["id"]
        profile = inputs / (key+".profile.npy")
        validity = inputs / (key+".valid.npy")
        native_row = dict(rna_id=key, split="casp17", sequence=seq, native_sequence=seq, length=len(seq), encoded_positions=[],
                          sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                          profile_path=str(profile), profile_sha256=sha(profile),
                          validity_path=str(validity), validity_sha256=sha(validity))
        native.generate(native_row)
        row["matrix"] = native.C.matrix_path(native_row)
        row["profile"] = profile
        row["validity"] = validity

    with torch.inference_mode():
        for family in ("RiNALMo", "DGRNA"):
            path = ROOT / "checkpoints" / family / "output_after_training/epoch_3.pt"
            assert sha(path) == read(path.with_name("summary.json"))["best_checkpoint_sha256"]
            saved = torch.load(path, map_location="cpu", weights_only=False)
            condition = saved["condition"]
            assert condition["family"] == family and condition["route"] == "output_after_training"
            predictor = pipeline.Predictor(family, True)
            adapters = predictor.build_heads(True, condition["encoding"])
            weights = {n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
            assert weights.keys() == saved["lora_state_dict"].keys()
            for name, parameter in weights.items():
                parameter.copy_(saved["lora_state_dict"][name])
            for module, key in zip(adapters, ["head_state_dict", "early_state_dict", "late_state_dict"], strict=True):
                module.load_state_dict(saved[key], strict=True)
                module.eval()
            for row in panel:
                seq = row["sequence"]
                prior = np.load(row["matrix"])
                signal, valid = pipeline.encode_signal(np.load(row["profile"])[:, 0], np.load(row["validity"]),
                                                       condition["encoding"])
                physical = torch.as_tensor(prior, device="cuda", dtype=torch.float32)
                neural = predictor.forward(seq, signal, valid, physical, *adapters)
                logits = [((0,len(seq)), neural, physical)]
                matrices = [window_probabilities(bypass, logits, prior, np.ones_like(prior, dtype=np.uint8), w)
                            for w in (1., .25)]
                observed = set(row["observed"])
                allowed = np.array([[i in observed and j in observed and seq[i]+seq[j] in CANONICAL
                                     for j in range(len(seq))] for i in range(len(seq))])
                full, weak = [np.where(allowed, p, 0.) for p in matrices]
                greedy = decode.decode(full, method="greedy")
                row[family] = sorted(greedy)
                row[family+" prune + rescue"] = sorted(rescue_pairs(
                    prune_pairs(greedy, full, .90), decode.decode(weak, method="greedy"), 3))
            del predictor, adapters, weights
            torch.cuda.empty_cache()
            print(family, "completed", len(panel), "targets", flush=True)

    names = ("nucleo", "RiNALMo", "DGRNA", "RiNALMo prune + rescue", "DGRNA prune + rescue")
    result = []
    for row in panel:
        allowed = set(row["observed"])
        gold = {tuple(p) for p in row["reference"] if set(p) <= allowed}
        ge = decode.crossing_events(gold)
        for name in names:
            pred = {tuple(p) for p in row[name] if set(p) <= allowed}
            f1, verified, _, recovered, predicted_pk, gold_pk = metrics(pred, gold, ge, decode.crossing_events)
            result.append(dict(target=row["id"], model=name, base_pair_f1=f1, verified_pk_f1=verified,
                               verified_pk_pairs=recovered, predicted_pk_pairs=predicted_pk,
                               reference_pk_pairs=gold_pk, gold_pair_count=len(gold),
                               predicted_pair_count=len(pred), observed_positions=len(allowed),
                               overlap=row["overlap"], pairs=sorted(pred)))
    write(ROOT / "scores.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--screen-tools", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.screen_tools is None:
            parser.error("prepare requires --screen-tools")
        prepare(args.screen_tools)
    else:
        run()
