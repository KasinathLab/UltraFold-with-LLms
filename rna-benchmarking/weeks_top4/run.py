"""Compare the deployed greedy fold with three frozen-score alternatives."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
import tarfile

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
WEEKS = BENCH / "nucleo_weeks_20261215"
BROAD = BENCH / "weeks_rinalmo_v31_20261203"
for directory in (WEEKS, BENCH / "physics_bypass_comparison_20261023_v1/src",
                  BENCH / "pseudoknot_decode_20261102_v1", BROAD / "v3_run"):
    sys.path.insert(0, str(directory))
import bypass
from compare import panel, write
from decode import crossing_events, decode
from pk_audit import metrics
from pk_prune import prune_pairs
from pk_rescue import rescue_pairs
from pk_weight import window_probabilities
import rnet_pipeline as pipeline


def candidates(full, weak):
    first = decode(full, method="greedy")
    pool = {frozenset(first): "greedy"}
    for label, matrix in (("full physics", full), ("quarter physics", weak)):
        for threshold in (.35, .45, .50, .55, .65):
            pairs = decode(matrix, threshold=threshold, method="greedy")
            pool.setdefault(frozenset(pairs), f"{label}, threshold {threshold:g}")
    rescued = rescue_pairs(prune_pairs(first, full, .90), decode(weak, method="greedy"), 3)
    pool.setdefault(frozenset(rescued), "prune + rescue")
    if len(pool) < 4:
        rng = np.random.default_rng(42)
        edge = np.triu_indices(len(full), k=4)
        for matrix in (full, weak):
            for scale in (.04, .08, .12):
                values = matrix[edge]
                adjusted = np.clip(values + rng.normal(0, scale, len(values)), 0, 1)
                proposal = np.zeros_like(matrix)
                proposal[edge] = np.where(values >= .25, adjusted, 0)
                proposal += proposal.T
                pool.setdefault(frozenset(decode(proposal, method="greedy")), f"score perturbation {scale:g}")
                if len(pool) >= 4:
                    break
            if len(pool) >= 4:
                break
    for fold in list(pool):
        if len(pool) >= 4:
            break
        for pair in sorted(fold, key=lambda p: (full[p], p)):
            pool.setdefault(fold - {pair}, "single-pair deletion fallback")
            if len(pool) >= 4:
                break

    def objective(pairs):
        return sum(float(full[i,j]) - .5 for i,j in sorted(pairs))

    others = sorted((fold for fold in pool if fold != first),
                    key=lambda fold: (-objective(fold), sorted(fold)))
    result = [frozenset(first), *others[:3]]
    assert len(result) == len(set(result)) == 4
    return [(fold, pool[fold], objective(fold)) for fold in result]


def summarize(records, index):
    selected = [r["folds"][r[index]-1]["metrics"] for r in records]
    positives = [s for s in selected if s[1] is not None]
    negatives = [s for s in selected if s[1] is None]
    return dict(structure_f1=mean(s[0] for s in selected),
                pk_f1=mean(s[1] for s in positives),
                recovered=sum(s[3] for s in positives),
                reference=sum(s[5] for s in positives),
                false_calls=sum(s[4]>0 for s in negatives), negatives=len(negatives))


@torch.inference_mode()
def main():
    pipeline.R.BENCH = BENCH
    pipeline.CSRC = BENCH / "rinalmo professor 6way repair/source_evidence"
    checkpoint = BENCH / "casp17_nonviral_20261215/checkpoints/RiNALMo/output_after_training/epoch_3.pt"
    digest = hashlib.file_digest(checkpoint.open("rb"), "sha256").hexdigest()
    assert digest == json.loads(checkpoint.with_name("summary.json").read_text())["best_checkpoint_sha256"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cond = saved["condition"]
    assert cond["family"] == "RiNALMo" and cond["encoding"] == "continuous"
    predictor = pipeline.Predictor("RiNALMo", True)
    adapters = predictor.build_heads(True, cond["encoding"])
    weights = {n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
    assert weights.keys() == saved["lora_state_dict"].keys()
    for name,value in weights.items():
        value.copy_(saved["lora_state_dict"][name])
    for module,key in zip(adapters, ("head_state_dict","early_state_dict","late_state_dict"), strict=True):
        module.load_state_dict(saved[key], strict=True)
        module.eval()

    with tarfile.open(BROAD / "pk_prune_rescue_v1/per_rna_results.tar.gz") as archive:
        known = {r["id"]:r for r in json.load(archive.extractfile("transfer/00250.json"))
                 if r["panel"] == "Weeks21_measured"}
    records = []
    for row in panel():
        seq, name = row["sequence"], row["id"]
        key = hashlib.sha256(name.encode()).hexdigest()[:16]
        prior = np.load(BENCH / f"shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics/{key}.npy")
        signal, valid = pipeline.encode_signal(
            np.array([0. if x is None else x for x in row["reactivity"]], np.float32),
            np.asarray(row["validity"]), cond["encoding"])
        coverage = np.zeros(prior.shape, dtype=np.uint8)
        logits = []
        for start, end in bypass.windows(len(seq)):
            phys = torch.as_tensor(prior[start:end,start:end], device="cuda",dtype=torch.float32)
            head = predictor.forward(seq[start:end],signal[start:end],valid[start:end],phys,*adapters)
            logits.append(((start,end),head,phys))
            coverage[start:end,start:end] += 1
        full, weak = [window_probabilities(bypass,logits,prior,coverage,w) for w in (1.,.25)]
        gold = {tuple(p) for p in row["pairs"]}
        events = crossing_events(gold)
        folds = [dict(rank=i, source=src, score=score, pairs=sorted(pairs),
                      metrics=metrics(pairs,gold,events,crossing_events))
                 for i,(pairs,src,score) in enumerate(candidates(full,weak),1)]
        saved_first = [tuple(p) for p in known[name]["predictions"][0]]
        best = max(folds,key=lambda f:f["metrics"][0])
        pk = max(folds,key=lambda f:f["metrics"][1] or 0)
        records.append(dict(id=name, length=len(seq), folds=folds, top1=1, best_structure=best["rank"],
                            best_pk=pk["rank"], matches_saved_top1=folds[0]["pairs"]==saved_first))
        print(name, "top1", round(folds[0]["metrics"][0],3), "best", round(best["metrics"][0],3), flush=True)
    assert len(records)==21
    summary = {k:summarize(records,k) for k in ("top1","best_structure","best_pk")}
    negatives = [r for r in records if r["folds"][0]["metrics"][1] is None]
    summary["false_calls_any_of_four"] = sum(any(f["metrics"][4] for f in r["folds"]) for r in negatives)
    write(OUT / "results.json", dict(checkpoint_sha256=digest, summary=summary, records=records))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
