"""Evaluate the locked configuration on T1/T2 and the measured Weeks panel."""
import hashlib
import importlib.util
import json
import os
from functools import partial
from pathlib import Path
import re
import sys

import numpy as np
import torch

from pk_audit import atomic, metrics, rows
from pk_select import summarize


def dgrna_runtime():
    path = (Path(os.environ["SPYDER_PRIOR_PROJECT"]) / "rna-benchmarking"
            / "professor unified dgrna rinalmo/dgrna/source_evidence/dgrna_backbone.py")
    spec = importlib.util.spec_from_file_location("_pk_runtime_shims", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._patch_runtime()
    import flash_attn
    import mamba_ssm
    assert mamba_ssm.__version__ == "2.3.2.post1"
    for name in ("qkvpacked", "kvpacked", "varlen_qkvpacked", "varlen", "varlen_kvpacked"):
        name = "flash_attn_" + name + "_func"
        setattr(flash_attn, name, partial(getattr(flash_attn, name), deterministic=True))
    flash_attn._spyder_deterministic_backward = True


@torch.inference_mode()
def main(family):
    if family == "DGRNA":
        dgrna_runtime()
    import train_broader as trial
    C, B, P = trial.C, trial.B, trial.P
    root = trial.RELEASE
    out = root / "analysis/pk_decoder_validation_v1"
    selection = C.read(out / "selection.json")
    assert C.read(out / "confirmation.json")["status"] == "PASS"
    gate = C.read(trial.HERE / "training_inputs.json")
    test = trial.STRICT / "19_training_v3_1/data/test.jsonl.gz"
    assert C.sha(test) == gate["labels_sha256"]["test"]
    provenance = C.read(out / "test_provenance_screen.json")
    assert provenance["labels_sha256"] == gate["labels_sha256"]["test"]
    excluded_ids = set(provenance["excluded"])
    virus = re.compile(r"virus|viral|viroid|phage|satellite rna|sars.?cov|hiv.?1|influenza|coronavirus|norovirus", re.I)
    caches = {"broader":root/"cache", "v31":trial.STRICT/"cache", "arm_a":trial.ARM_A/"cache"}
    test_inputs = []
    counts = {}
    for row in rows(test):
        bucket = row["test_set"]
        counts.setdefault(bucket,{})
        reasons = counts[bucket]
        reason = "viral_annotation" if row["id"] in excluded_ids else gate["excluded"]["test"].get(row["id"])
        if reason:
            reasons[reason] = reasons.get(reason,0)+1
            continue
        test_inputs.append(row)

    weeks = []
    comparators = {}
    if family == "RiNALMo":
        panel_path=C.BENCH/"four_method_input_comparison_20261006_v1/panels/weeks.json"
        panel=C.read(panel_path)
        weeks=[r for r in panel if not virus.search(r["id"])]
        assert len(panel)==22 and len(weeks)==21
        matched=C.read(out/"matched_weeks_comparators.json")
        assert matched["panel_sha256"]==C.sha(panel_path)
        for name, comparator in matched["comparators"].items():
            assert {r["id"] for r in comparator["rows"]}=={r["id"] for r in weeks}
            comparators[name]=comparator["metrics"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    predictor=P.Predictor(family,True)
    decoder=trial.fresh.DECODER
    results={}
    reference_physics={}
    for name in ("baseline","candidate"):
        config=selection[name]
        data_path=root/"runs/blanca/conditions"/family/config["route"]
        checkpoint=data_path/("epoch_%d.pt" % config["epoch"])
        sha=C.sha(checkpoint)
        if family=="RiNALMo":
            assert sha==config["checkpoint_sha"]
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert saved["condition"]["family"]==family and saved["condition"]["route"]==config["route"]
        encoding=saved["condition"]["encoding"]
        head,early,late=predictor.build_heads(True,encoding)
        weights={n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
        assert weights.keys()==saved["lora_state_dict"].keys()
        for key,param in weights.items():
            param.copy_(saved["lora_state_dict"][key])
        for module,key in ((head,"head_state_dict"),(early,"early_state_dict"),(late,"late_state_dict")):
            module.load_state_dict(saved[key],strict=True)
            module.eval()
        records=[]
        for row in test_inputs+weeks:
            in_test="test_set" in row
            rid=row["id"]
            bucket=row["test_set"] if in_test else "Weeks21_measured"
            sequence=row["sequence"]
            if in_test:
                source,expected=gate["entries"][rid]
                cache=caches[source]
                assert C.sha(cache/"inputs"/rid[4:6]/(rid+".npz"))==expected
                raw,valid,prior=trial.arm.load_example(row,cache)
                signal,valid=P.encode_signal(raw[:,0],valid,encoding)
                observed=np.array([x=="1" for x in row["score_mask"]])
            else:
                key=hashlib.sha256(rid.encode()).hexdigest()[:16]
                path=C.BENCH/"shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics"/(key+".npy")
                witness=C.read(C.OLD/"evaluation/weeks/RiNALMo_frozen_bypass"/(key+".json"))
                assert C.sha(path)==witness["physics_sha256"]
                prior=np.load(path)
                signal,valid=P.encode_signal(np.array([0. if x is None else x for x in row["reactivity"]],np.float32),
                                             np.asarray(row["validity"]),encoding)
                observed=np.ones(len(sequence),dtype=bool)
            gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
            if in_test:
                assert len(gold)==row["scored_pair_count"]
            p=B.predict_probabilities(predictor,head,early,late,sequence,signal,valid,prior,True,True)
            p[~observed,:]=0.
            p[:,~observed]=0.
            method=config["method"] if len(sequence)<=600 else "greedy"
            predicted=decoder.decode(p,method=method,threshold=config["threshold"])
            ge=decoder.crossing_events(gold)
            records.append(dict(id=rid,panel=bucket,length=len(sequence),reference_nonempty=bool(gold),
                                pairs=sorted(predicted),scores=[metrics(predicted,gold,ge,decoder.crossing_events)]))
            if not in_test and name=="baseline":
                direct=decoder.decode(prior,method="greedy")
                reference_physics[rid]=dict(pairs=sorted(direct),scores=[metrics(direct,gold,ge,decoder.crossing_events)])
        summaries={}
        for bucket in sorted({r["panel"] for r in records}):
            subset=[r for r in records if r["panel"]==bucket]
            paired=[r for r in subset if r["reference_nonempty"]]
            summaries[bucket]=dict(all=summarize(subset,0),paired=summarize(paired,0),
                                   correctly_empty=sum(not r["reference_nonempty"] and not r["pairs"] for r in subset))
        results[name]=dict(checkpoint_sha=sha,config=config,metrics=summaries,records=records)
        print(family,name,summaries,flush=True)
    atomic(out/("transfer_"+family+".json"),dict(status="PASS",exclusions=counts,results=results,
          directly_decoded_weeks_physics=summarize(list(reference_physics.values()),0) if reference_physics else None,
          matched_weeks_comparators=comparators,
          weeks_inspected=True, test_previously_inspected=True))


if __name__=="__main__":
    main(sys.argv[1])
