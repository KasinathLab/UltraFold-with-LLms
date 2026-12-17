"""Frozen RiNALMo output-physics weight sweep with paired split-group evaluation."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shlex
import subprocess

from pk_audit import atomic, group_half, metrics, rows
from pk_select import load, summarize

GRID = (0., .25, .50, .75, .90, 1.)
ANALYSIS = "analysis/pk_physics_weight_v1"
ROUTE = "output_after_training"
SBATCH = ["sbatch", "--parsable", "-A", "blanca-biokem", "-p", "blanca-biokem", "--qos=blanca-biokem"]


def window_probabilities(B, logits, prior, coverage, weight):
    import numpy as np
    import torch

    total = np.zeros(prior.shape, dtype=np.float32)
    for (start, stop), head, physics in logits:
        if weight == 1.:
            output = B.fuse_logits(head, physics, True)
        elif weight == 0.:
            output = head
        else:
            p = physics.float().clamp(B.EPS, 1 - B.EPS)
            output = head.float() + weight * (torch.log(p) - torch.log1p(-p))
        total[start:stop, start:stop] += torch.sigmoid(output).float().cpu().numpy()
    result = prior.astype(np.float32).copy()
    np.divide(total, coverage, out=result, where=coverage > 0)
    return result


def inference(args, *, analysis=ANALYSIS, configs=GRID, rescue=None, prune=None, checkpoint_override=None, experiment=None, family="RiNALMo"):
    import numpy as np
    import torch
    if family=="DGRNA":
        from pk_transfer import dgrna_runtime
        dgrna_runtime()
    import train_broader as trial

    C, B, P = trial.C, trial.B, trial.P
    root = trial.RELEASE
    out = root / analysis
    gate_path = trial.HERE / "training_inputs.json"
    gate = C.read(gate_path)
    assert gate["status"] == "PASS"
    caches = {"arm_a": trial.ARM_A/"cache", "v31": trial.STRICT/"cache", "broader": root/"cache"}
    assert all(C.sha(path/"engine.json")==gate["feature_engine_sha256"] for path in caches.values())
    source = root/"runs/blanca/conditions"/family/ROUTE
    ckpt = checkpoint_override if checkpoint_override else source/"epoch_3.pt"
    digest = C.sha(ckpt)
    summary = C.read(source/"summary.json")
    assert summary["status"] == "COMPLETE" and summary["best_epoch"] == 3
    if checkpoint_override is None:
        assert digest == summary["best_checkpoint_sha256"]
    saved = torch.load(ckpt, map_location="cpu", weights_only=False)
    condition=saved["condition"]
    assert condition["family"]==family and condition["route"]==ROUTE
    assert condition["head_physics"] and condition["prediction_direct_physics"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    predictor=P.Predictor(family, True)
    predictor.backbone.eval()
    head,early,late=predictor.build_heads(True,condition["encoding"])
    weights={n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
    assert weights.keys()==saved["lora_state_dict"].keys()
    with torch.no_grad():
        for key,param in weights.items():
            param.copy_(saved["lora_state_dict"][key])
    for module,key in ((head,"head_state_dict"),(early,"early_state_dict"),(late,"late_state_dict")):
        module.load_state_dict(saved[key],strict=True)
        module.eval()

    val=root/"validation.jsonl.gz"
    assert C.sha(val)==gate["labels_sha256"]["validation"]
    exclusions={}
    old={}
    extra={}
    selected_configs=list(configs)
    if checkpoint_override:
        assert args.mode=="transfer" and saved["physics_manifest_sha256"]==C.sha(gate_path)
        assert C.read(out/"confirmation.json")["status"]=="PASS"
        assert C.read(out/"selection.json")["candidate"]["checkpoint_sha"]==digest
    elif args.mode=="confirmation" or args.mode=="transfer":
        lock=C.read(out/"selection.json")
        assert lock["status"]=="LOCKED" and lock["checkpoint_sha"]==digest
        assert lock["gate_sha"]==C.sha(gate_path) and lock["split_sha"]==C.sha(val)
        if experiment:
            selected_configs=[configs[0],configs[1],lock["candidate"]["config"]]
        else:
            selected_configs=[configs[0],lock["candidate"]["config"]] if rescue else [1.,lock["candidate"]["weight"]]
        if args.mode=="transfer":
            assert C.read(out/"confirmation.json")["status"]=="PASS"
    if args.mode=="transfer":
        prior_audit=root/"analysis/pk_decoder_validation_v1"
        test=trial.STRICT/"19_training_v3_1/data/test.jsonl.gz"
        assert C.sha(test)==gate["labels_sha256"]["test"]
        provenance=C.read(prior_audit/"test_provenance_screen.json")
        assert provenance["labels_sha256"]==C.sha(test)
        excluded=set(provenance["excluded"])
        selected=[]
        for row in rows(test):
            reason="viral_annotation" if row["id"] in excluded else gate["excluded"]["test"].get(row["id"])
            if reason:
                group=exclusions.setdefault(row["test_set"],Counter())
                group[reason]+=1
            else:
                selected.append(row)
        panel=C.BENCH/"four_method_input_comparison_20261006_v1/panels/weeks.json"
        matched=C.read(prior_audit/"matched_weeks_comparators.json")
        assert matched["panel_sha256"]==C.sha(panel)
        weeks=[r for r in C.read(panel) if "virus" not in r["id"].lower()]
        assert len(weeks)==21
        assert all({r["id"] for r in x["rows"]}=={r["id"] for r in weeks}
                   for x in matched["comparators"].values())
        extra=dict(weeks_comparators={k:v["metrics"] for k,v in matched["comparators"].items()},
                   provenance_sha=C.sha(prior_audit/"test_provenance_screen.json"),weeks_sha=C.sha(panel))
        selected.extend(weeks)
    else:
        panel=list(rows(val))
        assert Counter((group_half(r["split_group"]),r["has_pk"]) for r in panel)=={
            (0,False):2907,(0,True):217,(1,False):2601,(1,True):217}
        saved_val=source/"epoch_3_dev.json"
        old={r["id"]:r["predicted_pairs"] for r in C.read(saved_val)["records"]}
        extra["saved_val_sha"]=C.sha(saved_val)
        half=int(args.mode=="confirmation")
        selected=[r for r in panel if group_half(r["split_group"])==half]
        if args.mode=="smoke":
            selected=[min((r for r in selected if cond(r)),key=lambda r:r["id"])
                      for cond in (lambda r:r["length"]<300,lambda r:r["length"]>1022)]

    directory=out/args.mode
    directory.mkdir(parents=True,exist_ok=True)
    run_lock=(directory/"process.lock").open("a")
    fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=dict(checkpoint_sha=digest,gate_sha=C.sha(gate_path),split_sha=C.sha(val),
                  code_sha=C.sha(Path(__file__)),fusion_sha=C.sha(Path(B.__file__)),
                  configs=selected_configs,ids=[r["id"] for r in selected],exclusions=exclusions,**extra)
    if rescue:
        import inspect
        manifest["rescue_sha"]=C.sha(Path(inspect.getfile(rescue)))
        if prune:
            manifest["prune_sha"]=C.sha(Path(inspect.getfile(prune)))
    if experiment:
        import inspect
        manifest["experiment_sha"]=C.sha(Path(inspect.getfile(experiment)))
    lockfile=directory/"manifest.json"
    if lockfile.exists():
        assert C.read(lockfile)==manifest
    else:
        atomic(lockfile,manifest)
    decode=trial.fresh.DECODER

    def predict(row):
        rid,sequence=row["id"],row["sequence"]
        weeks="reactivity" in row and args.mode=="transfer"
        if weeks:
            key=hashlib.sha256(rid.encode()).hexdigest()[:16]
            path=C.BENCH/"shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics"/(key+".npy")
            witness=C.read(C.OLD/"evaluation/weeks/RiNALMo_frozen_bypass"/(key+".json"))
            assert C.sha(path)==witness["physics_sha256"]
            prior=np.load(path)
            raw=np.array([0. if x is None else x for x in row["reactivity"]],np.float32)
            signal,valid=P.encode_signal(raw,np.asarray(row["validity"]),condition["encoding"])
        else:
            cache,expected=gate["entries"][rid]
            assert C.sha(caches[cache]/"inputs"/rid[4:6]/(rid+".npz")) == expected
            raw,valid,prior=trial.arm.load_example(row,caches[cache])
            signal,valid=P.encode_signal(raw[:,0],valid,condition["encoding"])
        observed=np.array([x=="1" for x in row.get("score_mask",row.get("label_mask","1"*len(sequence)))])
        gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
        if "scored_pair_count" in row:
            assert len(gold)==row["scored_pair_count"]
        ge=decode.crossing_events(gold)
        participants={p for event in ge for p in event}
        logits=[]
        coverage=np.zeros(prior.shape,dtype=np.uint8)
        for start,stop in B.windows(len(sequence)):
            physics=torch.as_tensor(prior[start:stop,start:stop],device="cuda",dtype=torch.float32)
            neural=predictor.forward(sequence[start:stop],signal[start:stop],valid[start:stop],physics,head,early,late)
            logits.append(((start,stop),neural,physics))
            coverage[start:stop,start:stop]+=1

        def probability(weight, mask=True):
            result=window_probabilities(B,logits,prior,coverage,weight)
            if args.mode=="smoke":
                assert np.isfinite(result).all() and np.array_equal(result,result.T)
                assert np.array_equal(result[coverage==0],prior[coverage==0])
            if mask:
                result[~observed,:]=0.
                result[:,~observed]=0.
            return result

        baseline=probability(1.)
        base_pairs=decode.decode(baseline,method="greedy")
        if old:
            assert sorted(base_pairs)==sorted(map(tuple,old[rid])), rid
        head_only=probability(0.)
        base_verified={p for event in decode.crossing_events(base_pairs)&ge for p in event}
        flagged=sorted((i,j) for i,j in participants-base_verified if head_only[i,j]>=.5>baseline[i,j])
        if args.mode=="smoke":
            class Replay:
                def __init__(self):
                    self.index=0
                def forward(self,*_):
                    value=logits[self.index][1]
                    self.index+=1
                    return value
            original=B.predict_probabilities(Replay(),head,early,late,sequence,signal,valid,prior,True,True)
            head_ref=B.predict_probabilities(Replay(),head,early,late,sequence,signal,valid,prior,True,False)
            assert np.array_equal(probability(1.,False),original)
            assert np.array_equal(probability(0.,False)[coverage>0],head_ref[coverage>0])
            assert decode.decode(baseline,method="greedy")==base_pairs

        result=dict(id=rid,group=row.get("split_group",rid),tier=row.get("tier",
                    "S" if len(sequence)<=300 else "M" if len(sequence)<=600 else "L" if len(sequence)<=1000 else "XL"),
                    panel="Weeks21_measured" if weeks else row.get("test_set",args.mode),pk=bool(ge),
                    reference_nonempty=bool(gold),scores=[],
                    flags=[dict(pair=p,head=float(head_only[p]),baseline=float(baseline[p]),covered=bool(coverage[p]))
                           for p in flagged],outcomes=[])
        if args.mode!="calibration":
            result["predictions"]=[]
            result["reference_pairs"]=sorted(gold)
        if rescue:
            result["added_pairs"]=[]
        if prune:
            result["removed_pairs"]=[]
        probability_cache={0.:head_only,1.:baseline}
        pair_cache={1.:base_pairs}
        for config in selected_configs:
            if experiment:
                matrix,pairs=experiment(config, B, logits, prior, coverage, observed, probability, base_pairs, decode)
                assert len({p for pair in pairs for p in pair})==2*len(pairs)
                assert all(observed[i] and observed[j] and j-i>=4 for i,j in pairs)
                result["scores"].append(metrics(pairs,gold,ge,decode.crossing_events))
                recovered={p for event in decode.crossing_events(pairs)&ge for p in event}
                result["outcomes"].append([[float(matrix[p]),p in pairs,p in recovered] for p in flagged])
                if args.mode!="calibration":
                    result["predictions"].append(sorted(pairs))
                continue
            weight=config[0] if rescue else config
            if weight not in probability_cache:
                probability_cache[weight]=probability(weight)
            matrix=probability_cache[weight]
            if weight not in pair_cache:
                pair_cache[weight]=decode.decode(matrix,method="greedy")
            proposed=pair_cache[weight]
            anchors=prune(base_pairs,baseline,config[2]) if prune else base_pairs
            pairs=rescue(anchors,proposed,config[1]) if rescue else proposed
            if rescue:
                assert anchors <= pairs
                assert len({p for pair in pairs for p in pair})==2*len(pairs)
                result["added_pairs"].append(sorted(pairs-base_pairs))
            if prune:
                result["removed_pairs"].append(sorted(base_pairs-pairs))
            assert all(observed[i] and observed[j] and j-i>=4 for i,j in pairs)
            result["scores"].append(metrics(pairs,gold,ge,decode.crossing_events))
            recovered={p for event in decode.crossing_events(pairs)&ge for p in event}
            result["outcomes"].append([[float(matrix[p]),p in pairs,p in recovered] for p in flagged])
            if args.mode!="calibration":
                result["predictions"].append(sorted(pairs))
        return result

    with torch.inference_mode():
        if args.mode=="smoke":
            physics=torch.tensor([[0.,1.],[1.,0.]],device="cuda")
            fake=[((0,2),torch.zeros_like(physics),physics)]
            for weight in GRID:
                actual=window_probabilities(B,fake,physics.cpu().numpy(),np.ones((2,2),np.uint8),weight)
                assert np.isfinite(actual).all() and np.array_equal(actual,actual.T)
                assert (actual>=0).all() and (actual<=1).all()
                if weight==0:
                    assert (actual==.5).all()
        for offset in range(0,len(selected),50):
            batch=selected[offset:offset+50]
            path=directory/("%05d.json" % offset)
            if path.exists():
                assert [r["id"] for r in C.read(path)]==[r["id"] for r in batch]
            else:
                atomic(path,[predict(row) for row in batch])
            print(args.mode,offset+len(batch),len(selected),flush=True)
    atomic(directory/"complete.json",dict(rows=len(selected),checkpoint_sha=digest))


def eligible(candidate,baseline):
    return (candidate["whole"] >= baseline["whole"]-.01-1e-12 and
            candidate["verified"] > baseline["verified"] and
            candidate["false_pk_rate"] <= baseline["false_pk_rate"])


def flagged_counts(records,index):
    outcomes=[row for r in records for row in r["outcomes"][index]]
    return dict(total=len(outcomes),above_threshold=sum(row[0]>=.5 for row in outcomes),
                decoded=sum(row[1] for row in outcomes),verified=sum(row[2] for row in outcomes))


def intervals(records,old,new):
    # Resample whole split groups and preserve paired results for each RNA.
    groups=defaultdict(lambda:[0.,0,0.,0,0.,0])
    for r in records:
        a,b=r["scores"][old],r["scores"][new]
        g=groups[r["group"]]
        g[0]+=b[0]-a[0]
        g[1]+=1
        if r["pk"]:
            g[2]+=b[1]-a[1]
            g[3]+=1
        else:
            g[4]+=int(b[4]>0)-int(a[4]>0)
            g[5]+=1
    group_stats=list(groups.values())
    rng=random.Random(20261205)
    draws=[[],[],[]]
    for _ in range(2000):
        sample=rng.choices(group_stats,k=len(group_stats))
        for i,series in enumerate(draws):
            count=sum(x[2*i+1] for x in sample)
            if count:
                series.append(sum(x[2*i] for x in sample)/count)
    return {key:([sorted(series)[int((len(series)-1)*q)] for q in (.025,.975)] if series else None)
            for key,series in zip(("whole_delta","verified_delta","false_call_delta"),draws)}


def submit(root,inference_mode,summary_mode, *, analysis=ANALYSIS, program="pk_weight"):
    out=root/analysis
    record=out/(inference_mode+"_jobs.json")
    if record.exists():
        return
    gpu=subprocess.check_output(SBATCH+["-J",program+"-"+inference_mode,"-o",
        str(out/(inference_mode+"-%j.log")),str(root/"jobs/pk_weight.slurm"),str(root),inference_mode,program],
        universal_newlines=True).strip()
    command=" ".join(map(shlex.quote,("/usr/bin/python3",str(root/"jobs"/(program+".py")),summary_mode,str(root),"--dispatch")))
    shell="bash -lc "+shlex.quote("module load slurm/blanca && "+command)
    cpu=subprocess.check_output(SBATCH+["-N1","-n1","-c1","--mem=4G","-t","00:20:00",
        "-J",program+"-"+summary_mode,"--dependency=afterok:"+gpu,"-o",str(out/(summary_mode+"-%j.log")),
        "--wrap="+shell],universal_newlines=True).strip()
    atomic(record,dict(inference=gpu,summary=cpu))


def write_report(out,selection,confirmation=None,transfer=None):
    base=selection["baseline"]
    candidate=selection["candidate"]
    lines=["# Frozen RiNALMo output physics weight","",
           "Greedy decoding at 0.50. All weights use the same epoch-3 checkpoint and inputs.","",
           "| Weight | Structure F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|"]
    for item in selection["sweep"]:
        lines.append("| {:.2f} | {:.4f} | {:.4f} | {:.2%} |".format(
            item["weight"],item["whole"],item["verified"],item["false_pk_rate"]))
    lines.extend(["","Calibration used 3,124 RNAs, including 217 with reference pseudoknots. "
        "False calls count reference-negative RNAs with any predicted crossing."])
    if candidate is None:
        lines.extend(["","**Retain λ = 1.00.** No weight improved verified pseudoknot F1 while meeting both guardrails."])
    else:
        lines.extend(["","Locked λ = {:.2f} on calibration.".format(candidate["weight"])])
    flags=base["flagged"]
    lines.extend(["","## Crossing-pair diagnostics","",
        "{} calibration pair instances scored at least 0.50 in the head and below 0.50 after full fusion."
        .format(flags["total"]),"",
        "| Weight | Cleared 0.50 | Decoded | Verified partner |","|---|---:|---:|---:|"])
    for row in selection["sweep"]:
        f=row["flagged"]
        lines.append("| {:.2f} | {} | {} | {} |".format(row["weight"],f["above_threshold"],f["decoded"],f["verified"]))
    if confirmation:
        lines.extend(["","## Confirmation","",
                      "**{}** on 2,818 RNAs, including 217 with reference pseudoknots."
                      .format("Passed point-estimate criteria" if confirmation["status"]=="PASS" else "Retain λ = 1.00"),"",
                      "| Weight | Structure F1 | Verified pseudoknot F1 | False calls |",
                      "|---|---:|---:|---:|"])
        for row in (confirmation["baseline"],confirmation["candidate"]):
            lines.append("| {:.2f} | {:.4f} | {:.4f} | {:.2%} |".format(
                row["weight"],row["whole"],row["verified"],row["false_pk_rate"]))
        ci=confirmation["intervals"]["verified_delta"]
        lines.extend(["","Verified pseudoknot F1 delta, paired 95% interval [{:+.4f}, {:+.4f}]."
                      .format(*ci)])
        if ci[0]<=0<=ci[1]:
            lines.append("The interval includes zero, so the result remains exploratory.")
    if transfer:
        lines.extend(["","## Frozen transfer","",
               "| Panel | Weight or comparator | Structure F1 | Verified pseudoknot F1 |",
               "|---|---|---:|---:|"])
        for panel,items in transfer["metrics"].items():
            for row in items:
                lines.append("| {} | {:.2f} | {:.4f} | {:.4f} |".format(panel,row["weight"],row["whole"],row["verified"]))
        for name,row in transfer["weeks_comparators"].items():
            lines.append("| Weeks21 measured | {} | {:.4f} | {:.4f} |".format(name,row["whole"],row["verified"]))
        lines.extend(["","T1/T2 structure scores use RNAs with observed reference pairs. "
                          "Weeks21 uses measured SHAPE. All transfer panels were previously inspected."])
    lines.extend(["","Validation has no reference pseudoknots above 600 nt. "
                     "Per-RNA files contain flagged pairs, predictions, and length tiers. "
                     "A weight change alone cannot recover a pseudoknot if its reference partner remains missing."])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")


def decision(args):
    root=args.root
    out=root/ANALYSIS
    if args.mode=="select":
        manifest,data=load(out/"calibration")
        assert len(data)==3124 and sum(r["pk"] for r in data)==217 and manifest["configs"]==list(GRID)
        sweep=[dict(weight=w,flagged=flagged_counts(data,i),**summarize(data,i)) for i,w in enumerate(GRID)]
        base=sweep[-1]
        assert base["flagged"]["total"]==745
        candidates=[row for row in sweep[:-1] if eligible(row,base)]
        candidate=max(candidates,key=lambda row:(row["verified"],row["whole"],row["weight"])) if candidates else None
        result=dict(status="LOCKED" if candidate else "RETAIN_BASELINE",baseline=base,candidate=candidate,sweep=sweep,
                    **{k:manifest[k] for k in ("checkpoint_sha","gate_sha","split_sha")})
        atomic(out/"selection.json",result)
        import csv
        with (out/"sweep.tsv").open("w") as f:
            columns=[k for k in sweep[0] if k!="flagged"]
            writer=csv.DictWriter(f,fieldnames=columns,delimiter="\t",extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sweep)
        write_report(out,result)
        print(json.dumps(result),flush=True)
        if args.dispatch and candidate:
            submit(root,"confirmation","confirm")
        return
    selection=json.loads((out/"selection.json").read_text())
    if args.mode=="confirm":
        manifest,data=load(out/"confirmation")
        assert len(data)==2818 and sum(r["pk"] for r in data)==217
        assert manifest["configs"]==[1.,selection["candidate"]["weight"]]
        assert all(manifest[k]==selection[k] for k in ("checkpoint_sha","gate_sha","split_sha"))
        calibration=json.loads((out/"calibration/manifest.json").read_text())
        assert set(manifest["ids"]).isdisjoint(calibration["ids"])
        tiers={}
        for tier in sorted({r["tier"] for r in data}):
            group=[r for r in data if r["tier"]==tier]
            tiers[tier]=[summarize(group,i) for i in range(2)]
        base,candidate=[dict(weight=w,flagged=flagged_counts(data,i),**summarize(data,i))
                        for i,w in enumerate(manifest["configs"])]
        pk=[r for r in data if r["pk"]]
        delta=lambda r:r["scores"][1][1]-r["scores"][0][1]
        examples=[r for r in (max(pk,key=delta),min(pk,key=delta)) if delta(r)!=0]
        result=dict(status="PASS" if eligible(candidate,base) else "RETAIN_BASELINE",
                    baseline=base,candidate=candidate,intervals=intervals(data,0,1),tiers=tiers,examples=examples)
        atomic(out/"confirmation.json",result)
        write_report(out,selection,result)
        print(json.dumps({k:v for k,v in result.items() if k!="examples"}),flush=True)
        if args.dispatch and result["status"]=="PASS":
            submit(root,"transfer","finish")
    else:
        manifest,data=load(out/"transfer")
        summaries={}
        for panel in sorted({r["panel"] for r in data}):
            group=[r for r in data if r["panel"]==panel]
            paired=[r for r in group if r["reference_nonempty"]]
            summaries[panel]=[dict(weight=w,**summarize(paired if panel.startswith("T") else group,i))
                              for i,w in enumerate(manifest["configs"])]
        result=dict(metrics=summaries,exclusions=manifest["exclusions"],
                    weeks_comparators=manifest["weeks_comparators"])
        atomic(out/"transfer.json",result)
        confirmation=json.loads((out/"confirmation.json").read_text())
        write_report(out,selection,confirmation,result)
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","calibration","select","confirmation","confirm","transfer","finish"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--dispatch",action="store_true")
    args=parser.parse_args()
    if args.mode in {"select","confirm","finish"}:
        decision(args)
    else:
        inference(args)
