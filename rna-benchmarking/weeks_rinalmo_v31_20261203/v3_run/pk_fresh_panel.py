"""Evaluate four locked RiNALMo configurations on screened 3D test extras."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from threading import local
from types import SimpleNamespace

from pk_audit import atomic, metrics, rows
from pk_select import summarize
from pk_weight import intervals

ANALYSIS=os.environ.get("SPYDER_FRESH_PANEL_ANALYSIS","analysis/pk_fresh_3d_v1")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def panel(root):
    out=root/ANALYSIS
    audit=json.loads((out/"screen.json").read_text())
    assert audit["status"]=="PASS" and audit["search"]["undecided"]==0 and audit["search"]["bad_witnesses"]==0
    path=out/"screened.jsonl.gz"
    assert digest(path)==audit["panel_sha256"]
    data=list(rows(path))
    assert len(data)==audit["accepted"] and data
    if "source_panel_sha" not in audit:
        assert len(data)==299
    assert len({r["id"] for r in data})==len(data)
    return out,audit,data


def prepare(root,stage):
    import numpy as np
    import split_cache as source
    out,audit,data=panel(root)
    engine=root/"cache/engine.json"
    config=source.inputs.read(engine)
    profiles=out/"profiles"
    features=out/"features"
    profiles.mkdir(exist_ok=True)
    features.mkdir(exist_ok=True)
    if stage=="profiles":
        model,rnet=source.load_rnet(config)
        saved={}
        for j,row in enumerate(data,1):
            path=profiles/(row["id"]+".npy")
            if not path.exists():
                data_points=source.predict(row,model,rnet)
                temp=path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.save(f,data_points,allow_pickle=False)
                temp.replace(path)
            source.check_profile(row,np.load(path,allow_pickle=False))
            saved[row["id"]]=digest(path)
            if j%50==0:
                print("RNet",j,len(data),flush=True)
        atomic(out/"profiles.json",dict(status="PASS",panel_sha256=audit["panel_sha256"],
                                        engine_sha256=digest(engine),entries=saved))
        return

    checked=source.inputs.read(out/"profiles.json")
    assert checked["status"]=="PASS" and checked["panel_sha256"]==audit["panel_sha256"]
    assert checked["engine_sha256"]==digest(engine)
    assert digest(source.NATIVE)==config["native_code_sha256"]
    for name,key in (("partition","partition_sha256"),("ProbabilityPlot","probabilityplot_sha256")):
        assert digest(source.EXECUTABLE/"bin"/name)==config[key]
    (features/"scratch").mkdir(exist_ok=True)
    state=local()

    def fold(row):
        profile=profiles/(row["id"]+".npy")
        assert digest(profile)==checked["entries"][row["id"]]
        if not hasattr(state,"native"):
            state.native=source.features.load_module("native",source.NATIVE)
            state.native.subprocess=SimpleNamespace(run=source.run_native,STDOUT=source.subprocess.STDOUT)
        array=source.check_profile(row,np.load(profile,allow_pickle=False))
        source.features.make_features(row,array,features,state.native,source.EXECUTABLE)
        path=source.features.feature_path(features,row["id"])
        sha=source.inputs.read(path.with_suffix(".json"))["sha256"]
        assert digest(path)==sha
        return row["id"],sha

    result={}
    with ThreadPoolExecutor(max_workers=int(os.environ["SLURM_CPUS_PER_TASK"])) as pool:
        tasks=[pool.submit(fold,r) for r in sorted(data,key=lambda r:-r["length"])]
        for j,future in enumerate(as_completed(tasks),1):
            key,value=future.result()
            result[key]=value
            if j%50==0:
                print("RNAstructure",j,len(data),flush=True)
    atomic(out/"features.json",dict(status="PASS",panel_sha256=audit["panel_sha256"],
                                    engine_sha256=digest(engine),entries=result))


def inference(root, *, long_stem_filter=None):
    import numpy as np
    import torch
    import train_broader as trial
    from pk_prune import prune_pairs
    from pk_rescue import rescue_pairs
    from pk_weight import window_probabilities

    C,B,P=trial.C,trial.B,trial.P
    sys.path.insert(0,str(C.BENCH/"pseudoknot_decode_20261102_v1"))
    from pk_consensus import hybrid
    out,audit,data=panel(root)
    artifacts=C.read(out/"features.json")
    assert artifacts["status"]=="PASS" and artifacts["panel_sha256"]==audit["panel_sha256"]
    assert artifacts["engine_sha256"]==digest(root/"cache/engine.json")
    spec=C.read(out/"locked_config.json")
    original=root/"runs/blanca/conditions/RiNALMo/output_after_training/epoch_3.pt"
    trained=root/"analysis/pk_matched_training_v2/runs/crossing/step_8192.pt"
    assert digest(original)==spec["original_sha"]
    if long_stem_filter:
        import inspect
        assert spec["filter_minimum"]==5 and spec["comparison"]=="long_rnet_positive_only"
        assert spec["rule_sha256"]==digest(Path(inspect.getfile(long_stem_filter)))
        assert spec["panel_sha256"]==audit["panel_sha256"]
    else:
        assert digest(trained)==spec["trained_sha"]
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    predictor=P.Predictor("RiNALMo",True)
    decoder=trial.fresh.DECODER
    output=out/"inference"
    output.mkdir(exist_ok=True)
    order=["Prune + rescue","Five-pair stem filter"] if long_stem_filter else [
           "Original","Prune + rescue","Crossing-loss","Consensus hybrid"]
    manifest=dict(ids=[r["id"] for r in data],panel_sha256=audit["panel_sha256"],
                  lock_sha256=digest(out/"locked_config.json"),engine_sha256=artifacts["engine_sha256"],
                  order=order)
    path=output/"manifest.json"
    if path.exists():
        assert C.read(path)==manifest
    else:
        atomic(path,manifest)

    def load_model(path):
        saved=torch.load(path,map_location="cpu",weights_only=False)
        cond=saved["condition"]
        assert cond["family"]=="RiNALMo" and cond["head_physics"]
        modules=predictor.build_heads(True,cond["encoding"])
        trainable={n:p for n,p in predictor.backbone.named_parameters() if "lora_" in n}
        assert trainable.keys()==saved["lora_state_dict"].keys()
        for name,param in trainable.items():
            param.copy_(saved["lora_state_dict"][name])
        for m,key in zip(modules,("head_state_dict","early_state_dict","late_state_dict")):
            m.load_state_dict(saved[key],strict=True)
            m.eval()
        return modules

    def evaluate_row(row,modules,variant):
        rid=row["id"]
        path=out/"features/inputs"/rid[4:6]/(rid+".npz")
        assert digest(path)==artifacts["entries"][rid]
        raw,valid,prior=trial.arm.load_example(row,out/"features")
        signal,valid=P.encode_signal(raw[:,0],valid,"continuous")
        seq=row["sequence"]
        observed=np.array([x=="1" for x in row["score_mask"]])
        gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
        assert len(gold)==row["scored_pair_count"]
        if variant=="trained":
            probs=B.predict_probabilities(predictor,*modules,seq,signal,valid,prior,True,True)
            probs[~observed,:]=0.
            probs[:,~observed]=0.
            return sorted(decoder.decode(probs,method="greedy"))
        coverage=np.zeros(prior.shape,np.uint8)
        logits=[]
        for start,stop in B.windows(len(seq)):
            physics=torch.as_tensor(prior[start:stop,start:stop],device="cuda",dtype=torch.float32)
            pred=predictor.forward(seq[start:stop],signal[start:stop],valid[start:stop],physics,*modules)
            logits.append(((start,stop),pred,physics))
            coverage[start:stop,start:stop]+=1
        base,low=[window_probabilities(B,logits,prior,coverage,w) for w in (1.,spec["rescue_weight"])]
        for matrix in (base,low):
            matrix[~observed,:]=0.
            matrix[:,~observed]=0.
        original_pairs=decoder.decode(base,method="greedy")
        proposed=decoder.decode(low,method="greedy")
        pruned=prune_pairs(original_pairs,base,spec["prune_cutoff"])
        rescue=rescue_pairs(pruned,proposed,spec["stem_length"])
        return dict(original=sorted(original_pairs),rescue=sorted(rescue))

    models=(("original",original),) if long_stem_filter else (("original",original),("trained",trained))
    with torch.inference_mode():
        for variant,checkpoint in models:
            parts=output/variant
            parts.mkdir(exist_ok=True)
            modules=load_model(checkpoint)
            for offset in range(0,len(data),40):
                file=parts/("%05d.json" % offset)
                batch=data[offset:offset+40]
                if file.exists():
                    assert [r["id"] for r in C.read(file)]==[r["id"] for r in batch]
                else:
                    atomic(file,[dict(id=r["id"],pred=evaluate_row(r,modules,variant)) for r in batch])
                print(variant,offset+len(batch),len(data),flush=True)

    def indexed(variant):
        return {r["id"]:r["pred"] for p in sorted((output/variant).glob("[0-9]*.json")) for r in C.read(p)}

    originals=indexed("original")
    trained_records={} if long_stem_filter else indexed("trained")
    records=[]
    for row in data:
        rid=row["id"]
        base=set(map(tuple,originals[rid]["original"]))
        rescue=set(map(tuple,originals[rid]["rescue"]))
        if long_stem_filter:
            variants=(rescue,long_stem_filter(rescue,spec["filter_minimum"]))
        else:
            tuned=set(map(tuple,trained_records[rid]))
            combo=hybrid(base,rescue-base,base-rescue,tuned,spec["hybrid_rule"])
            variants=(base,rescue,tuned,combo)
        observed=[x=="1" for x in row["score_mask"]]
        gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
        ge=decoder.crossing_events(gold)
        group=row.get("split_group") or next((x for x in row["context_keys"] if x.startswith("pdb:")),rid)
        record=dict(id=rid,group=group,pk=bool(ge),paired=bool(gold),tier=row["tier"],panel=row["test_set"],
                    scores=[metrics(ps,gold,ge,decoder.crossing_events) for ps in variants],
                    predictions=[sorted(ps) for ps in variants])
        records.append(record)
    atomic(out/"per_rna.json",records)
    atomic(output/"complete.json",dict(rows=len(records),lock_sha256=manifest["lock_sha256"]))


def finish(root):
    out,audit,_=panel(root)
    records=json.loads((out/"per_rna.json").read_text())
    receipt=json.loads((out/"inference/complete.json").read_text())
    manifest=json.loads((out/"inference/manifest.json").read_text())
    assert len(records)==receipt["rows"]==audit["accepted"]
    assert receipt["lock_sha256"]==digest(out/"locked_config.json")
    assert [r["id"] for r in records]==manifest["ids"]

    def summarize_group(subset):
        paired=[r for r in subset if r["paired"]]
        output=[]
        for i,name in enumerate(manifest["order"]):
            vals=summarize(subset,i)
            whole=summarize(paired,i)["whole"] if paired else None
            output.append(dict(name=name,**vals,paired_structure_f1=whole,paired_rnas=len(paired)))
        return output

    groups={"All":summarize_group(records)}
    for panel_name in sorted({r["panel"] for r in records}):
        groups[panel_name]=summarize_group([r for r in records if r["panel"]==panel_name])
    by_tier={t:summarize_group([r for r in records if r["tier"]==t]) for t in sorted({r["tier"] for r in records})}
    # Use the scored paired rows for structure-F1 interval and every negative for false calls.
    def differences(i):
        ci=intervals(records,0,i)
        from random import Random
        from collections import defaultdict
        sums=defaultdict(lambda:[0.,0])
        for r in records:
            if r["paired"]:
                a=sums[r["group"]]
                a[0]+=r["scores"][i][0]-r["scores"][0][0]
                a[1]+=1
        rng=Random(20261206)
        values=list(sums.values())
        draws=[]
        for _ in range(2000):
            sample=rng.choices(values,k=len(values))
            draws.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
        ci["paired_structure_delta"]=[sorted(draws)[int((len(draws)-1)*q)] for q in (.025,.975)]
        return ci
    cis={k:differences(i) for i,k in enumerate(manifest["order"]) if i}
    atomic(out/"RESULTS.json",dict(panel_sha256=audit["panel_sha256"],metrics=groups,tiers=by_tier,intervals=cis))
    lines=["# Screened 3D extras — locked model comparison","",
           "Previously unscored in the checked Spyder-Fold experiments. All models used the same RNet inputs and 3D observation masks.",
           "The four configurations were fixed before inference.", "",
           "After screening, {} of {} source RNAs remained. Structure F1 uses the {} RNAs with paired references, "
           "and verified pseudoknot F1 uses {} RNAs with scored reference crossings.".format(
                audit["accepted"],audit["original"],groups["All"][0]["paired_rnas"],groups["All"][0]["pk_rnas"]),"",
           "| Model | Structure F1 | Verified pseudoknot F1 | False calls |","|---|---:|---:|---:|"]
    for r in groups["All"]:
        lines.append("| {} | {:.4f} | {:.4f} | {:.2%} |".format(
            r["name"],r["paired_structure_f1"],r["verified"],r["false_pk_rate"]))
    lines.extend(["","False calls count RNAs with any predicted crossing among reference-negative targets.",
                  "Group bootstrap intervals, length tiers, and T1/T2 breakdowns are in RESULTS.json.",
                  "Supervised sequence overlap was screened. Backbone and RNet pretraining exposure remains unknown."])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines),flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("profiles","fold","inference","finish"))
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    directory=args.root/ANALYSIS
    with (directory/(args.stage+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage in ("profiles","fold"):
            prepare(args.root,args.stage)
        elif args.stage=="inference":
            inference(args.root)
        else:
            finish(args.root)
