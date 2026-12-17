"""Frozen cross-window pair-head pilot using only inspected validation references."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from pk_audit import atomic, metrics, rows
from pk_select import summarize
from pk_prune import prune_pairs
from pk_rescue import rescue_pairs
from pk_weight import window_probabilities

ANALYSIS="analysis/pk_cross_window_v1"
LABELS=("Locked prune + rescue","Stride 256 rescue","Cross-window rescue")
VIRAL=re.compile(r"virus|viral|viroid|phage|satellite rna|sars.?cov|hiv.?1|influenza|coronavirus|norovirus",re.I)
CANONICAL={"AU","UA","GC","CG","GU","UG"}


def safe(row):
    identifiers=" ".join(str(row.get(key,"")) for key in ("id","named_families","family_group","source_id","evidence_detail"))
    return not VIRAL.search(identifiers) and set(row["sequence"])<=set("ACGU")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tile_logits(head,late,left,right,physics,x,y,xvalid,yvalid):
    """Apply the original RiNALMo head to a rectangular cross-window tile."""
    import torch
    dim=left.shape[-1]
    w=head.proj.weight
    features=torch.nn.functional.linear(left,w[:,:dim])[:,None,:]
    features=features+torch.nn.functional.linear(right,w[:,dim:2*dim])[None,:,:]
    features=features+physics[:,:,None]*w[:,2*dim]+head.proj.bias
    z=features.permute(2,0,1).unsqueeze(0)
    for block in head.blocks:
        z=block(z)
    z=head.out(z)[0,0]
    x=torch.where(xvalid>0,x,torch.zeros_like(x))[:,None]
    y=torch.where(yvalid>0,y,torch.zeros_like(y))[None,:]
    fields=torch.stack([torch.minimum(x,y),torch.maximum(x,y)],dim=-1)
    correction=late.fc2(late.act(late.fc1(fields))).squeeze(-1)*xvalid[:,None]*yvalid[None,:]
    return z+correction


def missing_probability(logits,prior,dist):
    import torch
    # The native prior did not score pairs past its configured distance.
    coupling=.25*torch.logit(prior.float().clamp(1e-6,1-1e-6))
    coupling=coupling.masked_fill(dist>600,0.)
    return torch.sigmoid(logits.float()+coupling)


def make_controls(val):
    candidates=[r for r in val if r["length"]>1022 and not r["has_pk"] and safe(r)]
    controls=[]
    groups=set()
    for r in sorted(candidates,key=lambda r:hashlib.sha256(("cross-window-v1/"+r["id"]).encode()).digest()):
        if r["split_group"] in groups:
            continue
        controls.append(r)
        groups.add(r["split_group"])
        if len(controls)==12:
            break
    assert len(controls)==12
    return controls


def pilot(args):
    import numpy as np
    import torch
    import train_broader as trial

    C,B,P=trial.C,trial.B,trial.P
    root=trial.RELEASE
    out=root/ANALYSIS
    out.mkdir(parents=True,exist_ok=True)
    checkpoint=root/"runs/blanca/conditions/RiNALMo/output_after_training/epoch_3.pt"
    checkpoint_sha=C.sha(checkpoint)
    assert checkpoint_sha==C.read(checkpoint.parent/"summary.json")["best_checkpoint_sha256"]
    gate=C.read(trial.HERE/"training_inputs.json")
    val=root/"validation.jsonl.gz"
    assert C.sha(val)==gate["labels_sha256"]["validation"]
    decoder=trial.fresh.DECODER
    panels=[]
    weeks=C.BENCH/"four_method_input_comparison_20261006_v1/panels/weeks.json"
    for r in C.read(weeks):
        if len(r["sequence"])>1022 and safe(r):
            panels.append(("Weeks_measured",r))
    arm=trial.ARM_A/"project/rna-benchmarking/george_arm_a_dataset_20261125_v1"
    arm_paths=[arm/"data"/(split+".jsonl.gz") for split in ("validation","test")]
    arm_manifest=C.read(arm/"build_summary.json")
    for path in arm_paths:
        assert C.sha(path)==arm_manifest["split_sha256"][path.name]
        for r in rows(path):
            if r["length"]>1022 and r["has_pk"] and safe(r):
                panels.append(("ArmA_RNet",r))
    assert Counter(k for k,r in panels)=={"Weeks_measured":4,"ArmA_RNet":2}
    panels.extend(("Broader_RNet_nested",r) for r in make_controls(rows(val)))
    if args.stage=="smoke":
        panels=[min((r for r in panels if (r[0]=="Broader_RNet_nested")==nested),
                    key=lambda row:len(row[1]["sequence"])) for nested in (True,False)]
    stage=out/args.stage
    stage.mkdir(exist_ok=True)
    arm_cache=trial.ARM_A/"cache"
    arm_cert=C.read(trial.ARM_A/"training/cache_verified.json")
    caches={"broader":root/"cache","v31":trial.STRICT/"cache","arm_a":arm_cache}
    audit=dict(checkpoint_sha=checkpoint_sha,gate_sha=C.sha(trial.HERE/"training_inputs.json"),
               code_sha=C.sha(Path(__file__)),ids=[r["id"] for _,r in panels],
               sources_sha={str(p):C.sha(p) for p in arm_paths+[val,weeks]})
    path=stage/"manifest.json"
    if path.exists():
        assert C.read(path)==audit
    else:
        atomic(path,audit)

    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    predictor=P.Predictor("RiNALMo",True)
    predictor.backbone.eval()
    head,early,late=predictor.build_heads(True,"continuous")
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
    with torch.no_grad():
        for k,p in predictor.backbone.named_parameters():
            if "lora_" in k:
                p.copy_(saved["lora_state_dict"][k])
    for m,k in ((head,"head_state_dict"),(early,"early_state_dict"),(late,"late_state_dict")):
        m.load_state_dict(saved[k],strict=True)
        m.eval()

    class Capture:
        def __call__(self,embedding,bpp):
            self.value=embedding[0]
            return head(embedding,bpp)

    def inputs(panel,r):
        rid=r["id"]
        if panel=="Weeks_measured":
            key=hashlib.sha256(rid.encode()).hexdigest()[:16]
            path=C.BENCH/"shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics"/(key+".npy")
            witness=C.read(C.OLD/"evaluation/weeks/RiNALMo_frozen_bypass"/(key+".json"))
            assert C.sha(path)==witness["physics_sha256"]
            values=np.array([0. if x is None else x for x in r["reactivity"]],np.float32)
            signal,valid=P.encode_signal(values,np.asarray(r["validity"]),"continuous")
            return signal,valid,np.load(path)
        if panel=="ArmA_RNet":
            cache,expected=arm_cache,arm_cert["entry_sha256"][rid]
        else:
            label,expected=gate["entries"][rid]
            cache=caches[label]
        assert C.sha(cache/"inputs"/rid[4:6]/(rid+".npz"))==expected
        values,valid,prior=trial.arm.load_example(r,cache)
        signal,valid=P.encode_signal(values[:,0],valid,"continuous")
        return signal,valid,prior

    def proposal_scores(option,seq,signal,valid,prior,missing,logits,embedding):
        length=len(seq)
        result=np.zeros(prior.shape,np.float32)
        if option=="stride":
            end=length-1000
            known={a for (a,_),_,_ in logits}
            counts=np.zeros(prior.shape,np.uint8)
            for start in sorted((set(range(0,end+1,256))|{end})-known):
                stop=start+1000
                block=np.s_[start:stop,start:stop]
                if not missing[block].any():
                    continue
                phys=torch.as_tensor(prior[block],device="cuda",dtype=torch.float32)
                values=predictor.forward(seq[start:stop],signal[start:stop],valid[start:stop],phys,head,early,late)
                idx=torch.arange(start,stop,device="cuda")
                result[block]+=missing_probability(values,phys,(idx[:,None]-idx).abs()).cpu().numpy()
                counts[block]+=1
            np.divide(result,counts,out=result,where=counts>0)
            return result

        s=torch.as_tensor(signal,device="cuda",dtype=torch.float32)
        v=torch.as_tensor(valid,device="cuda",dtype=torch.float32)
        for i in range(0,length,384):
            for j in range(i+384,length,384):
                end_i,end_j=min(i+384,length),min(j+384,length)
                block=np.s_[i:end_i,j:end_j]
                if not missing[block].any():
                    continue
                a,b=max(0,i-32),min(length,end_i+32)
                c,d=max(0,j-32),min(length,end_j+32)
                physics=torch.as_tensor(prior[a:b,c:d],device="cuda",dtype=torch.float32)
                cross=tile_logits(head,late,embedding[a:b],embedding[c:d],physics,s[a:b],s[c:d],v[a:b],v[c:d])
                left,right=torch.arange(a,b,device="cuda"),torch.arange(c,d,device="cuda")
                p=missing_probability(cross,physics,right[None,:]-left[:,None])
                result[block]=p[i-a:end_i-a,j-c:end_j-c].cpu().numpy()
                result[j:end_j,i:end_i]=result[block].T
        return result

    def score(panel,r):
        signal,valid,prior=inputs(panel,r)
        seq=r["sequence"]
        l=len(seq)
        logits=[]
        coverage=np.zeros((l,l),np.uint8)
        encoded=torch.zeros((l,1280),device="cuda")
        central=np.full(l,-1)
        cache=Capture()
        for a,b in B.windows(l):
            phys=torch.as_tensor(prior[a:b,a:b],device="cuda",dtype=torch.float32)
            z=predictor.forward(seq[a:b],signal[a:b],valid[a:b],phys,cache,early,late)
            logits.append(((a,b),z,phys))
            coverage[a:b,a:b]+=1
            quality=np.minimum(np.arange(b-a),np.arange(b-a)[::-1])
            select=np.where(quality>central[a:b])[0]
            encoded[select+a]=cache.value[select]
            central[select+a]=quality[select]
        assert (central>=0).all()
        full,low=(window_probabilities(B,logits,prior,coverage,w) for w in (1.,.25))
        direct=decoder.decode(full,method="greedy")
        base=rescue_pairs(prune_pairs(direct,full,.9),decoder.decode(low,method="greedy"),3)
        if args.stage=="smoke":
            witness=B.predict_probabilities(predictor,head,early,late,seq,signal,valid,prior,True,True)
            assert np.array_equal(witness,full)
            typical=logits[0]
            a,b=typical[0]
            phys=typical[2]
            z=predictor.forward(seq[a:b],signal[a:b],valid[a:b],phys,cache,early,late)
            e=cache.value
            s=torch.as_tensor(signal[a:b],device="cuda",dtype=torch.float32)
            v=torch.as_tensor(valid[a:b],device="cuda",dtype=torch.float32)
            check=tile_logits(head,late,e,e,phys,s,s,v,v)
            mask=torch.ones_like(check,dtype=torch.bool).triu(1)
            assert torch.allclose(check[mask],z[mask],atol=1e-5,rtol=1e-5)

        gold=set(map(tuple,r["pairs"]))
        ge=decoder.crossing_events(gold)
        cross={p for event in ge for p in event}
        missing=coverage==0
        # The tested decoder accepts only canonical pairs with free endpoints.
        occupied={x for p in base for x in p}
        free=np.ones(l,dtype=bool)
        if occupied:
            free[list(occupied)]=False
        letters=np.array(list(seq))
        canonical=np.zeros((l,l),dtype=bool)
        for canon in CANONICAL:
            canonical|=(letters[:,None]==canon[0])&(letters[None,:]==canon[1])
        record=dict(id=r["id"],panel=panel,length=l,pk=bool(ge),scores=[metrics(base,gold,ge,decoder.crossing_events)],
                    uncovered_reference_crossing_pairs=sum(bool(missing[p]) for p in cross),
                    uncovered_reference_crossing_pairs_free_endpoints=sum(
                        bool(missing[i,j] and free[i] and free[j]) for i,j in cross),
                    baseline_pairs=sorted(base),alternatives=[])
        for option in ("stride","tile"):
            candidates=proposal_scores(option,seq,signal,valid,prior,missing,logits,encoded)
            assert np.isfinite(candidates).all() and np.allclose(candidates,candidates.T,rtol=0,atol=1e-7)
            above_raw=sum(bool(missing[p] and candidates[p]>=.5) for p in cross)
            candidates[~(missing&canonical&free[:,None]&free[None,:])]=0.
            proposals=decoder.decode(candidates,method="greedy")
            final=rescue_pairs(base,proposals,3)
            assert base<=final and all(missing[p] for p in final-base)
            record["scores"].append(metrics(final,gold,ge,decoder.crossing_events))
            verified={p for event in decoder.crossing_events(final)&ge for p in event}
            record["alternatives"].append(dict(
                options=option,raw_uncovered_above_threshold=above_raw,
                uncovered_scored_above_threshold=sum(bool(missing[p] and candidates[p]>=.5) for p in cross),
                verified_added=len(verified & (final-base)),added_pairs=sorted(final-base)))
        return record

    output=[]
    with torch.inference_mode():
        for index,(panel,row) in enumerate(panels):
            path=stage/("%04d.json" % index)
            if path.exists():
                item=C.read(path)
                assert item["id"]==row["id"]
            else:
                item=score(panel,row)
                atomic(path,item)
            output.append(item)
            print(args.stage,index+1,len(panels),panel,item["length"],flush=True)
    atomic(stage/"complete.json",dict(rows=len(output),checkpoint_sha=checkpoint_sha))


def report(args):
    out=args.root/ANALYSIS
    directory=out/"pilot"
    manifest=json.loads((directory/"manifest.json").read_text())
    receipt=json.loads((directory/"complete.json").read_text())
    records=[json.loads(f.read_text()) for f in sorted(directory.glob("[0-9]*.json"))]
    assert [r["id"] for r in records]==manifest["ids"] and len(records)==receipt["rows"]==18
    assert manifest["checkpoint_sha"]==receipt["checkpoint_sha"]
    result={}
    text=["# Frozen cross-window pairing pilot","",
          "The locked prune-and-rescue fold stays fixed. The variants can add canonical pairs only "
          "where original neural windows never covered both endpoints. Each addition requires two "
          "supported crossing stems with three contiguous pairs.","",
          "This previously inspected pilot cannot establish long-RNA generalization. The 23 newer "
          "coordinate references were kept blind. Weeks uses measured SHAPE and is reported separately."]
    for panel in sorted({r["panel"] for r in records}):
        group=[r for r in records if r["panel"]==panel]
        stats=[dict(name=n,**summarize(group,i)) for i,n in enumerate(LABELS)]
        misses=sum(r["uncovered_reference_crossing_pairs"] for r in group)
        for i in range(1,3):
            for key in ("uncovered_scored_above_threshold","verified_added"):
                stats[i][key]=sum(r["alternatives"][i-1][key] for r in group)
        result[panel]=dict(uncovered_reference_crossing_pairs=misses,scores=stats)
        text.extend(["","## "+panel,"",
                     "| Method | Whole F1 | Verified pseudoknot F1 | False calls | Verified new pairs |",
                     "|---|---:|---:|---:|---:|"])
        for s in stats:
            pk="—" if s["verified"] is None else "%.4f" % s["verified"]
            false="—" if s["false_pk_rate"] is None else "%.1f%%" % (100*s["false_pk_rate"])
            text.append("| {} | {:.4f} | {} | {} | {} |".format(s["name"],s["whole"],pk,false,s.get("verified_added","—")))
        text.append("\nReference crossing pairs outside original windows: {}.".format(misses))
    atomic(out/"RESULTS.json",dict(cohorts=result,checkpoint_sha=manifest["checkpoint_sha"],rows=records))
    (out/"REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("smoke","pilot","report"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    report(a) if a.stage=="report" else pilot(a)
