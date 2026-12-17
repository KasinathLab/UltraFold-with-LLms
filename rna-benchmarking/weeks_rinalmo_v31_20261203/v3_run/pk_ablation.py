"""Frozen one-factor ablations for pseudoknot scoring and whole-stem decoding."""
import argparse
import csv
import json
from pathlib import Path

from pk_audit import atomic
from pk_matched import improved
from pk_prune import prune_pairs
from pk_rescue import rescue_pairs, scores, save_tiers
from pk_select import load
from pk_weight import inference, intervals, submit

ANALYSIS="analysis/pk_fusion_stems_v1"
PROGRAM="pk_ablation"
CONFIGS=[["original"],["locked"],["stems"]]+[
    ["fusion",penalty,floor] for penalty in (.50,.75) for floor in (.001,.01)]
COMBINED=[["original"],["locked"],["combined_pages"],["combined_rescue"]]


def nested_blocks(length, stems):
    """Maximum-weight noncrossing matching of whole, contiguous stems."""
    import numpy as np
    if not stems:
        return set()
    choices=[[] for _ in range(length)]
    by_outer={}
    for edges,weight in stems:
        i,j=edges[0]
        choices[i].append((j,len(edges),weight))
        by_outer[(i,j)]=edges
    dp=np.zeros((length+1,length+1),dtype=np.float64)
    take=np.full((length,length),-1,dtype=np.int32)
    for i in range(length-1,-1,-1):
        dp[i,i:]=dp[i+1,i:]
        for j,m,weight in sorted(choices[i]):
            inside=dp[i+m,j-m] if i+m<=j-m else 0.
            trial=inside+weight+dp[j+1,j:length]
            better=trial>dp[i,j:length]
            dp[i,j:length][better]=trial[better]
            take[i,j:][better]=j
    result=set()
    pending=[(0,length-1)]
    while pending:
        i,j=pending.pop()
        if i>=j:
            continue
        k=int(take[i,j])
        if k<0:
            pending.append((i+1,j))
            continue
        edges=by_outer[i,k]
        result.update(edges)
        pending.extend(((i+len(edges),k-len(edges)),(k+1,j)))
    return result


def two_page(full,low):
    import numpy as np
    from pk_consensus import stems
    left,right=np.where(np.triu(full>=.5,k=4))
    base=nested_blocks(len(full),[(((int(i),int(j)),),float(full[i,j])) for i,j in zip(left,right)])
    base_stems=stems(base)
    anchors={pair for pair in base_stems if len(base_stems[pair])>=2}
    if not anchors:
        return base
    available=np.ones(len(full),dtype=bool)
    for i,j in base:
        available[i]=available[j]=False
    left,right=np.where(np.triu(low>=.5,k=4)&available[:,None]&available[None,:])
    candidates=set(zip(map(int,left),map(int,right)))
    rescued=[]
    for stem in set(stems(candidates).values()):
        if len(stem)<3 or not any(i<a<j<b or a<i<b<j for i,j in stem for a,b in anchors):
            continue
        ordered=tuple(sorted(stem))
        rescued.append((ordered,sum(float(low[pair]) for pair in ordered)))
    return base|nested_blocks(len(full),rescued)


def asymmetric(prior, coverage, logits, observed, penalty, floor):
    import numpy as np
    import torch
    total=np.zeros(prior.shape,dtype=np.float32)
    for (start,stop),head,physics in logits:
        log_odds=torch.logit(physics.float().clamp(floor,1.-1e-6))
        contribution=log_odds.clamp_min(0)+penalty*log_odds.clamp_max(0)
        positions=torch.arange(stop-start,device=head.device)
        contribution.masked_fill_((positions[:,None]-positions).abs()>600,0.)
        total[start:stop,start:stop]+=torch.sigmoid(head.float()+contribution).cpu().numpy()
    result=prior.astype(np.float32).copy()
    np.divide(total,coverage,out=result,where=coverage>0)
    result[~observed,:]=0.
    result[:,~observed]=0.
    return result


def ablation(config,B,logits,prior,coverage,observed,probability,baseline,decoder):
    kind=config[0]
    if kind=="original":
        return probability(1.),baseline
    if kind=="fusion":
        matrix=asymmetric(prior,coverage,logits,observed,*config[1:])
        return matrix,decoder.decode(matrix,method="greedy")
    full=probability(1.)
    low=(asymmetric(prior,coverage,logits,observed,.75,.001)
         if kind.startswith("combined_") else probability(.25))
    if kind in ("locked","combined_rescue"):
        return low,rescue_pairs(prune_pairs(baseline,full,.9),decoder.decode(low,method="greedy"),3)
    assert kind in ("stems","combined_pages")
    return low,two_page(full,low)


def select(args):
    out=args.root/ANALYSIS
    report=out/"REPORT.md"
    stage="calibration" if args.mode=="select" else "confirmation"
    manifest,data=load(out/stage)
    assert len(data)==(3124 if stage=="calibration" else 2818)
    assert sum(r["pk"] for r in data)==217
    sweep=scores(data,manifest["configs"])
    base=sweep[1]
    old=args.root/"analysis/pk_prune_rescue_v1"/("selection.json" if stage=="calibration" else "confirmation.json")
    old=json.loads(old.read_text())
    expected=old["candidate"] if stage=="calibration" else old["scores"][1]
    assert all(base[k]==expected[k] for k in ("whole","verified","false_pk_rate"))
    save_tiers(out,stage,data,manifest["configs"])
    if stage=="calibration":
        assert manifest["configs"]==CONFIGS
        eligible=[r for r in sweep[2:] if improved(r,base)]
        winner=max(eligible,key=lambda r:(r["verified"],r["whole"],-r["false_pk_rate"])) if eligible else None
        result=dict(status="LOCKED" if winner else "RETAIN_PRUNE_RESCUE",candidate=winner,scores=sweep,
                    **{k:manifest[k] for k in ("checkpoint_sha","gate_sha","split_sha")})
        atomic(out/"selection.json",result)
        title="# Frozen fusion and whole-stem ablations\n\n"
        desc=("The same checkpoint, RNet and RNAstructure inputs, observation policy, and minimum separation were used. "
              "The fusion ablation uses greedy decoding at 0.50. The stem ablation uses two nested pages, "
              "retains whole rescue stems of at least three contiguous pairs, and requires each to cross a supported retained stem.\n\n")
        if PROGRAM=="pk_combined":
            title="# Asymmetric fusion in the rescue pass\n\n"
            desc=("Both variants retain full-physics page-1 or baseline scores. The rescue pass uses a 0.75 "
                  "negative physics weight and a 0.001 floor, with three contiguous pairs required. "
                  "Only the second pass receives asymmetric scores.\n\n")
    else:
        lock=json.loads((out/"selection.json").read_text())
        assert manifest["configs"]==CONFIGS[:2]+[lock["candidate"]["config"]]
        assert all(manifest[k]==lock[k] for k in ("checkpoint_sha","gate_sha","split_sha"))
        result=dict(status="PASS" if improved(sweep[2],base) else "RETAIN_PRUNE_RESCUE",scores=sweep,intervals=intervals(data,1,2))
        atomic(out/"confirmation.json",result)
        title=report.read_text().split("\n## Confirmation")[0]+"\n\n## Confirmation\n\n"
        desc=""
    lines=["| Configuration | Structure F1 | Verified pseudoknot F1 | False calls |","|---|---:|---:|---:|"]
    for item in sweep:
        lines.append("| {} | {:.4f} | {:.4f} | {:.2%} |".format(
            ", ".join(map(str,item["config"])),item["whole"],item["verified"],item["false_pk_rate"]))
    report.write_text(title+desc+"\n".join(lines)+"\n\nDecision **{}** against locked prune + rescue.\n".format(result["status"]))
    with (out/(stage+".tsv")).open("w") as f:
        w=csv.writer(f,delimiter="\t")
        w.writerow(("config","structure_f1","verified_pk_f1","false_call_rate"))
        w.writerows([json.dumps(r["config"]),r["whole"],r["verified"],r["false_pk_rate"]] for r in sweep)
    print(json.dumps(result),flush=True)
    if stage=="calibration" and args.dispatch and winner:
        submit(args.root,"confirmation","confirm",analysis=ANALYSIS,program=PROGRAM)



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","calibration","select","confirmation","confirm"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--dispatch",action="store_true")
    parser.add_argument("--combined",action="store_true")
    args=parser.parse_args()
    if args.combined:
        CONFIGS=COMBINED
        PROGRAM="pk_combined"
        ANALYSIS="analysis/pk_combined_s20261206"
    if args.mode in ("select","confirm"):
        select(args)
    else:
        inference(args,analysis=ANALYSIS,configs=CONFIGS,experiment=ablation)
