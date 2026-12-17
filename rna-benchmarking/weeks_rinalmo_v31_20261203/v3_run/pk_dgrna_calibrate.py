"""Calibrate the DGRNA decoder with independent validation split groups."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

from pk_audit import atomic
from pk_select import load,summarize
from pk_prune import prune_pairs
from pk_rescue import rescue_pairs
from pk_weight import inference,intervals

ANALYSIS="analysis/pk_dgrna_calibration_v1"
CONFIGS=[["original"],["locked"]]+[
    ["calibrated",threshold,weight,pruning,support]
    for threshold in (.4,.5,.6,.7)
    for weight in (.25,.5)
    for pruning in (.7,.9)
    for support in (2,3)]


def decoder(config,B,logits,prior,coverage,observed,probability,base_pairs,decode):
    full=probability(1.)
    if config[0]=="original":
        return full,base_pairs
    if config[0]=="locked":
        threshold,weight,cutoff,support=.5,.25,.9,3
    else:
        _,threshold,weight,cutoff,support=config
    low=probability(weight)
    backbone=decode.decode(full,method="greedy",threshold=threshold)
    proposals=decode.decode(low,method="greedy",threshold=threshold)
    return low,rescue_pairs(prune_pairs(backbone,full,cutoff),proposals,support)


def valid(candidate,baseline):
    return (candidate["whole"]>=baseline["whole"] and candidate["verified"]>baseline["verified"]
            and candidate["false_pk_rate"]<=baseline["false_pk_rate"])


def summary(data,configs):
    return [dict(config=c,**summarize(data,i)) for i,c in enumerate(configs)]


def table(scores):
    text=["| Config | Structure F1 | Verified PK F1 | False calls |","|---|---:|---:|---:|"]
    for r in scores:
        text.append("| {} | {:.4f} | {:.4f} | {:.2%} |".format(
            json.dumps(r["config"]),r["whole"],r["verified"],r["false_pk_rate"]))
    return "\n".join(text)


def generic_sbatch():
    nodes=subprocess.check_output(["sinfo","-N","-h","-p","blanca-biokem","-o","%N"],
                                  universal_newlines=True).split()
    assert nodes
    return ["sbatch","--parsable","-A","blanca-biokem","-p","blanca-curc-gpu,blanca-ivc",
            "--qos=preemptable","--exclude="+",".join(sorted(set(nodes)))]


def decide(args):
    out=args.root/ANALYSIS
    stage="calibration" if args.mode=="select" else "confirmation"
    m,data=load(out/stage)
    assert len(data)==(3124 if stage=="calibration" else 2818)
    assert sum(r["pk"] for r in data)==217
    results=summary(data,m["configs"])
    if stage=="calibration":
        assert m["configs"]==CONFIGS
        choices=[r for r in results[2:] if valid(r,results[1])]
        winner=max(choices,key=lambda r:(r["verified"],r["whole"],-r["false_pk_rate"])) if choices else None
        lock=dict(status="LOCKED" if winner else "RETAIN_LOCKED_DECODER",candidate=winner,scores=results,
                  **{k:m[k] for k in ("checkpoint_sha","gate_sha","split_sha")})
        atomic(out/"selection.json",lock)
        (out/"REPORT.md").write_text("# DGRNA validation decoder calibration\n\n"
           "Only decoder parameters change. The fixed comparators are the original greedy decoder and "
           "the prune/rescue settings transferred from RiNALMo. Calibration and confirmation keep entire split groups together. "
           "The confirmation half has been inspected in earlier project work, so this is an internal validation result.\n\n"
           +table(results)+"\n\nDecision **{}**.\n".format(lock["status"]))
        if winner and args.dispatch:
            guard=generic_sbatch()
            job=subprocess.check_output(guard+["--gres=gpu:a100:1","-c6","--mem=24G","-t","00:30:00",
                 "-J","dgrna-decoder-confirm","-o",str(out/"confirmation-%j.log"),
                 str(args.root/"jobs/pk_dgrna_calibrate.slurm"),str(args.root),"confirmation"],
                 universal_newlines=True).strip()
            command=" ".join(map(shlex.quote,("/usr/bin/python3",str(args.root/"jobs/pk_dgrna_calibrate.py"),"confirm",str(args.root))))
            report=subprocess.check_output(guard+["-N1","-n1","-c1","--mem=4G","-t","00:15:00","-J","dgrna-decoder-report",
                 "--dependency=afterok:"+job,"-o",str(out/"confirm-%j.log"),"--wrap="+command],
                 universal_newlines=True).strip()
            atomic(out/"confirmation_jobs.json",dict(inference=job,report=report))
    else:
        lock=json.loads((out/"selection.json").read_text())
        assert m["configs"]==CONFIGS[:2]+[lock["candidate"]["config"]]
        assert all(m[k]==lock[k] for k in ("checkpoint_sha","gate_sha","split_sha"))
        cal=json.loads((out/"calibration/manifest.json").read_text())
        assert set(m["ids"]).isdisjoint(cal["ids"])
        result=dict(status="PASS" if valid(results[2],results[1]) else "RETAIN_LOCKED_DECODER",
                    scores=results,intervals=intervals(data,1,2),
                    tiers={t:summary([r for r in data if r["tier"]==t],m["configs"]) for t in sorted({r["tier"] for r in data})})
        atomic(out/"confirmation.json",result)
        p=out/"REPORT.md"
        p.write_text(p.read_text().split("\n## Confirmation")[0]+"\n## Confirmation\n\n"+table(results)+
                     "\n\nDecision **{}**. Group bootstrap intervals are in confirmation.json.\n".format(result["status"]))
    print(json.dumps(lock if stage=="calibration" else result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","calibration","select","confirmation","confirm"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--dispatch",action="store_true")
    args=parser.parse_args()
    if args.mode in ("select","confirm"):
        decide(args)
    else:
        inference(args,analysis=ANALYSIS,configs=CONFIGS,experiment=decoder,family="DGRNA")
