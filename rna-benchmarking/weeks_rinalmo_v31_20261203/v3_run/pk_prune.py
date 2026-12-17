"""Test removal of weak isolated crossing pairs, with and without stem rescue."""
import argparse
import csv
import json
from pathlib import Path

from pk_audit import atomic
from pk_matched import improved
from pk_rescue import examples, rescue_pairs, save_tiers, scores
from pk_select import load, summarize
from pk_weight import inference, intervals, submit

ANALYSIS="analysis/pk_prune_rescue_v1"
CONFIGS=[[1.,0,0.]]+[[weight,support,cutoff] for weight,support in ((1.,0),(.25,3))
                     for cutoff in (.60,.70,.80,.90)]


def prune_pairs(pairs,baseline,cutoff):
    if not cutoff:
        return pairs
    kept=set()
    for i,j in sorted(pairs,key=lambda p:(-float(baseline[p]),p)):
        supported=(i-1,j+1) in pairs or (i+1,j-1) in pairs
        weak=not supported and baseline[i,j]<cutoff
        if weak and any(i<a<j<b or a<i<b<j for a,b in kept):
            continue
        kept.add((i,j))
    return kept


def table(items):
    lines=["| Setting | Pruning cutoff | Structure F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|---:|"]
    for r in items:
        _,support,cutoff=r["config"]
        name=("Prune + stem rescue" if support else "Prune only") if cutoff else "Baseline"
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.2%} |".format(
            name,"%.2f" % cutoff if cutoff else "—",r["whole"],r["verified"],r["false_pk_rate"]))
    return "\n".join(lines)


def evaluate(args):
    out=args.root/ANALYSIS
    report=out/"REPORT.md"
    if args.mode=="select":
        manifest,data=load(out/"calibration")
        assert len(data)==3124 and sum(r["pk"] for r in data)==217
        assert manifest["configs"]==CONFIGS
        sweep=scores(data,CONFIGS)
        base=sweep[0]
        published=json.loads((args.root/"analysis/pk_stem_rescue_v1/selection.json").read_text())["baseline"]
        assert all(base[k]==published[k] for k in ("whole","verified","false_pk_rate"))
        rank=lambda r:(r["verified"],r["whole"],-r["false_pk_rate"],-r["config"][2])
        feasible=[r for r in sweep[1:] if improved(r,base)]
        candidate=max(feasible,key=rank) if feasible else None
        diagnostic=candidate or max(sweep[1:],key=rank)
        decision=dict(status="LOCKED" if candidate else "RETAIN_BASELINE",candidate=candidate,baseline=base,
                      sweep=sweep,diagnostic=diagnostic["config"],
                      **{k:manifest[k] for k in ("checkpoint_sha","gate_sha","split_sha")})
        atomic(out/"selection.json",decision)
        atomic(out/"examples.json",examples(data,CONFIGS.index(diagnostic["config"])))
        save_tiers(out,"calibration",data,CONFIGS)
        with (out/"sweep.tsv").open("w") as f:
            writer=csv.writer(f,delimiter="\t")
            writer.writerow(("weight","stem_support","pruning_cutoff","structure_f1","verified_pseudoknot_f1","false_call_rate"))
            for r in sweep:
                writer.writerow(r["config"]+[r[k] for k in ("whole","verified","false_pk_rate")])
        report.write_text(
            "# Isolated-crossing pruning with RiNALMo frozen\n\n"
            "Remove an isolated crossing pair if its full-physics confidence is below the pruning cutoff "
            "and it crosses a higher-ranked retained pair. The optional rescue uses a 0.25 output physics "
            "weight and requires three contiguous pairs in both crossing stems. The baseline is "
            "the original full-physics greedy fold. Calibration used 3,124 RNAs.\n\n"+table(sweep)+
            "\n\n"+("Locked configuration {} for confirmation.".format(candidate["config"]) if candidate
                     else "Retain the baseline. No candidate improved all three calibration metrics.")+"\n")
        print(json.dumps(decision),flush=True)
        if candidate and args.dispatch:
            submit(args.root,"confirmation","confirm",analysis=ANALYSIS,program="pk_prune")
        return
    decision=json.loads((out/"selection.json").read_text())
    if args.mode=="finish":
        manifest,data=load(out/"transfer")
        assert manifest["configs"]==[CONFIGS[0],decision["candidate"]["config"]]
        summaries={}
        for panel in sorted({r["panel"] for r in data}):
            group=[r for r in data if r["panel"]==panel]
            entries=scores(group,manifest["configs"])
            if panel in {"T1","T2"}:
                paired=[r for r in group if r["reference_nonempty"]]
                for i,item in enumerate(entries):
                    item["whole"]=summarize(paired,i)["whole"]
                    item["structure_rnas"]=len(paired)
            summaries[panel]=entries
        result=dict(metrics=summaries,exclusions=manifest["exclusions"],
                    weeks_comparators=manifest["weeks_comparators"],previously_inspected=True)
        atomic(out/"transfer.json",result)
        text=report.read_text().split("\n## Frozen transfer")[0]+"\n## Frozen transfer\n"
        for panel,entries in summaries.items():
            text+="\n### "+panel+"\n\n"+table(entries)+"\n"
        text+="\nTransfer panels were previously inspected. T1/T2 structure F1 uses scored paired RNAs.\n"
        report.write_text(text)
        print(json.dumps(result),flush=True)
        return
    manifest,data=load(out/"confirmation")
    expected=[CONFIGS[0],decision["candidate"]["config"]]
    assert manifest["configs"]==expected and len(data)==2818 and sum(r["pk"] for r in data)==217
    assert all(manifest[k]==decision[k] for k in ("checkpoint_sha","gate_sha","split_sha"))
    cal=json.loads((out/"calibration/manifest.json").read_text())
    assert set(manifest["ids"]).isdisjoint(cal["ids"])
    pair=scores(data,expected)
    ci=intervals(data,0,1)
    status="PASS" if improved(pair[1],pair[0]) else "RETAIN_BASELINE"
    result=dict(status=status,scores=pair,intervals=ci,examples=examples(data,1))
    atomic(out/"confirmation.json",result)
    save_tiers(out,"confirmation",data,expected)
    report.write_text(report.read_text().split("\n## Confirmation")[0]+
                      "\n## Confirmation\n\n"+table(pair)+
                      "\n\nDecision **{}**. Group bootstrap intervals are in confirmation.json.\n".format(status))
    print(json.dumps({k:v for k,v in result.items() if k!="examples"}),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","calibration","select","confirmation","confirm","transfer","finish"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--dispatch",action="store_true")
    args=cli.parse_args()
    if args.mode in {"smoke","calibration","confirmation","transfer"}:
        inference(args,analysis=ANALYSIS,configs=CONFIGS,rescue=rescue_pairs,prune=prune_pairs)
    else:
        evaluate(args)
