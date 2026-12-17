"""Select on calibration and summarize a single locked confirmation comparison."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean
import subprocess
import shlex
from pk_audit import BASELINE, atomic

BUDGET = 0.01
BLANCA = ["sbatch","--parsable","-A","blanca-biokem","-p","blanca-biokem","--qos=blanca-biokem"]


def load(directory):
    manifest=json.loads((directory/"manifest.json").read_text())
    receipt=json.loads((directory/"complete.json").read_text())
    rows=[r for f in sorted(directory.glob("[0-9]*.json")) for r in json.loads(f.read_text())]
    assert len(rows)==receipt["rows"] and receipt["checkpoint_sha"]==manifest["checkpoint_sha"]
    assert [r["id"] for r in rows]==manifest["ids"] and len(set(manifest["ids"]))==len(rows)
    return manifest,rows


def summarize(rows, index):
    data=[r["scores"][index] for r in rows]
    pk=[x for x in data if x[1] is not None]
    neg=[x for x in data if x[1] is None]
    tp=sum(x[3] for x in data)
    return dict(rnas=len(data),pk_rnas=len(pk),whole=mean(x[0] for x in data),
                verified=mean(x[1] for x in pk) if pk else None,
                context=mean(x[2] for x in pk) if pk else None,
                pk_precision=tp/max(1,sum(x[4] for x in data)),
                pk_recall=tp/max(1,sum(x[5] for x in data)),
                false_pk_rate=mean(x[4]>0 for x in neg) if neg else None)


def eligible(candidate, baseline):
    return candidate["whole"] >= baseline["whole"] - BUDGET - 1e-12 and candidate["verified"] > baseline["verified"]


def diagnose(rows):
    misses=[item for row in rows for item in row["misses"]]
    return dict(total=len(misses),reasons=dict(Counter(x["reason"] for x in misses)),
                under_grid=sum(x["reason"]=="threshold" and x["fused"]<.35 for x in misses),
                head_above_cut_fusion_below=sum(x["head"]>=.5>x["fused"] for x in misses),
                prior_above_cut_fusion_below=sum(x["prior"]>=.5>x["fused"] for x in misses))


def report_diagnostics(output):
    selection=json.loads((output/"selection.json").read_text())
    stats=selection["drop_reasons"]["output_after_training/3"]
    return ("\n## Where the original decoder missed crossing pairs\n\n"
            "{} pair instances lacked the correct crossing partner in the final structure. "
            "{} were below the 0.50 cutoff, {} lost an endpoint conflict, and {} were emitted "
            "without any correct crossing partner. {} of the cutoff misses were already below "
            "the bottom of the threshold grid (0.35). For {} missed pairs, the head score "
            "was at least 0.50 and the fused score fell below 0.50.\n").format(
                stats["total"],stats["reasons"].get("threshold",0),
                stats["reasons"].get("partner_conflict",0),
                stats["reasons"].get("missing_reference_crossing_partner",0),
                stats["under_grid"],stats["head_above_cut_fusion_below"])


def select(output):
    entries=[]
    diagnoses={}
    ids=None
    for path in sorted(output.glob("calibration_RiNALMo_*")):
        route, epoch, _, _=path.name[len("calibration_RiNALMo_"):].rsplit("_",3)
        manifest, rows=load(path)
        assert len(rows)==3124 and sum(r["pk"] for r in rows)==217
        assert ids is None or ids==manifest["ids"]
        ids=manifest["ids"]
        assert all(r["replay_ok"] for r in rows), "Historical decoder predictions differ"
        diagnoses[route+"/"+epoch]=diagnose(rows)
        for i,(method,threshold) in enumerate(manifest["configs"]):
            score=summarize(rows,i)
            entries.append(dict(route=route,epoch=int(epoch),method=method,threshold=threshold,
                                checkpoint_sha=manifest["checkpoint_sha"],**score))
    assert len(entries)==70
    key=lambda x:(x["route"],x["epoch"],x["method"],x["threshold"])
    baseline=next(x for x in entries if key(x)==BASELINE)
    candidates=[x for x in entries if eligible(x,baseline)]
    winner=min(candidates,key=lambda x:(-x["verified"],-x["whole"],abs(x["threshold"]-.5),
                                        x["method"]!="greedy",x["epoch"],x["route"],x["threshold"])) if candidates else None
    with (output/"calibration.tsv").open("w") as f:
        w=csv.DictWriter(f, fieldnames=list(entries[0]),delimiter="\t")
        w.writeheader()
        w.writerows(entries)
    result=dict(status="LOCKED" if winner else "RETAIN_BASELINE", baseline=baseline,
                candidate=winner, budget=BUDGET, drop_reasons=diagnoses)
    atomic(output/"selection.json",result)
    print(json.dumps(result),flush=True)
    return result


def confirm(output):
    locked=json.loads((output/"selection.json").read_text())
    source=[]
    for config in (locked["baseline"],locked["candidate"]):
        tag="confirmation_RiNALMo_{route}_{epoch}_{method}_{threshold:.2f}".format(**config)
        manifest,rows=load(output/tag)
        assert config["checkpoint_sha"]==manifest["checkpoint_sha"]
        assert len(rows)==2818 and sum(r["pk"] for r in rows)==217
        assert all(r["replay_ok"] for r in rows)
        source.append(rows)
    base,new=source
    assert [r["id"] for r in base]==[r["id"] for r in new]
    groups=defaultdict(lambda:[0.,0,0.,0])
    for a,b in zip(base,new):
        g=groups[a["group"]]
        g[0]+=b["scores"][0][0]-a["scores"][0][0]
        g[1]+=1
        if a["pk"]:
            g[2]+=b["scores"][0][1]-a["scores"][0][1]
            g[3]+=1
    rng=random.Random(20261205)
    pairs=list(groups.values())
    draws=[[],[]]
    for _ in range(2000):
        sample=rng.choices(pairs,k=len(pairs))
        for index in range(2):
            denominator=sum(x[2*index+1] for x in sample)
            if denominator:
                draws[index].append(sum(x[2*index] for x in sample)/denominator)
    intervals={key:[sorted(series)[int(q*(len(series)-1))] for q in (.025,.975)]
               for key,series in zip(("whole_delta","verified_delta"),draws)}
    bs,ns=summarize(base,0),summarize(new,0)
    result=dict(status="PASS" if eligible(ns,bs) else "RETAIN_BASELINE",baseline=bs,candidate=ns,
                intervals=intervals, tiers={t:{"baseline":summarize([r for r in base if r["tier"]==t],0),
                                              "candidate":summarize([r for r in new if r["tier"]==t],0)}
                                            for t in sorted(set(r["tier"] for r in base))},
                examples=[])
    changes=[(b["scores"][0][1]-a["scores"][0][1],a,b) for a,b in zip(base,new) if a["pk"]]
    for chooser in (max,min):
        delta,a,b=chooser(changes,key=lambda t:(t[0],t[1]["id"]))
        result["examples"].append(dict(rna=a["id"],verified_delta=delta,baseline_pairs=a["pairs"],
                                       candidate_pairs=b["pairs"],baseline_misses=a["misses"],candidate_misses=b["misses"]))
    atomic(output/"confirmation.json",result)
    (output/"REPORT.md").write_text(
        "# RiNALMo pseudoknot decoder confirmation\n\n"
        "Decision **{}** on {} Broader validation RNAs. The two halves were separated by split group.\n\n"
        "| Configuration | Whole F1 | Verified pseudoknot F1 | Historical crossing F1 |\n"
        "|---|---:|---:|---:|\n"
        "| Fixed baseline | {:.4f} | {:.4f} | {:.4f} |\n"
        "| Locked candidate | {:.4f} | {:.4f} | {:.4f} |\n\n"
        "The candidate was selected on calibration using a 0.01 whole-structure F1 budget. "
        "The confirmation JSON includes paired intervals, length tiers, and example pairs. "
        "The validation panel has no reference pseudoknots above 600 nt.\n".format(
            result["status"],bs["rnas"],bs["whole"],bs["verified"],bs["context"],
            ns["whole"],ns["verified"],ns["context"])+report_diagnostics(output))
    print(json.dumps({k:v for k,v in result.items() if k!="examples"}),flush=True)


def submit_confirmation(root, output, locked):
    if locked["candidate"] is None: return
    wrapper=root/"jobs/pk_audit.slurm"
    jobs=[]
    for tag,config in (("baseline",locked["baseline"]),("candidate",locked["candidate"])):
        jobs.append(subprocess.check_output(
            ["sbatch","--parsable","-J","pk-confirm-"+tag,"-o",str(output/("confirm-"+tag+"-%j.log")),
             str(wrapper),str(root),"confirmation",config["route"],str(config["epoch"]),
             "--method",config["method"],"--threshold",str(config["threshold"])],universal_newlines=True).strip())
    command=" ".join(map(shlex.quote,("/usr/bin/python3",str(root/"jobs/pk_select.py"),"confirm",str(root))))
    report=subprocess.check_output(
        BLANCA+[
         "-N1","-n1","-c1","--mem=4G","-t","00:20:00","-J","pk-confirm-report",
         "--dependency=afterok:"+":".join(jobs),"-o",str(output/"report-%j.log"),"--wrap="+command],
        universal_newlines=True).strip()
    jobs.append(report)
    return jobs


def submit_transfer(root, output):
    jobs=[]
    for family in ("RiNALMo","DGRNA"):
        jobs.append(subprocess.check_output(
            ["sbatch","--parsable","-J","pk-transfer-"+family.lower(),"-o",
             str(output/("transfer-"+family+"-%j.log")),str(root/"jobs/pk_audit.slurm"),
             str(root),"transfer",family],universal_newlines=True).strip())
    command=" ".join(map(shlex.quote,("/usr/bin/python3",str(root/"jobs/pk_select.py"),"finish",str(root))))
    jobs.append(subprocess.check_output(
        BLANCA+["-N1","-n1","-c1","--mem=2G","-t","00:10:00","-J","pk-transfer-report",
                "--dependency=afterok:"+":".join(jobs),"-o",str(output/"finish-%j.log"),"--wrap="+command],
        universal_newlines=True).strip())
    atomic(output/"transfer_jobs.json",jobs)


def finish(output):
    lines=["## Frozen transfer results","",
           "| Model | Panel | Configuration | Structure F1 | Verified pseudoknot F1 | Historical crossing F1 |",
           "|---|---|---|---:|---:|---:|"]
    for family in ("RiNALMo","DGRNA"):
        data=json.loads((output/("transfer_"+family+".json")).read_text())
        assert data["status"]=="PASS"
        for name, result in data["results"].items():
            for panel, group in result["metrics"].items():
                scores=group["all" if panel.startswith("Weeks") else "paired"]
                values=["%.4f" % scores[k] if scores[k] is not None else "NA"
                        for k in ("whole","verified","context")]
                lines.append("| "+" | ".join([family,panel,name]+values)+" |")
        if family=="RiNALMo":
            references=dict(data["matched_weeks_comparators"])
            references["Direct RNAstructure"]=data["directly_decoded_weeks_physics"]
            for name,scores in references.items():
                lines.append("| {} | Weeks21_measured | Reference | {:.4f} | {:.4f} | {:.4f} |".format(
                    name,scores["whole"],scores["verified"],scores["context"]))
    lines.extend(["","T1 and T2 structure F1 summarizes RNAs with scored reference pairs. "
                  "Weeks uses measured SHAPE and was previously inspected. "
                  "The RiNALMo transfer JSON includes the direct physics baseline."])
    path=output/"REPORT.md"
    existing=path.read_text().split("\n## Frozen transfer results")[0]
    path.write_text(existing+"\n"+"\n".join(lines)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("select","confirm","finish"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--submit-confirmation",action="store_true")
    args=cli.parse_args()
    out=args.root/"analysis/pk_decoder_validation_v1"
    if args.mode=="select":
        decision=select(out)
        if args.submit_confirmation and decision["candidate"]:
            assert not (out/"confirmation_jobs.json").exists()
            ids=submit_confirmation(args.root,out,decision)
            atomic(out/"confirmation_jobs.json",ids)
        elif decision["candidate"] is None:
            (out/"REPORT.md").write_text(
                "# RiNALMo pseudoknot decoder calibration\n\n"
                "Retain the baseline. No checkpoint and decoder improved verified pseudoknot F1 "
                "within the 0.01 whole-structure F1 budget. See calibration.tsv and selection.json "
                "for the full sweep and crossing-pair diagnostics.\n"+report_diagnostics(out))
    elif args.mode=="confirm":
        confirm(out)
        if json.loads((out/"confirmation.json").read_text())["status"]=="PASS":
            if not (out/"transfer_jobs.json").exists():
                submit_transfer(args.root,out)
    else:
        finish(out)
