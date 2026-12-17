"""One-time positive-only test of the locked five-pair stem rule."""
import argparse
import fcntl
import json
from pathlib import Path
from random import Random
import sys

from pk_audit import atomic
import pk_fresh_panel as fresh
from pk_select import summarize

ANALYSIS="analysis/pk_long_filter_blind_v1"


def finish(root):
    out,audit,data=fresh.panel(root)
    source=json.loads((out/"per_rna.json").read_text())
    manifest=json.loads((out/"inference/manifest.json").read_text())
    receipt=json.loads((out/"inference/complete.json").read_text())
    assert [r["id"] for r in source]==manifest["ids"]==[r["id"] for r in data]
    assert len(source)==receipt["rows"]==audit["accepted"] and all(r["pk"] and r["paired"] for r in source)
    assert receipt["lock_sha256"]==fresh.digest(out/"locked_config.json")
    assert len(set(r["group"] for r in source))==len(source)
    stats=[dict(name=name,**summarize(source,i)) for i,name in enumerate(manifest["order"])]
    observed=[[r["scores"][1][k]-r["scores"][0][k] for k in (0,1)] for r in source]
    rng=Random(20261207)
    samples=[[],[]]
    for _ in range(2000):
        draw=rng.choices(observed,k=len(observed))
        for j in range(2):
            samples[j].append(sum(x[j] for x in draw)/len(draw))
    intervals={k:[sorted(xs)[int(q*(len(xs)-1))] for q in (.025,.975)]
               for k,xs in zip(("whole_delta","verified_delta"),samples)}
    qualify=all(stats[1][k]>=stats[0][k] for k in ("whole","verified"))
    length_by_id={r["id"]:r["length"] for r in data}
    tiers={}
    for label,windowed in (("601–1,022 nt",False),("Above 1,022 nt",True)):
        subset=[r for r in source if (length_by_id[r["id"]]>1022)==windowed]
        if subset:
            tiers[label]=[summarize(subset,i) for i in range(2)]
    result=dict(status="RESEARCH_CANDIDATE" if qualify else "RETAIN_PRUNE_RESCUE",
                n=len(source),scores=stats,intervals=intervals,excluded=audit["counts"],
                loses_verified_on=sum(x[1]<0 for x in observed),gains_verified_on=sum(x[1]>0 for x in observed),
                false_call_rate_measurable=False,tiers=tiers)
    atomic(out/"RESULTS.json",result)
    text=["# Locked five-pair filter on long 3D positives","",
          "The RNet checkpoints, scoring masks and prune-and-rescue settings are identical. "
          "The candidate requires at least five participating base pairs in both crossing stems.","",
          "Scored **{}** long pseudoknot-positive RNAs after the additional Arm A overlap screen.".format(len(source)),"",
          "| Decoder | Whole structure F1 | Verified pseudoknot F1 |","|---|---:|---:|"]
    for r in stats:
        text.append("| {} | {:.4f} | {:.4f} |".format(r["name"],r["whole"],r["verified"]))
    text.extend(["","| Length | RNAs | Structure F1, baseline → filter | Verified pseudoknot F1, baseline → filter |",
                 "|---|---:|---:|---:|"])
    for label,(a,b) in tiers.items():
        text.append("| {} | {} | {:.4f} → {:.4f} | {:.4f} → {:.4f} |".format(
            label,a["rnas"],a["whole"],b["whole"],a["verified"],b["verified"]))
    text.extend(["","Paired bootstrap 95% intervals for the change were [{:+.4f}, {:+.4f}] for structure F1 "
                 "and [{:+.4f}, {:+.4f}] for verified pseudoknot F1.".format(*intervals["whole_delta"],*intervals["verified_delta"]),
                 "Verified F1 declined on {} RNAs and improved on {}.".format(result["loses_verified_on"],result["gains_verified_on"]),
                 "This positive-only panel cannot estimate false calls on nested RNAs. "
                 "Backbone and RNet pretraining exposure is unknown.","",
                 ("The filter cleared the retention gate for a research candidate. Independent long negative controls "
                  "are still needed before a default change." if qualify else
                  "**Keep prune + rescue.** The fixed filter failed the positive-panel retention gate.")])
    (out/"REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("profiles","fold","inference","finish"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    fresh.ANALYSIS=ANALYSIS
    out=args.root/ANALYSIS
    with (out/(args.stage+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage in ("profiles","fold"):
            fresh.prepare(args.root,args.stage)
        elif args.stage=="inference":
            import train_broader as trial
            sys.path.insert(0,str(trial.C.BENCH/"pseudoknot_decode_20261102_v1"))
            from pk_long_stem_filter import filter_stems
            fresh.inference(args.root,long_stem_filter=filter_stems)
        else:
            finish(args.root)


if __name__=="__main__":
    main()
