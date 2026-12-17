"""Transfer the locked matched-training winner with the original physics and decoder."""
import argparse
import json
from pathlib import Path

from pk_audit import atomic
from pk_matched import ANALYSIS, improved, report_table
from pk_select import load, summarize
from pk_weight import inference


def finish(root):
    out=root/ANALYSIS
    prior=root/"analysis/pk_prune_rescue_v1/transfer"
    m0,base=load(prior)
    m1,new=load(out/"transfer")
    selected=json.loads((out/"selection.json").read_text())
    assert m0["ids"]==m1["ids"] and m0["checkpoint_sha"]==selected["initial_sha"]
    assert m1["checkpoint_sha"]==selected["candidate"]["checkpoint_sha"]
    groups={}
    report=out/"REPORT.md"
    text=report.read_text().split("\n## Frozen transfer")[0]+"\n## Frozen transfer\n"
    for panel in sorted({r["panel"] for r in new}):
        entries=[]
        for arm,step,items in (("frozen",0,base),("trained",selected["candidate"]["step"],new)):
            sub=[r for r in items if r["panel"]==panel]
            result=summarize(sub,0)
            if panel in {"T1","T2"}:
                paired=[r for r in sub if r["reference_nonempty"]]
                result["whole"]=summarize(paired,0)["whole"]
                result["structure_rnas"]=len(paired)
            entries.append(dict(arm=arm,step=step,**result))
        groups[panel]=dict(scores=entries,all_metrics_improved=improved(entries[1],entries[0]))
        text+="\n### "+panel+"\n\n"+report_table(entries)+"\n"
    text+="\nThe settings were locked on calibration. Transfer panels were previously inspected.\n"
    report.write_text(text)
    result=dict(panels=groups,exclusions=m1["exclusions"],weeks_comparators=m1["weeks_comparators"])
    atomic(out/"transfer.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("transfer","finish"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--dispatch",action="store_true")
    args=parser.parse_args()
    if args.mode=="finish":
        finish(args.root)
    else:
        out=args.root/ANALYSIS
        selection=json.loads((out/"selection.json").read_text())
        winner=selection["candidate"]
        path=out/"runs"/winner["arm"]/("step_%d.pt" % winner["step"])
        inference(args,analysis=ANALYSIS,configs=(1.,),checkpoint_override=path)
