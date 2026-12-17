"""Add supported crossing stems without changing any full-physics pairs."""
import argparse
import csv
import json
from pathlib import Path

from pk_audit import atomic
from pk_select import load, summarize
from pk_weight import eligible, flagged_counts, inference, intervals, submit

ANALYSIS = "analysis/pk_stem_rescue_v1"
CONFIGS = [[1., 0]] + [[weight, support] for weight in (.25, .50, .75) for support in (2, 3)]


def rescue_pairs(baseline, proposals, minimum_support):
    """Require two distinct crossing stems of contiguous, compatible pairs."""
    if not minimum_support:
        return baseline
    occupied = {position for pair in baseline for position in pair}
    additions = {pair for pair in proposals if occupied.isdisjoint(pair)}
    if not additions:
        return baseline

    combined = baseline | additions
    stems = []
    pair_stem = {}
    for i, j in sorted(combined):
        if (i - 1, j + 1) in combined:
            continue
        stem = []
        while (i, j) in combined:
            stem.append((i, j))
            i += 1
            j -= 1
        if len(stem) >= minimum_support:
            index = len(stems)
            stems.append(stem)
            pair_stem.update((pair, index) for pair in stem)

    supported = sorted(pair_stem)
    accepted = set()
    for n, (i, j) in enumerate(supported):
        a = pair_stem[i, j]
        for m in range(n + 1, len(supported)):
            k, l = supported[m]
            if k >= j:
                break
            b = pair_stem[k, l]
            if i < k < j < l and a != b:
                accepted.update((a, b))
    rescued = {pair for index in accepted for pair in stems[index] if pair in additions}
    return baseline | rescued


def submit_stage(root, mode, summary):
    submit(root, mode, summary, analysis=ANALYSIS, program="pk_rescue")


def scores(records, configs):
    return [dict(config=config, flagged=flagged_counts(records, i), **summarize(records, i))
            for i, config in enumerate(configs)]


def save_tiers(out, stage, records, configs):
    items=[]
    for tier in sorted({r["tier"] for r in records}):
        for item in scores([r for r in records if r["tier"]==tier],configs):
            items.append(dict(tier=tier,**item))
    atomic(out/(stage+"_tiers.json"), items)


def table(items):
    lines=["| Lower physics weight | Pairs per stem | Structure F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|---:|"]
    for row in items:
        weight,support=row["config"]
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.2%} |".format(
            "%.2f" % weight if support else "Baseline 1.00",support or "—",
            row["whole"],row["verified"],row["false_pk_rate"]))
    return "\n".join(lines)


def examples(records,index):
    pk=[r for r in records if r["pk"]]
    delta=lambda r:r["scores"][index][1]-r["scores"][0][1]
    gain=max(pk,key=delta)
    loss=min(pk,key=delta)
    false_calls=[r for r in records if not r["pk"] and r["scores"][0][4]==0<r["scores"][index][4]]
    result={}
    if delta(gain)>0:
        result["improvement"]=gain
    if delta(loss)<0:
        result["failure"]=loss
    elif false_calls:
        result["failure"]=max(false_calls,key=lambda r:r["scores"][index][4])
    return result


def evaluate(args):
    out=args.root/ANALYSIS
    if args.mode=="select":
        manifest,records=load(out/"calibration")
        assert len(records)==3124 and sum(r["pk"] for r in records)==217
        assert manifest["configs"]==CONFIGS
        sweep=scores(records,CONFIGS)
        baseline=sweep[0]
        assert baseline["flagged"]["total"]==745
        candidates=[row for row in sweep[1:] if eligible(row,baseline)]
        rank=lambda row:(row["verified"],row["whole"],row["config"][1],row["config"][0])
        candidate=max(candidates,key=rank) if candidates else None
        diagnostic=candidate or max(sweep[1:],key=rank)
        result=dict(status="LOCKED" if candidate else "RETAIN_BASELINE",baseline=baseline,
                    candidate=candidate,sweep=sweep,diagnostic=diagnostic["config"],
                    **{k:manifest[k] for k in ("checkpoint_sha","gate_sha","split_sha")})
        atomic(out/"selection.json",result)
        atomic(out/"calibration_examples.json",examples(records,CONFIGS.index(diagnostic["config"])))
        save_tiers(out,"calibration",records,CONFIGS)
        with (out/"sweep.tsv").open("w") as f:
            columns=["weight","stem_support","rnas","pk_rnas","whole","verified","context",
                     "pk_precision","pk_recall","false_pk_rate","flagged_decoded","flagged_verified"]
            writer=csv.DictWriter(f,fieldnames=columns,delimiter="\t",extrasaction="ignore")
            writer.writeheader()
            for row in sweep:
                writer.writerow(dict(weight=row["config"][0],stem_support=row["config"][1],
                                     flagged_decoded=row["flagged"]["decoded"],flagged_verified=row["flagged"]["verified"],**row))
        intro=("# Frozen RiNALMo stem-supported pseudoknot rescue\n\n"
               "The baseline is greedy 0.50 decoding with output physics weight 1.00. A second pass "
               "uses the lower-weight greedy predictions and adds only pairs with free endpoints. "
               "Both crossing stems must meet the minimum contiguous stack length. All baseline pairs are retained.\n\n"
               "Calibration used 3,124 RNAs, including 217 reference pseudoknot RNAs. False calls are the fraction "
               "of reference-negative RNAs with any predicted crossing.\n\n")
        conclusion=("\n\nLocked weight {:.2f} with at least {} pairs per stem."
                    .format(*candidate["config"]) if candidate else
                    "\n\n**Retain the baseline.** No rescue passed all three calibration criteria. "
                    "Confirmation and transfer panels remained closed.")
        support=diagnostic["flagged"]
        note=("\n\nThe diagnostic configuration used weight {:.2f} and {} pairs per stem. "
              "Of {} baseline flagged pair instances, it added {} and recovered {} with a correct crossing partner."
              .format(*diagnostic["config"],support["total"],support["decoded"],support["verified"]))
        (out/"REPORT.md").write_text(intro+table(sweep)+conclusion+note+"\n")
        print(json.dumps(result),flush=True)
        if args.dispatch and candidate:
            submit_stage(args.root,"confirmation","confirm")
        return

    selection=json.loads((out/"selection.json").read_text())
    expected=[CONFIGS[0],selection["candidate"]["config"]]
    mode="confirmation" if args.mode=="confirm" else "transfer"
    manifest,records=load(out/mode)
    assert manifest["configs"]==expected
    assert all(manifest[k]==selection[k] for k in ("checkpoint_sha","gate_sha","split_sha"))
    report=out/"REPORT.md"
    if args.mode=="confirm":
        assert len(records)==2818 and sum(r["pk"] for r in records)==217
        cal=json.loads((out/"calibration/manifest.json").read_text())
        assert set(manifest["ids"]).isdisjoint(cal["ids"])
        results=scores(records,expected)
        status="PASS" if eligible(results[1],results[0]) else "RETAIN_BASELINE"
        ci=intervals(records,0,1)
        atomic(out/"confirmation.json",dict(status=status,scores=results,intervals=ci,examples=examples(records,1)))
        save_tiers(out,"confirmation",records,expected)
        text=report.read_text().split("\n## Confirmation")[0]
        report.write_text(text+"\n## Confirmation\n\n"+table(results)+
                          "\n\nDecision **{}**. Paired 95% interval for verified pseudoknot F1 change [{:+.4f}, {:+.4f}].\n"
                          .format(status,*ci["verified_delta"]))
        print(status,results,ci,flush=True)
        if args.dispatch and status=="PASS":
            submit_stage(args.root,"transfer","finish")
    else:
        groups={}
        for panel in sorted({r["panel"] for r in records}):
            group=[r for r in records if r["panel"]==panel and (not panel.startswith("T") or r["reference_nonempty"])]
            groups[panel]=scores(group,expected)
        atomic(out/"transfer.json",dict(metrics=groups,exclusions=manifest["exclusions"],
                                       weeks_comparators=manifest["weeks_comparators"]))
        text=report.read_text().split("\n## Frozen transfer")[0]
        for panel,items in groups.items():
            text+="\n\n### "+panel+"\n\n"+table(items)
        report.write_text(text+"\n\nTransfer panels were previously inspected.\n")
        print(json.dumps(groups),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("smoke","calibration","select","confirmation","confirm","transfer","finish"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--dispatch",action="store_true")
    args=cli.parse_args()
    if args.mode in {"smoke","calibration","confirmation","transfer"}:
        inference(args,analysis=ANALYSIS,configs=CONFIGS,rescue=rescue_pairs)
    else:
        evaluate(args)
