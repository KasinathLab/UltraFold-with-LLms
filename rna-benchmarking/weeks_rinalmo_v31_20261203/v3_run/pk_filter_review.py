"""Rescore saved stem filters on old validation and attribute the blind failure."""
import gzip
import hashlib
import json
from pathlib import Path

from decode import crossing_events
from pk_audit import atomic, group_half, metrics, rows
from pk_consensus import read_batch_archive
from pk_long_stem_filter import filter_stems
from pk_matched import improved
from pk_select import summarize

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/"pk_filter_review_v1"
OPTIONS=(1,2,3,5)


def rescore(part,labels):
    manifest,data=read_batch_archive(ROOT/"pk_prune_rescue_v1/per_rna_results.tar.gz",part)
    index=manifest["configs"].index([.25,3,.9])
    result=[]
    for rid,saved in data.items():
        row=labels[rid]
        assert group_half(row["split_group"])==int(part=="confirmation")
        predicted=set(map(tuple,saved["predictions"][index])) if part=="confirmation" else None
        if predicted is None:
            baseline=BASELINES[rid]
            predicted=(baseline-set(map(tuple,saved["removed_pairs"][index])))|set(map(tuple,saved["added_pairs"][index]))
        observed=row.get("label_mask","1"*row["length"])
        gold={tuple(p) for p in row["pairs"] if all(observed[i]=="1" for i in p)}
        events=crossing_events(gold)
        assert metrics(predicted,gold,events,crossing_events)==saved["scores"][index]
        scores=[metrics(filter_stems(predicted,n),gold,events,crossing_events) for n in OPTIONS]
        result.append(dict(id=rid,group=row["split_group"],pk=bool(events),tier=row["tier"],scores=scores))
    return manifest,result


def table(summary):
    lines=["| Required pairs | Whole F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|"]
    for row in summary:
        lines.append("| {} | {:.4f} | {:.4f} | {:.2%} |".format(
            row["minimum"],row["whole"],row["verified"],row["false_pk_rate"]))
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    labels={r["id"]:r for r in rows(ROOT/"v3_candidate/validation.jsonl.gz")}
    manifest,cal=rescore("calibration",labels)
    assert len(cal)==3124 and sum(r["pk"] for r in cal)==217
    summary=[dict(minimum=n,**summarize(cal,i)) for i,n in enumerate(OPTIONS)]
    choices=[r for r in summary[1:] if improved(r,summary[0])]
    winner=max(choices,key=lambda r:(r["verified"],r["whole"],-r["false_pk_rate"])) if choices else None
    decision=dict(status="LOCKED" if winner else "RETAIN_PRUNE_RESCUE",calibration=summary,candidate=winner,
                  source_sha=hashlib.sha256((ROOT/"pk_prune_rescue_v1/per_rna_results.tar.gz").read_bytes()).hexdigest())
    text=["# Stem-filter review","",
          "The previously tried filters requiring two, three, or five participating pairs were scored on the "
          "old Broader calibration panel. The positive long panel was used only to explain the fixed five-pair failure.","",
          table(summary)]
    if winner:
        _,confirm=rescore("confirmation",labels)
        k=OPTIONS.index(winner["minimum"])
        scores=[dict(minimum=OPTIONS[i],**summarize(confirm,i)) for i in (0,k)]
        decision["confirmation"]=dict(status="PASS" if improved(scores[1],scores[0]) else "RETAIN_PRUNE_RESCUE",scores=scores)
        text.extend(["","## Previously used confirmation panel","",table(scores)])
    else:
        text.extend(["","No filter improved all three calibration metrics. No alternative was selected for a new transfer test."])

    path=ROOT/"pk_long_filter_blind_v1"
    refs={r["id"]:r for r in rows(path/"screened.jsonl.gz")}
    records=json.loads((path/"per_rna.json").read_text())
    removed_correct=removed_wrong=removed_pk=0
    lost_arms=0
    for r in records:
        base,filtered=({tuple(p) for p in s} for s in r["predictions"])
        row=refs[r["id"]]
        gold={tuple(p) for p in row["pairs"] if all(row["score_mask"][i]=="1" for i in p)}
        removed=base-filtered
        participants={p for event in crossing_events(gold) for p in event}
        before={p for event in crossing_events(base)&crossing_events(gold) for p in event}
        after={p for event in crossing_events(filtered)&crossing_events(gold) for p in event}
        removed_correct+=len(removed&gold)
        removed_wrong+=len(removed-gold)
        removed_pk+=len(removed&participants)
        lost_arms+=len(before-after)
    decision["five_pair_blind_failure"]=dict(removed_correct_pairs=removed_correct,removed_nonreference_pairs=removed_wrong,
            removed_reference_crossing_participants=removed_pk,lost_verified_participants=lost_arms,n=len(records))
    text.extend(["","## Five-pair failure on the 17 long positives","",
        "The filter removed {} reference pairs and {} nonreference pairs. It removed {} reference crossing "
        "participants, and {} previously verified participants lost their crossing context."
        .format(removed_correct,removed_wrong,removed_pk,lost_arms),
        "The removal rule ranks contiguous stems by length and can discard a short correct crossing arm. "
        "Additional whole-stem pruning needs stronger discriminative evidence.",
        "The 17-RNA panel is now inspected and must stay out of future tuning."])
    atomic(OUT/"RESULTS.json",decision)
    (OUT/"REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(text))


if __name__=="__main__":
    with gzip.open(ROOT/"pk_consensus_hybrid_v1/frozen_baseline_validation.json.gz","rt") as f:
        BASELINES={r["id"]:set(map(tuple,r["predicted_pairs"])) for r in json.load(f)["records"]}
    main()
