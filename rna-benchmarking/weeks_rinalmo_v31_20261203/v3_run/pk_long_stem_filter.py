"""Diagnostic stem-level filtering of saved long-RNA folds."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from decode import crossing_events
from pk_audit import atomic, metrics, rows
from pk_consensus import stems
from pk_select import summarize

RUN=Path(__file__).resolve().parent.parent
OUT=RUN/"pk_cross_window_v1"
SETTINGS=(1,2,3,5,None)


def filter_stems(pairs,minimum):
    if minimum==1:
        return pairs
    by_pair=stems(pairs)
    clusters=sorted(set(by_pair.values()), key=lambda s:(-len(s),min(s)))
    ids={s:i for i,s in enumerate(clusters)}
    crossing=defaultdict(lambda:[set(),set()])
    for a,b in crossing_events(pairs):
        first,second=ids[by_pair[a]],ids[by_pair[b]]
        if first==second:
            continue
        if first>second:
            first,second=second,first
            a,b=b,a
        supports=crossing[first,second]
        supports[0].add(a)
        supports[1].add(b)

    selected=[]
    for i,cluster in enumerate(clusters):
        if any(
            (j,i) in crossing and
            (minimum is None or min(map(len,crossing[j,i]))<minimum)
            for j in selected
        ):
            continue
        selected.append(i)
    result={p for i in selected for p in clusters[i]}
    assert result<=pairs
    if minimum is None:
        assert not crossing_events(result)
    return result


def main():
    q=RUN.parent
    run=json.loads((OUT/"RESULTS.json").read_text())
    paths={"Weeks_measured":[q/"four_method_input_comparison_20261006_v1/panels/weeks.json"],
           "ArmA_RNet":[q/"george_arm_a_dataset_20261125_v1/data"/(s+".jsonl.gz") for s in ("test","validation")],
           "Broader_RNet_nested":[RUN/"v3_candidate/validation.jsonl.gz"]}
    label={}
    for panel,files in paths.items():
        for path in files:
            records=rows(path) if path.suffix==".gz" else json.loads(path.read_text())
            label.update({(panel,r["id"]):r for r in records if len(r["sequence"])>1022})
    records=[]
    for row in run["rows"]:
        pairs=set(map(tuple,row["baseline_pairs"]))
        gold=set(map(tuple,label[row["panel"],row["id"]]["pairs"]))
        ge=crossing_events(gold)
        alternatives=[filter_stems(pairs,cutoff) for cutoff in SETTINGS]
        scores=[metrics(pred,gold,ge,crossing_events) for pred in alternatives]
        assert scores[0]==row["scores"][0]
        records.append(dict(id=row["id"],panel=row["panel"],scores=scores,pk=bool(ge),
                            removed=[sorted(pairs-alt) for alt in alternatives]))
    result={}
    text=["# Long-RNA stem filtering on saved folds","",
          "Exploratory comparison on the same previously inspected 18 RNAs. "
          "A crossing is retained only if enough distinct pairs participate on both stems. "
          "The longer stem takes priority when a crossing is rejected. No folding inputs or predictions "
          "were generated for the reserved 23-RNA panel."]
    for name in sorted(paths):
        group=[r for r in records if r["panel"]==name]
        tests=[dict(minimum=k,**summarize(group,i)) for i,k in enumerate(SETTINGS)]
        result[name]=tests
        text.extend(["","## "+name,"","| Minimum participating pairs per stem | Whole F1 | Verified PK F1 | False calls |",
                     "|---|---:|---:|---:|"])
        for s in tests:
            pk="—" if s["verified"] is None else "%.4f" % s["verified"]
            false="—" if s["false_pk_rate"] is None else "%.1f%%" % (100*s["false_pk_rate"])
            text.append("| {} | {:.4f} | {} | {} |".format(
                "Nested only" if s["minimum"] is None else s["minimum"],s["whole"],pk,false))
    receipt=dict(status="DIAGNOSTIC",source_sha256=hashlib.sha256((OUT/"RESULTS.json").read_bytes()).hexdigest(),
                 metrics=result,rows=records)
    atomic(OUT/"stem_filter.json",receipt)
    (OUT/"STEM_FILTER.md").write_text("\n".join(text)+"\n")
    print("\n".join(text))


if __name__=="__main__":
    main()
