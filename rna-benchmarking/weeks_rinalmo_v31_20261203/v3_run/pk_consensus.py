"""Compare a frozen two-checkpoint crossing-stem consensus using saved predictions."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from decode import crossing_events
from pk_audit import atomic, group_half, metrics, rows
from pk_matched import improved
from pk_select import summarize
from pk_weight import intervals

BASE=Path(__file__).resolve().parent.parent
PRUNE=BASE/"pk_prune_rescue_v1/per_rna_results.tar.gz"
TRAINED=BASE/"pk_matched_training_v2/per_rna_results.tar.gz"
OUTPUT=BASE/"pk_consensus_hybrid_v1"
PRUNE_CONFIG=[.25,3,.90]
CANDIDATES=[(removal,hits) for removal in ("agreement","prune") for hits in (1,2)]
BASELINES=["original","prune_rescue","crossing_loss"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_batch_archive(path,part):
    with tarfile.open(path) as archive:
        def read(name):
            return json.load(archive.extractfile(name))
        manifest=read(part+"/manifest.json")
        receipt=read(part+"/complete.json")
        files=sorted(m.name for m in archive.getmembers()
                     if m.name.startswith(part+"/") and m.name.split("/")[-1][:5].isdigit())
        records=[record for name in files for record in read(name)]
    assert manifest["checkpoint_sha"]==receipt["checkpoint_sha"]
    assert [r["id"] for r in records]==manifest["ids"] and len(records)==receipt["rows"]
    return manifest,{r["id"]:r for r in records}


def stems(pairs):
    lookup={}
    for i,j in sorted(pairs):
        if (i-1,j+1) in pairs:
            continue
        stem=[]
        while (i,j) in pairs:
            stem.append((i,j))
            i+=1
            j-=1
        cluster=frozenset(stem)
        for edge in stem:
            lookup[edge]=cluster
    return lookup


def hybrid(base,added,removed,trained,rule):
    removal,hits=rule
    retained=base-({edge for edge in removed if edge not in trained} if removal=="agreement" else removed)
    used={i for edge in retained for i in edge}
    eligible={edge for edge in added if used.isdisjoint(edge)}
    if not eligible:
        return retained
    temporary=retained|eligible
    lookup=stems(temporary)
    verified_stems={stem for stem in set(lookup.values()) if len(stem)>=3 and len(stem&trained)>=hits}
    rescued=set()
    for a,b in crossing_events(temporary):
        left,right=lookup[a],lookup[b]
        if left!=right and left in verified_stems and right in verified_stems:
            rescued.update(left|right)
    result=retained|(rescued&eligible)
    assert len({p for edge in result for p in edge})==2*len(result)
    return result


def inputs(split):
    prefix={"calibration":"runs/crossing/calibration_8192","confirmation":"runs/crossing/confirmation","transfer":"transfer"}[split]
    mp,prune=read_batch_archive(PRUNE,split)
    mt,trained=read_batch_archive(TRAINED,prefix)
    assert set(prune)==set(trained)
    chosen=json.loads((BASE/"pk_matched_training_v2/selection.json").read_text())
    assert mt["checkpoint_sha"]==chosen["candidate"]["checkpoint_sha"]
    assert mp["checkpoint_sha"]==chosen["initial_sha"]
    if split=="transfer":
        strict=BASE.parent/"george_v31_review_20261201/19_training_v3_1/data/test.jsonl.gz"
        weeks=BASE.parent/"four_method_input_comparison_20261006_v1/panels/weeks.json"
        labels={r["id"]:r for r in rows(strict)}
        labels.update({r["id"]:r for r in json.loads(weeks.read_text()) if "virus" not in r["id"].lower()})
        frozen={rid:r["predictions"][0] for rid,r in prune.items()}
        assert sha(weeks)==mp["weeks_sha"]
    else:
        path=BASE/"v3_candidate/validation.jsonl.gz"
        assert sha(path)==mp["split_sha"]
        labels={r["id"]:r for r in rows(path)}
        half=int(split=="confirmation")
        assert set(prune)=={rid for rid,r in labels.items() if group_half(r["split_group"])==half}
        if split=="confirmation":
            frozen={rid:r["predictions"][0] for rid,r in prune.items()}
        else:
            data=gzip.decompress((OUTPUT/"frozen_baseline_validation.json.gz").read_bytes())
            assert hashlib.sha256(data).hexdigest()==mp["saved_val_sha"]
            frozen={r["id"]:r["predicted_pairs"] for r in json.loads(data)["records"]}
    index=mp["configs"].index(PRUNE_CONFIG)
    for rid,p in prune.items():
        r=labels[rid]
        mask=r.get("score_mask",r.get("label_mask"))
        gold={tuple(edge) for edge in r["pairs"] if mask is None or all(mask[x]=="1" for x in edge)}
        base=set(map(tuple,frozen[rid]))
        # Validation snapshots store pairs directly. Transfer stores one list per configuration.
        new=set(map(tuple,trained[rid]["predictions"][0] if split=="transfer" else trained[rid]["pairs"]))
        added=set(map(tuple,p["added_pairs"][index]))
        removed=set(map(tuple,p["removed_pairs"][index]))
        assert removed<=base and not added&base
        if mask is not None:
            assert all(mask[x]=="1" for edge in base|new|added for x in edge)
        ge=crossing_events(gold)
        assert metrics(base,gold,ge,crossing_events)==p["scores"][0]
        assert metrics(new,gold,ge,crossing_events)==trained[rid]["scores"][0]
        yield rid,r,p,base,new,added,removed,gold,ge


def evaluate(split,rules):
    result=[]
    for rid,row,prune,base,new,added,removed,gold,ge in inputs(split):
        pruned=(base-removed)|added
        methods=[base,pruned,new]+[hybrid(base,added,removed,new,rule) for rule in rules]
        result.append(dict(id=rid,group=prune["group"],panel=prune["panel"],tier=prune["tier"],pk=bool(ge),
                           reference_nonempty=bool(gold),scores=[metrics(p,gold,ge,crossing_events) for p in methods],
                           changes=[dict(added=sorted(p-base),removed=sorted(base-p)) for p in methods[1:]]))
    return result


def summarize_panel(records,names,paired_structure=False):
    positive=[r for r in records if r["reference_nonempty"]]
    out={}
    for i,name in enumerate(names):
        result=summarize(records,i)
        if paired_structure:
            result["whole"]=summarize(positive,i)["whole"]
            result["structure_rnas"]=len(positive)
        out[name]=result
    return out


def name(rule):
    return "{}_{}_trained_pairs_per_stem".format(*rule)


def score_table(table):
    lines=["| Model | Structure F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|"]
    lines.extend("| {} | {:.4f} | {:.4f} | {:.2%} |".format(k,v["whole"],v["verified"],v["false_pk_rate"])
                 for k,v in table.items())
    return "\n".join(lines)


def save_records(split,records,names):
    with gzip.open(OUTPUT/(split+"_per_rna.jsonl.gz"),"wt") as out:
        out.write(json.dumps({"configuration_order":names})+"\n")
        for row in records:
            out.write(json.dumps(row,separators=(",",":"))+"\n")


def main():
    calibration=evaluate("calibration",CANDIDATES)
    assert len(calibration)==3124 and sum(r["pk"] for r in calibration)==217
    names=BASELINES+[name(r) for r in CANDIDATES]
    scores=summarize_panel(calibration,names)
    base=scores["original"]
    feasible=[r for r in CANDIDATES if improved(scores[name(r)],base)]
    winner=max(feasible,key=lambda r:(scores[name(r)]["verified"],scores[name(r)]["whole"],
                                      -scores[name(r)]["false_pk_rate"],r[1],r[0]=="agreement")) if feasible else None
    selection=dict(status="LOCKED" if winner else "RETAIN_BASELINE",rule=winner,calibration=scores,
                   sources_sha256={"prune":sha(PRUNE),"trained":sha(TRAINED)})
    atomic(OUTPUT/"selection.json",selection)
    save_records("calibration",calibration,names)
    with (OUTPUT/"calibration.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t")
        writer.writerow(["model","whole_structure_f1","verified_pseudoknot_f1","false_call_rate"])
        for label,s in scores.items():
            writer.writerow([label,s["whole"],s["verified"],s["false_pk_rate"]])
    text=("# Frozen RiNALMo consensus experiment\n\n"
          "The default fold is full-physics RiNALMo. Candidate additions come from the locked pruning-and-rescue "
          "run and require exact support within both crossing stems from the crossing-loss checkpoint. "
          "The two pruning policies remove either all pairs flagged by the original pruning rule or only its "
          "pairs absent from the trained checkpoint. No labels are used in prediction.\n\n"
          "## Calibration\n\n"+score_table(scores)+"\n")
    if winner is not None:
        selected=name(winner)
        names=BASELINES+[selected]
        confirmation=evaluate("confirmation",[winner])
        assert len(confirmation)==2818 and sum(r["pk"] for r in confirmation)==217
        assert {r["group"] for r in calibration}.isdisjoint({r["group"] for r in confirmation})
        confirm=summarize_panel(confirmation,names)
        ok=improved(confirm[selected],confirm["original"])
        ci=intervals(confirmation,0,3)
        atomic(OUTPUT/"confirmation.json",dict(status="PASS" if ok else "RETAIN_BASELINE",candidate=selected,scores=confirm,intervals=ci))
        save_records("confirmation",confirmation,names)
        text+="\n## Confirmation\n\n"+score_table(confirm)+"\n"
        text+="\nLocked candidate **{}**. Verified pseudoknot F1 paired 95% interval [{:+.4f}, {:+.4f}].\n".format(
            selected,*ci["verified_delta"])
        if ok:
            data=evaluate("transfer",[winner])
            assert len(data)==279
            save_records("transfer",data,names)
            transfer={}
            for panel in sorted({r["panel"] for r in data}):
                subset=[r for r in data if r["panel"]==panel]
                table=summarize_panel(subset,names,panel in ("T1","T2"))
                transfer[panel]=dict(scores=table,improved=improved(table[selected],table["original"]))
                text+="\n### "+panel+"\n\n"+score_table(table)+"\n"
            atomic(OUTPUT/"transfer.json",transfer)
            text+="\nTransfer panels were previously inspected. T1/T2 structure F1 uses paired, scored references.\n"
        else:
            text+="\nConfirmation failed the all-three rule. Transfer panels stayed closed for the hybrid.\n"
    else:
        text+="\nNo hybrid improved every calibration metric. Later panels stayed closed.\n"
    (OUTPUT/"REPORT.md").write_text(text)
    print(text)


if __name__=="__main__":
    main()
