"""Direct-physics and neural controls on identical cached RNAs and masks."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import sys

import numpy as np

from pk_audit import atomic, metrics, rows
from pk_select import summarize
from pk_weight import intervals

ANALYSIS="analysis/pk_physics_control_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(root):
    sys.path.insert(0,str(Path("/scratch/alpine/vemu9934/spyder-fold/fresh_start_20261107_v1/project/rna-benchmarking/pseudoknot_decode_20261102_v1")))
    from decode import decode,crossing_events
    out=root/ANALYSIS
    out.mkdir(parents=True,exist_ok=True)
    labels=("Direct RNAstructure","Original RiNALMo","Prune + rescue")
    results={}
    text=["# Matched direct-physics controls","",
          "Greedy decoding at 0.50, minimum pair separation 4. All methods use identical RNet inputs, "
          "RNAstructure matrices and observed-position masks. These panels were already inspected."]
    for name,folder,n in (("Screened 3D extras","pk_fresh_3d_v1",299),
                           ("Long 3D positives","pk_long_filter_blind_v1",17)):
        source=root/"analysis"/folder
        screen=json.loads((source/"screen.json").read_text())
        panel=source/"screened.jsonl.gz"
        assert digest(panel)==screen["panel_sha256"]
        feature=json.loads((source/"features.json").read_text())
        assert feature["status"]=="PASS" and feature["panel_sha256"]==screen["panel_sha256"]
        frozen=json.loads((source/"per_rna.json").read_text())
        indexed={r["id"]:r for r in frozen}
        records=[]
        for row in rows(panel):
            rid=row["id"]
            path=source/"features/inputs"/rid[4:6]/(rid+".npz")
            assert digest(path)==feature["entries"][rid]
            with np.load(path,allow_pickle=False) as data:
                assert data["sequence_id"].item()==rid
                matrix=np.zeros((row["length"],row["length"]),dtype=np.float16)
                i,j,p=data["i"],data["j"],data["p"]
                matrix[i,j]=matrix[j,i]=p
            mask=np.array([x=="1" for x in row["score_mask"]])
            matrix[~mask,:]=matrix[:,~mask]=0
            prior=decode(matrix,threshold=.5,min_separation=4,method="greedy")
            gold={(i,j) for i,j in row["pairs"] if mask[i] and mask[j]}
            assert len(gold)==row["scored_pair_count"]
            neural=indexed[rid]["predictions"]
            candidates=[prior]+[set(map(tuple,x)) for x in neural[:2]] if n==299 else [prior,set(map(tuple,neural[0]))]
            names=labels if n==299 else (labels[0],labels[2])
            scores=[metrics(ps,gold,crossing_events(gold),crossing_events) for ps in candidates]
            expected=indexed[rid]["scores"][:2] if n==299 else [indexed[rid]["scores"][0]]
            assert scores[1:]==expected
            records.append(dict(id=rid,group=indexed[rid]["group"],pk=bool(crossing_events(gold)),
                                paired=bool(gold),tier=indexed[rid]["tier"],scores=scores))
        assert len(records)==n and len(set(r["id"] for r in records))==n
        paired=[r for r in records if r["paired"]]
        tables=[dict(model=model,paired_structure_f1=summarize(paired,i)["whole"],**summarize(records,i))
                for i,model in enumerate(names)]
        cis={}
        for k,model in enumerate(names[1:],1):
            delta=intervals(records,0,k)
            groups=defaultdict(lambda:[0.,0])
            for r in paired:
                groups[r["group"]][0]+=r["scores"][k][0]-r["scores"][0][0]
                groups[r["group"]][1]+=1
            stats=list(groups.values())
            rng=Random(20261207)
            draws=[]
            for _ in range(2000):
                sample=rng.choices(stats,k=len(stats))
                draws.append(sum(v[0] for v in sample)/sum(v[1] for v in sample))
            delta["paired_structure_delta"]=[sorted(draws)[int(q*(len(draws)-1))] for q in (.025,.975)]
            cis[model]=delta
        results[name]=dict(panel_sha256=screen["panel_sha256"],tables=tables,intervals=cis,records=records)
        text.extend(["","## "+name,"","| Method | Structure F1 | Verified pseudoknot F1 | False calls |",
                     "|---|---:|---:|---:|"])
        for s in tables:
            f="—" if s["false_pk_rate"] is None else "%.2f%%" % (100*s["false_pk_rate"])
            text.append("| {} | {:.4f} | {:.4f} | {} |".format(s["model"],s["paired_structure_f1"],s["verified"],f))
    atomic(out/"RESULTS.json",results)
    text.extend(["","Structure F1 uses RNAs with scored reference pairs. The long positive-only panel "
                  "cannot measure RNA-level false calls. Group bootstrap intervals are in RESULTS.json.",
                  "RNAstructure's native ensemble contains nested structures, while its marginal probabilities "
                  "can still assign support to pairs that cross when decoded together."])
    (out/"REPORT.md").write_text("\n".join(text)+"\n")
    print("\n".join(text),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)
