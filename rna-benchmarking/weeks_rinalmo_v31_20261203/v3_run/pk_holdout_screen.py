"""Freeze an overlap-screened, previously unscored diagnostic 3D panel."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType

from pk_audit import atomic, rows

BASE=Path(__file__).resolve().parent.parent
OUT=BASE/"pk_consensus_hybrid_v1/holdout_source"
BENCH=BASE.parent
VIRAL=re.compile(r"virus|viral|viroid|phage|satellite rna|sars.?cov|hiv.?1|influenza|coronavirus|norovirus|(?:^|_)hcv(?:_|$)|(?:^|_)iav(?:_|$)|(?:^|_)mnv(?:_|$)|(?:^|_)pedv(?:_|$)",re.I)
PDB=re.compile(r"(?:pdb:|^)([0-9][a-z0-9]{3})(?=$|[_:./])",re.I)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contexts(row):
    parts=[str(row.get(k,"")) for k in ("source_record_id","source_id","annotation_id","test_id")]
    parts.extend(row.get("context_keys",[]))
    return {m.group(1).lower() for part in parts for m in PDB.finditer(part)}


def normalize(seq):
    return seq.upper().replace("T","U")


def main():
    from ahocorasick import Automaton
    tool=Path(sys.argv[1])
    os.environ["NUMBA_CPU_NAME"]="generic"
    os.environ["NUMBA_CACHE_DIR"]=sys.argv[2]
    os.environ["NUMBA_NUM_THREADS"]="8"
    common=ModuleType("common")
    common.thread_cap=lambda:8
    sys.modules["common"]=common
    sys.path.insert(0,str(tool))
    from r2driver_qc import rule2

    manifest=json.loads((OUT/"freeze_manifest.json").read_text())
    original=OUT/"test_extra.jsonl.gz"
    assert sha(original)==manifest["outputs"]["data_diagnostics/test_extra.jsonl.gz"]["sha256"]
    family_table=BASE/"v3_source/05_summaries/rfam_family_table.tsv"
    with family_table.open() as f:
        viral={r["rfam_acc"] for r in csv.DictReader(f,delimiter="\t")
               if VIRAL.search(r["type"]+" "+r["rfam_id"])}
    strict=BENCH/"george_v31_review_20261201/19_training_v3_1/data"
    sources=[BASE/"v3_candidate/train.jsonl.gz",BASE/"v3_candidate/validation.jsonl.gz",
             strict/"train.jsonl.gz",strict/"validation.jsonl.gz",strict/"test.jsonl.gz"]
    known_panels=[BENCH/"four_method_input_comparison_20261006_v1/panels/weeks.json",
                  BENCH/"independent_pk_benchmark_20261116_v1/benchmark.json"]
    protected={}
    pdb=set()
    split_groups=set()
    for path in sources+known_panels:
        panel=rows(path) if path.suffix==".gz" else json.loads(path.read_text())
        for row in panel:
            sequence=normalize(row["sequence"])
            protected.setdefault(sequence,row["id"])
            pdb.update(contexts(row))
            if row.get("split_group"):
                split_groups.add(row["split_group"])
    labels=list(rows(original))
    reasons={}
    eligible=[]
    for r in labels:
        rid=r["id"]
        seq=r["sequence"]
        fields=" ".join(map(str,[r.get(k,"") for k in ("named_families","source_id","evidence_detail")]))
        if VIRAL.search(fields) or viral.intersection(r["family_ids"]):
            reasons[rid]="viral_annotation"
        elif not 30<=len(seq)<=3000 or set(seq)-set("ACGU") or "1" not in r["score_mask"]:
            reasons[rid]="unscorable_or_unsupported"
        elif seq in protected:
            reasons[rid]="exact_overlap"
        elif contexts(r)&pdb:
            reasons[rid]="shared_pdb"
        elif r.get("split_group") and r["split_group"] in split_groups:
            reasons[rid]="shared_split_group"
        else:
            eligible.append(r)
    queries=[r["sequence"] for r in eligible]
    assert len(queries)==len(set(queries))
    matcher=Automaton()
    for i,q in enumerate(queries):
        matcher.add_word(q,i)
    matcher.make_automaton()
    for seq in protected:
        for _,i in matcher.iter(seq):
            reasons[eligible[i]["id"]]="containment"
    prefixes=defaultdict(list)
    for i,q in enumerate(queries):
        if eligible[i]["id"] in reasons:
            continue
        for j in range(len(q)-29):
            prefixes[q[j:j+30]].append(i)
    for seq in protected:
        if len(seq)<30:
            continue
        for i in prefixes.get(seq[:30],[]):
            if seq in queries[i]:
                reasons[eligible[i]["id"]]="containment"
    candidates=[r for r in eligible if r["id"] not in reasons]
    print("Before exact similarity",len(candidates),"of",len(labels),Counter(reasons.values()),flush=True)
    # Use the release's exact forward 80%-identity/80%-coverage search.
    # Non-ACGU protectors are handled as wildcard matches conservatively.
    hits_stats,hits=rule2([r["sequence"] for r in candidates],list(protected),True,
                        lambda msg:print(msg,flush=True),block_units=50000,tag="3D extras")
    assert hits_stats["bad_witnesses"]==0
    for h in hits:
        if h["status"]!=0:
            reasons[candidates[h["qi"]]["id"]]="80_80_overlap" if h["status"]==1 else "undecided_similarity"
    chosen=[r for r in labels if r["id"] not in reasons]
    path=OUT/"screened.jsonl.gz"
    with gzip.open(path,"wt") as f:
        for r in chosen:
            f.write(json.dumps(r,separators=(",",":"))+"\n")
    receipt=dict(status="PASS",source_sha256=sha(original),panel_sha256=sha(path),original=len(labels),
                 protected=len(protected),accepted=len(chosen),
                 scored_reference_pair_rows=sum(r["scored_pair_count"]>0 for r in chosen),
                 by_set=dict(Counter(r["test_set"] for r in chosen)),
                 exclusion_counts=dict(Counter(reasons.values())),exclusions=reasons,
                 search=hits_stats,inputs={p.name+":"+str(i):sha(p) for i,p in enumerate(sources+known_panels)},
                 tool_hashes={f:sha(tool/f) for f in ("r2driver_qc.py","r2kern_qc.py")})
    atomic(OUT/"screen.json",receipt)
    print({k:v for k,v in receipt.items() if k not in ("exclusions","inputs")},flush=True)


if __name__=="__main__":
    main()
