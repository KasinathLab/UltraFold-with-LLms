"""Screen the RCSB candidate supply before downloading or scoring coordinates."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from types import ModuleType
import urllib.error
import urllib.parse
import urllib.request

from pk_audit import atomic, rows
from pk_holdout_screen import BASE, BENCH, VIRAL, contexts, normalize, sha

SINCE="2026-08-01"
OUT=BASE/"pk_blind_3d_v2"
SEARCH="https://search.rcsb.org/rcsbsearch/v2/query"


def get_json(url):
    with urllib.request.urlopen(url,timeout=25) as f:
        return json.load(f)


def query(since,min_length):
    def term(attr, op, value):
        return dict(type="terminal",service="text",parameters=dict(attribute=attr,operator=op,value=value))
    return dict(query=dict(type="group",logical_operator="and",nodes=[
        term("entity_poly.rcsb_entity_polymer_type","exact_match","RNA"),
        term("entity_poly.rcsb_sample_sequence_length","greater_or_equal",min_length),
        term("entity_poly.rcsb_sample_sequence_length","less_or_equal",3000),
        term("rcsb_entry_info.resolution_combined","less_or_equal",4.0),
        term("rcsb_accession_info.initial_release_date","greater_or_equal",since)]),
        return_type="polymer_entity",request_options=dict(return_all_hits=True))


def metadata(item):
    url="https://data.rcsb.org/rest/v1/core/polymer_entity/"+item.replace("_","/")
    target=OUT/"metadata"/(item+".json")
    try:
        if target.exists():
            value=json.loads(target.read_text())
        else:
            value=get_json(url)
            atomic(target,value)
    except (urllib.error.URLError,TimeoutError,ValueError):
        return None,"metadata_unavailable"
    sources=value.get("rcsb_entity_source_organism",[])
    labels=value.get("rcsb_polymer_entity",{}).get("pdbx_description","")
    if (not sources or any(not any(str(t["id"])=="131567" for t in r.get("taxonomy_lineage",[])) for r in sources)
            or VIRAL.search(labels+" "+json.dumps(sources))):
        return None,"noncellular_or_unverified_source"
    p=value["entity_poly"]
    sequence="".join(p["pdbx_seq_one_letter_code_can"].split())
    if not 30<=len(sequence)<=3000 or set(sequence)-set("ACGU"):
        return None,"unsupported_sequence"
    c=value["rcsb_polymer_entity_container_identifiers"]
    return dict(entity=item,sequence=sequence,length=len(sequence),pdb=c["entry_id"].lower(),
                chains=c["asym_ids"],auth_chains=c["auth_asym_ids"],metadata_sha=sha(target)),None


def main(args):
    global OUT
    OUT=args.out
    from ahocorasick import Automaton
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"metadata").mkdir(exist_ok=True)
    os.environ["NUMBA_CPU_NAME"]="generic"
    os.environ["NUMBA_CACHE_DIR"]=str(args.cache)
    os.environ["NUMBA_NUM_THREADS"]="8"
    common=ModuleType("common")
    common.thread_cap=lambda:8
    sys.modules["common"]=common
    sys.path.insert(0,str(args.tool))
    from r2driver_qc import rule2
    request=query(args.since,args.min_length)
    raw=get_json(SEARCH+"?"+urllib.parse.urlencode({"json":json.dumps(request,separators=(",",":"))}))
    items=sorted(r["identifier"] for r in raw["result_set"])
    assert len(items)==raw["total_count"]
    atomic(OUT/"query.json",dict(query=request,total=len(items)))
    with ThreadPoolExecutor(max_workers=8) as p:
        found=list(p.map(metadata,items))
    rejected=Counter(reason for _,reason in found if reason)
    found=[value for value,reason in found if reason is None]
    print("Known cellular provenance",len(found),"of",len(items),dict(rejected),flush=True)

    v31=BENCH/"george_v31_review_20261201/19_training_v3_1/data"
    sources=[BASE/"v3_candidate/train.jsonl.gz",BASE/"v3_candidate/validation.jsonl.gz",
             v31/"train.jsonl.gz",v31/"validation.jsonl.gz",v31/"test.jsonl.gz",
             BASE/"pk_consensus_hybrid_v1/holdout_source/screened.jsonl.gz",
             BENCH/"four_method_input_comparison_20261006_v1/panels/weeks.json",
             BENCH/"independent_pk_benchmark_20261116_v1/benchmark.json"]
    protected=set()
    pdb=set()
    for path in sources:
        data=rows(path) if path.suffix==".gz" else json.loads(path.read_text())
        for row in data:
            protected.add(normalize(row["sequence"]))
            pdb.update(contexts(row))

    unique={}
    for item in found:
        seq=item["sequence"]
        if seq in protected:
            rejected["exact_exposure"]+=1
        elif item["pdb"] in pdb:
            rejected["shared_pdb"]+=1
        elif seq in unique:
            rejected["duplicate_candidate_sequence"]+=1
        else:
            unique[seq]=item
    queries=sorted(unique)
    targets=sorted(protected)
    excluded=set()
    automaton=Automaton()
    for i,q in enumerate(queries):
        automaton.add_word(q,i)
    automaton.make_automaton()
    for t in targets:
        excluded.update(i for _,i in automaton.iter(t))
    prefixes=defaultdict(set)
    for i,q in enumerate(queries):
        if i not in excluded:
            for j in range(len(q)-29):
                prefixes[q[j:j+30]].add(i)
    for t in targets:
        if len(t)>=30:
            excluded.update(i for i in prefixes.get(t[:30],()) if t in queries[i])
    rejected["containment"]+=len(excluded)
    kept=[q for i,q in enumerate(queries) if i not in excluded]
    print("Before exact similarity",len(kept),dict(rejected),flush=True)
    stats,hits=rule2(kept,targets,True,lambda x:print(x,flush=True),block_units=30000,tag="RCSB blind supply")
    assert stats["bad_witnesses"]==0
    excluded={h["qi"] for h in hits if h["status"]!=0}
    rejected["80_80_or_undecided"]+=len(excluded)
    candidates=[unique[q] for j,q in enumerate(kept) if j not in excluded]
    candidates.sort(key=lambda r:(-r["length"],r["entity"]))
    result=dict(status="COORDINATE_REVIEW_PENDING",raw_entities=len(items),screened_candidates=len(candidates),
                longer_than_600=sum(x["length"]>600 for x in candidates),
                longer_than_1022=sum(x["length"]>1022 for x in candidates),
                exact_screen=stats,exclusions=dict(rejected),exposure_hashes=[sha(p) for p in sources],
                sources=[SEARCH,"https://data.rcsb.org/"],candidate_metadata=candidates)
    atomic(OUT/"inventory.json",result)
    print({k:v for k,v in result.items() if k not in {"candidate_metadata","exposure_hashes"}},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tool",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--since",default=SINCE)
    p.add_argument("--min-length",type=int,default=30)
    p.add_argument("--out",type=Path,default=OUT)
    main(p.parse_args())
