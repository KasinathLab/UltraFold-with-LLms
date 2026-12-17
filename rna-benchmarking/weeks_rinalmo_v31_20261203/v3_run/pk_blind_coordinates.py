"""Audit screened cellular RNA candidates against mmCIF and FR3D before inference."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType
import urllib.error
import urllib.request

from decode import crossing_events
from pk_audit import atomic
from pk_blind_inventory import OUT
from pk_holdout_screen import sha

ATOMS={b:set(s.split()) for b,s in {
    "A":"N9 C8 N7 C5 C6 N6 N1 C2 N3 C4","G":"N9 C8 N7 C5 C6 O6 N1 C2 N2 N3 C4",
    "C":"N1 C2 O2 N3 C4 N4 C5 C6","U":"N1 C2 O2 N3 C4 O4 C5 C6"}.items()}
CANONICAL={"AU","UA","GC","CG","GU","UG"}


def fetch(url, path, cap):
    if path.exists():
        return path.read_bytes()
    with urllib.request.urlopen(url,timeout=30) as f:
        data=f.read(cap+1)
    if len(data)>cap:
        raise ValueError("Oversized archive")
    path.write_bytes(data)
    return data


def unit(text):
    fields=text.split("|")
    if len(fields)<5 or fields[1]!="1":
        return None
    fields.extend([""]*(9-len(fields)))
    if fields[5] or fields[8] not in ("","1_555"):
        return None
    return fields[2],fields[3],fields[4],fields[7]


def nested_region(observed,gold,minimum_length=250):
    """Find a long-chain region clear of every annotated crossing participant."""
    participating={i for event in crossing_events(gold) for pair in event for i in pair}
    safe=[has_atoms and i not in participating for i,has_atoms in enumerate(observed)]
    candidates=[]
    start=None
    for end,valid in enumerate(safe+[False]):
        if valid and start is None:
            start=end
        if not valid and start is not None:
            if end-start>=minimum_length:
                internal=sorted((i,j) for i,j in gold if start<=i<j<end)
                external={i for a,b in gold for i,j in ((a,b),(b,a)) if start<=i<end and not start<=j<end}
                if len(internal)>=10 and (end-start-len(external))*100 >= 85*(end-start):
                    assert not crossing_events(internal)
                    candidates.append(dict(region_start=start,region_stop=end,
                                           scored_pair_count=len(internal),pairs=internal,
                                           score_mask="".join("1" if start<=i<end and i not in external else "0"
                                                              for i in range(len(observed)))))
            start=None
    return max(candidates,key=lambda c:(c["scored_pair_count"],c["region_stop"]-c["region_start"],-c["region_start"])) if candidates else None


def annotate_group(items,minimum_region=250):
    import gemmi
    pdb=items[0]["pdb"].upper()
    try:
        content=fetch("https://rna.bgsu.edu/rna3dhub/pdb/"+pdb+"/interactions/fr3d/basepairs/csv",
                      OUT/"coordinates"/(pdb+".csv"),10_000_000)
        labels=list(csv.reader(io.StringIO(content.decode("utf-8"))))
        if not labels or any(len(row)!=3 or "|" not in row[0] or "|" not in row[2] for row in labels):
            raise ValueError("Unverified FR3D payload")
        cif=fetch("https://files.rcsb.org/download/"+pdb+".cif.gz",OUT/"coordinates"/(pdb+".cif.gz"),25_000_000)
        block=gemmi.cif.read_string(gzip.decompress(cif).decode()).sole_block()
    except (urllib.error.URLError,TimeoutError,OSError,ValueError,RuntimeError):
        return [(r,None,"annotation_or_coordinate_unavailable",None) for r in items]

    sequences={r[0]:"".join(gemmi.cif.as_string(r[1]).split())
               for r in block.find("_entity_poly.",["entity_id","pdbx_seq_one_letter_code_can"])}
    entity={r[0]:r[1] for r in block.find("_struct_asym.",["id","entity_id"])}
    accepted={chain for data in items for chain in data["chains"]}
    observed=defaultdict(lambda:defaultdict(set))
    mapping=defaultdict(set)
    authors=defaultdict(set)
    cols=["label_asym_id","auth_asym_id","label_seq_id","auth_seq_id","label_comp_id","pdbx_PDB_ins_code",
          "label_atom_id","label_alt_id","occupancy","Cartn_x","Cartn_y","Cartn_z","pdbx_PDB_model_num"]
    def clean(s):
        return "" if s in ("?",".") else gemmi.cif.as_string(s)
    for fields in block.find("_atom_site.",cols):
        if fields[0] not in accepted or fields[12]!="1" or not fields[2].isdigit():
            continue
        chain=fields[0]
        auth,comp,number,insert=map(clean,(fields[1],fields[4],fields[3],fields[5]))
        idx=int(fields[2])-1
        authors[chain].add(auth)
        mapping[(chain,auth,comp,number,insert)].add(idx)
        try:
            if float(fields[8])>0 and all(math.isfinite(float(fields[k])) for k in (9,10,11)):
                observed[(chain,idx)][clean(fields[7])].add(clean(fields[6]))
        except ValueError:
            continue
    pairs=[]
    unusual=set()
    for a,c,b in labels:
        if c!="cWW":
            continue
        left,right=unit(a),unit(b)
        if left is None or right is None:
            for text in (a,b):
                fields=text.split("|")
                if len(fields)>=3 and fields[1]=="1":
                    unusual.add(fields[2])
        else:
            pairs.append((left,right))
    decisions=[]
    for item in items:
        seq=item["sequence"]
        valid=[]
        regions=[]
        rejected_stage=[]
        for chain in sorted(item["chains"]):
            if sequences.get(entity.get(chain))!=seq or len(authors[chain])!=1:
                rejected_stage.append((0,"chain_sequence_mapping"))
                continue
            auth=next(iter(authors[chain]))
            if auth in unusual or sum(auth in names for names in authors.values())!=1:
                rejected_stage.append((1,"ambiguous_chain_or_symmetry"))
                continue
            mask=[]
            for i,b in enumerate(seq):
                states=observed[(chain,i)]
                shared=states.get("",set())
                mask.append(any(ATOMS[b] <= (shared|s) for s in states.values()))
            gold=set()
            unknown=set()
            ambiguous=False
            for a,b in pairs:
                xs=mapping.get((chain,)+a,set()) if a[0]==auth else set()
                ys=mapping.get((chain,)+b,set()) if b[0]==auth else set()
                if not xs and not ys:
                    if a[0]==auth or b[0]==auth:
                        ambiguous=True
                    continue
                if len(xs)==len(ys)==1:
                    i,j=sorted((next(iter(xs)),next(iter(ys))))
                    if 0<=i<j<len(seq) and j-i>=4 and seq[i]+seq[j] in CANONICAL:
                        gold.add((i,j))
                        continue
                unknown.update(xs|ys)
            if ambiguous:
                rejected_stage.append((2,"incomplete_FR3D_mapping"))
                continue
            endpoints=Counter(i for pair in gold for i in pair)
            unknown.update(i for i,c in endpoints.items() if c>1)
            # Remove both residues of an unscored known pair, so its visible mate
            # cannot become a false negative because the other endpoint is missing.
            for i,j in gold:
                if not mask[i] or not mask[j] or i in unknown or j in unknown:
                    unknown.update((i,j))
            for i in unknown:
                mask[i]=False
            scored={p for p in gold if all(mask[i] for i in p)}
            rid="seq_"+hashlib.sha256(seq.encode()).hexdigest()
            fields=dict(id=rid,sequence=seq,length=len(seq),split="test",split_group="pdb:"+pdb.lower(),
                        context_keys=["pdb:"+pdb.lower()],entity=item["entity"],chain=chain,
                        coordinate_sha256=hashlib.sha256(cif).hexdigest(),
                        fr3d_sha256=hashlib.sha256(content).hexdigest())
            if len(seq)>600:
                region=nested_region(mask,gold,minimum_region)
                if region:
                    regions.append(dict(**fields,**region,has_pk=False,test_set="observed_region_diagnostic",
                                        whole_chain_is_negative=False))
            if sum(mask)*100<len(seq)*85:
                rejected_stage.append((3,"less_than_85pct_scorable"))
                continue
            if len(scored)<10:
                rejected_stage.append((4,"fewer_than_10_scored_pairs"))
                continue
            crossings=crossing_events(scored)
            if not crossings and crossing_events(gold):
                rejected_stage.append((5,"crossing_lost_to_observation_mask"))
                continue
            if not crosses_or_control_complete(crossings,mask):
                rejected_stage.append((6,"nested_reference_incompletely_observed"))
                continue
            valid.append(dict(**fields,pairs=sorted(scored),scored_pair_count=len(scored),
                              score_mask="".join("1" if x else "0" for x in mask),has_pk=bool(crossings),
                              test_set="blind_3D"))
        chosen=max(valid,key=lambda r:(r["score_mask"].count("1"),r["chain"])) if valid else None
        region=max(regions,key=lambda r:(r["scored_pair_count"],r["region_stop"]-r["region_start"],r["chain"])) if regions else None
        decisions.append((item,chosen,None if chosen else max(rejected_stage,default=(0,"no_chain"))[1],region))
    return decisions


def crosses_or_control_complete(crossings,observed):
    # Nested controls need full residue observability for a confident negative.
    return bool(crossings) or all(observed)


def main(args):
    global OUT
    OUT=args.out
    args.cache.mkdir(parents=True,exist_ok=True)
    os.environ["NUMBA_CPU_NAME"]="generic"
    os.environ["NUMBA_CACHE_DIR"]=str(args.cache)
    os.environ["NUMBA_NUM_THREADS"]="8"
    common=ModuleType("common")
    common.thread_cap=lambda:8
    sys.modules["common"]=common
    sys.path.insert(0,str(args.tool))
    from r2driver_qc import rule2
    inventory=OUT/"inventory.json"
    candidates=json.loads(inventory.read_text())["candidate_metadata"]
    (OUT/"coordinates").mkdir(exist_ok=True)
    by_pdb=defaultdict(list)
    for row in candidates:
        by_pdb[row["pdb"]].append(row)
    with ThreadPoolExecutor(max_workers=5) as pool:
        decisions=[result for batch in pool.map(lambda group:annotate_group(group,args.min_region_length),
                                                by_pdb.values()) for result in batch]
    rejected=Counter(reason for _,_,reason,_ in decisions if reason)
    available=[record for _,record,_,_ in decisions if record]
    regions=[region for _,_,_,region in decisions if region]
    selected,stats=deduplicate(available,rule2,"blind-panel internal")
    selected_regions,region_stats=deduplicate(regions,rule2,"observed-region internal")
    counts=Counter(("long" if r["length"]>600 else "shorter","pk" if r["has_pk"] else "nested") for r in selected)
    result=dict(status="FEASIBILITY_AUDIT",inventory_sha256=sha(inventory),counts={"_".join(k):v for k,v in sorted(counts.items())},
                candidates=len(candidates),annotation_verified=len(available),deduplicated=len(selected),
                exclusions=dict(rejected),internal_screen=stats,
                meets_target=len(selected)>=150 and sum(v for k,v in counts.items() if k[0]=="long")>=30,
                blind_inference_run=False,region_minimum_nt=args.min_region_length,
                regions_candidates=len(regions),regions_deduplicated=len(selected_regions),
                region_internal_screen=region_stats)
    for filename,records in (("coordinate_review.jsonl.gz",selected),("observed_regions.jsonl.gz",selected_regions)):
        with gzip.open(OUT/filename,"wt") as f:
            for row in records:
                f.write(json.dumps(row,separators=(",",":"))+"\n")
    result["panel_sha256"]=sha(OUT/"coordinate_review.jsonl.gz")
    result["regions_sha256"]=sha(OUT/"observed_regions.jsonl.gz")
    atomic(OUT/"coordinate_audit.json",result)
    print(result,flush=True)


def deduplicate(available,rule2,tag):
    if not available:
        return [],dict(pairs=0,undecided=0)
    sequences=[r["sequence"] for r in available]
    links=defaultdict(set)
    stats,hits=rule2(sequences,sequences,False,lambda x:print(x,flush=True),tag=tag)
    assert stats["bad_witnesses"]==0
    for h in hits:
        if h["status"]!=0 and h["qi"]!=h["ti"]:
            links[h["qi"]].add(h["ti"])
            links[h["ti"]].add(h["qi"])
    used=set()
    excluded=set()
    selected=[]
    for i in sorted(range(len(available)),key=lambda i:(-available[i]["score_mask"].count("1")/available[i]["length"],available[i]["entity"])):
        r=available[i]
        group=r["split_group"]
        if group in used or i in excluded:
            continue
        selected.append(r)
        used.add(group)
        excluded.update(links[i])
    return selected,stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tool",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--min-region-length",type=int,default=250)
    main(p.parse_args())
