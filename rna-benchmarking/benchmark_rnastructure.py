#!/usr/bin/env python
"""
benchmark_rnastructure.py — RNAstructure (Mathews-lab Fold, the engine behind the
ORIGINAL SuperFold) on the SAME stratified 20% ArchiveII+RNAStralign sample used by
benchmark_real.py / benchmark_eternafold.py.

This is the 4th model: classical Turner-thermodynamics MFE folding (RNAstructure
v5.1 `Fold -m 1`, single minimum-free-energy structure). No chemical-mapping
evidence (datasets have none), matching the other engines. RNAstructure folds the
whole sequence (SuperFold's foldWindowSize=3000 covers all <=2968 nt here).

Reuses benchmark_real's sampling + metrics so the sequence set, tiers, min_sep,
candidate space and aggregation are IDENTICAL across all four models.
Parallelised across CPU cores (Fold is single-threaded; xl rRNAs dominate).

Out: results_rnastructure.perseq.jsonl + results_rnastructure.summary.json
"""
from __future__ import annotations
import argparse, json, os, sys, time, tempfile, subprocess
from multiprocessing import Pool
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_real import (stratified_sample, db_to_pairs, metrics, tier_of,
                            aggregate, MIN_SEP)
from datasets import load_dataset

FOLD=None; DATAPATH=None
def _init(fold, datapath):
    global FOLD, DATAPATH
    FOLD, DATAPATH = fold, datapath

def ct_to_pairs(path, L):
    """Parse an RNAstructure .ct file -> set of 0-indexed pairs (i<j)."""
    pairs=set()
    with open(path) as f:
        lines=f.readlines()
    # line 0 is the header (count + ENERGY ...); data lines follow
    for ln in lines[1:]:
        p=ln.split()
        if len(p) >= 5:
            try:
                i=int(p[0]); j=int(p[4])
            except ValueError:
                continue
            if j>i: pairs.add((i-1, j-1))   # 1-indexed -> 0-indexed, keep i<j
    return pairs

def fold_one(r):
    seq = r["sequence"].replace("T","U").replace("t","u").upper()
    L=len(seq)
    gt_all=db_to_pairs(r["ss"])
    gt={(i,j) for (i,j) in gt_all if j-i>=MIN_SEP}
    env=dict(os.environ, DATAPATH=DATAPATH)
    t0=time.time(); ok=True; err=""; pred=set()
    try:
        with tempfile.TemporaryDirectory() as d:
            fa=os.path.join(d,"s.fa"); ct=os.path.join(d,"s.ct")
            with open(fa,"w") as f: f.write(f">s\n{seq}\n")
            out=subprocess.run([FOLD,fa,ct,"-m","1"], env=env,
                               capture_output=True, text=True, timeout=1800)
            if os.path.exists(ct) and os.path.getsize(ct)>0:
                pred={(i,j) for (i,j) in ct_to_pairs(ct,L) if j-i>=MIN_SEP}
            else:
                ok=False; err=f"no ct (rc={out.returncode}): {out.stderr[:120]}"
    except Exception as e:
        ok=False; err=repr(e)
    dt=time.time()-t0
    return {"dataset":r["dataset"],"id":r["id"],"family":r["family"],"tier":r["tier"],
            "L":L,"n_gt":len(gt),"ok":ok,"err":err,"secs":round(dt,3),
            "engine":"rnastructure","valid":metrics(pred,gt,L)}

def main():
    here=os.path.dirname(os.path.abspath(__file__))
    rs=os.path.join(here,"..","tools","physics","BPPalign","RNAstructure")
    ap=argparse.ArgumentParser()
    ap.add_argument("--fold", default=os.path.join(rs,"exe","Fold"))
    ap.add_argument("--datapath", default=os.path.join(rs,"data_tables"))
    ap.add_argument("--datasets", nargs="+", default=["multimolecule/archiveii","multimolecule/rnastralign"])
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--procs", type=int, default=28)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(here,"results_rnastructure"))
    args=ap.parse_args()
    fold=os.path.abspath(args.fold); datapath=os.path.abspath(args.datapath)
    assert os.path.exists(fold), f"missing Fold: {fold}"
    assert os.path.isdir(datapath), f"missing data_tables: {datapath}"

    rows=[]
    for dn in args.datasets:
        ds=load_dataset(dn); sp="test" if "test" in ds else list(ds.keys())[0]
        short=dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset":short,"id":ex["id"],"family":ex.get("family","NA"),
                         "sequence":ex["sequence"],"ss":ex["secondary_structure"]})
    sample=stratified_sample(rows,args.frac,args.seed,strat_key=lambda r:(r["dataset"],r["family"]))
    for r in sample: r["tier"]=tier_of(len(r["sequence"]))
    sample.sort(key=lambda r: len(r["sequence"]))
    if args.limit: sample=sample[:args.limit]
    print(f"[sample] {len(sample)} sequences", flush=True)
    tc=Counter((r["dataset"],r["tier"]) for r in sample)
    for k in sorted(tc): print(f"   {k[0]:12s} {k[1]:7s} n={tc[k]}", flush=True)

    t_start=time.time(); perseq=[]; n=len(sample)
    pf=open(args.out+".perseq.jsonl","w")
    with Pool(processes=args.procs, initializer=_init, initargs=(fold,datapath)) as pool:
        for idx,row in enumerate(pool.imap_unordered(fold_one, sample, chunksize=4)):
            perseq.append(row); pf.write(json.dumps(row)+"\n")
            if idx%250==0 or idx==n-1:
                pf.flush(); el=time.time()-t_start; done=idx+1
                print(f"[{done}/{n}] el={el/60:.1f}m eta={el/done*(n-done)/60:.1f}m last={row['dataset']}/{row['family']} L={row['L']} F1={row['valid']['f1']:.3f}", flush=True)
    pf.close()
    good=[r for r in perseq if r["ok"] and r["n_gt"]>0]
    summary={"config":{"engine":"rnastructure v5.1 (Fold -m 1, MFE)","frac":args.frac,
                       "seed":args.seed,"datasets":args.datasets},
             "n_sequences":len(perseq),"n_aggregated":len(good),
             "n_failed":sum(1 for r in perseq if not r["ok"]),
             "wall_seconds":round(time.time()-t_start,1),
             "valid":aggregate(good,"valid")}
    json.dump(summary, open(args.out+".summary.json","w"), indent=2)
    o=summary["valid"]["overall"]
    print(f"\n=== RNAstructure OVERALL: n={o['n']} microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f} P={o['micro_precision']:.3f} R={o['micro_recall']:.3f}")
    for t,v in summary["valid"]["tier"].items():
        print(f"  {t:7s} n={v['n']:5d} F1={v['micro_f1']:.3f} P={v['micro_precision']:.3f} R={v['micro_recall']:.3f}")
    print(f"failed={summary['n_failed']} wall={summary['wall_seconds']}s")

if __name__=="__main__":
    main()
