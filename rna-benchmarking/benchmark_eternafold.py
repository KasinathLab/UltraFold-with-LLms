#!/usr/bin/env python
"""
benchmark_eternafold.py — OLD UltraFold physics engine (EternaFold / contrafold,
MEA decoder, EternaFoldParams.v1, no chemical-mapping evidence) on the SAME
stratified 20% ArchiveII+RNAStralign sample used by benchmark_real.py.

This is the OLD-vs-NEW comparator: EternaFold predicts ONE valid structure per
sequence (MEA), directly comparable to RiNALMo's greedy valid-structure decode.
No DMS evidence (these datasets have none), matching the RiNALMo run. EternaFold
folds the WHOLE sequence: CONTRAfold/EternaFold has no windowing concept for
structure prediction -- it runs a single O(L^3)-time / O(L^2)-memory DP over the
entire RNA (the windows in the EternaFold paper are a separate genome-scale
p(unpaired) analysis, not MEA structure prediction). All <= 2968 nt here fold
whole. Decode uses MEA at gamma=2 (the F1-optimal balanced operating point;
CONTRAfold ships gamma=6 which over-predicts pairs -- see research-peer audit).

Reuses benchmark_real's sampling + metrics so the sequence set, tiers, min_sep,
candidate space and aggregation are IDENTICAL. Parallelised across CPU cores
(contrafold is single-threaded; the xl rRNAs are O(n^3) and dominate, so the
sample is folded longest-first with chunksize=1 for greedy load balancing).

Out: results_eternafold.perseq.jsonl + results_eternafold.summary.json
"""
from __future__ import annotations
import argparse, json, os, sys, time, tempfile, subprocess
from multiprocessing import Pool
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark_real import (stratified_sample, db_to_pairs, metrics, tier_of,
                            aggregate, MIN_SEP)
from datasets import load_dataset

BIN = None; PARAMS = None; GAMMA = None  # set in worker init

def _init(binpath, params, gamma):
    global BIN, PARAMS, GAMMA
    BIN, PARAMS, GAMMA = binpath, params, gamma

def fold_one(item):
    """Run EternaFold(contrafold) MEA fold on one sequence; return a result row."""
    r = item
    seq = r["sequence"].replace("T","U").replace("t","u").upper()
    L = len(seq)
    # CONTRAfold expects A/C/G/U; record (do NOT mutate) any non-ACGU residue so a
    # silently mis-folded/dropped sequence is auditable rather than invisible.
    nonacgu = sum(1 for c in seq if c not in "ACGU")
    gt_all = db_to_pairs(r["ss"])
    gt = {(i,j) for (i,j) in gt_all if j-i >= MIN_SEP}
    t0 = time.time()
    ok=True; err=""; pred=set()
    try:
        with tempfile.TemporaryDirectory() as d:
            fa = os.path.join(d, "s.fa")
            with open(fa,"w") as f: f.write(f">s\n{seq}\n")
            out = subprocess.run([BIN,"predict",fa,"--params",PARAMS,"--gamma",GAMMA],
                                 capture_output=True, text=True, timeout=1200)
            lines = [ln for ln in out.stdout.strip().split("\n") if ln]
            # structure is the line after the '>structure' header (last line)
            db = ""
            for k,ln in enumerate(lines):
                if ln.startswith(">structure") and k+1 < len(lines):
                    db = lines[k+1].strip(); break
            if not db and lines: db = lines[-1].strip()
            if set(db) <= set("().") and len(db)==L:
                pred = {(i,j) for (i,j) in db_to_pairs(db) if j-i >= MIN_SEP}
            else:
                ok=False; err=f"bad struct len={len(db)} chars={set(db)-set('().')}"
    except Exception as e:
        ok=False; err=repr(e)
    dt = time.time()-t0
    return {"dataset": r["dataset"], "id": r["id"], "family": r["family"],
            "tier": r["tier"], "L": L, "n_gt": len(gt), "nonacgu": nonacgu,
            "ok": ok, "err": err, "secs": round(dt,3), "engine": "eternafold",
            "valid": metrics(pred, gt, L)}   # one decoder: the MEA valid structure

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(here,"..","tools","physics","EternaFold","src","contrafold"))
    ap.add_argument("--params", default=os.path.join(here,"..","tools","physics","EternaFold","parameters","EternaFoldParams.v1"))
    ap.add_argument("--datasets", nargs="+", default=["multimolecule/archiveii","multimolecule/rnastralign"])
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--gamma", default="2")   # MEA F1-optimal; CONTRAfold default is 6
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 28)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(here,"results_eternafold"))
    args = ap.parse_args()
    binp = os.path.abspath(args.bin); params = os.path.abspath(args.params)
    assert os.path.exists(binp), f"missing contrafold: {binp}"
    assert os.path.exists(params), f"missing params: {params}"

    rows=[]
    for dsname in args.datasets:
        ds = load_dataset(dsname); split = "test" if "test" in ds else list(ds.keys())[0]
        short = dsname.split("/")[-1]
        for ex in ds[split]:
            rows.append({"dataset":short,"id":ex["id"],"family":ex.get("family","NA"),
                         "sequence":ex["sequence"],"ss":ex["secondary_structure"]})
    sample = stratified_sample(rows, args.frac, args.seed,
                               strat_key=lambda r:(r["dataset"], r["family"]))
    for r in sample: r["tier"] = tier_of(len(r["sequence"]))
    # longest-first: the O(L^3) xl rRNAs are the long pole, so dispatch them first
    # and let the cheap short ones backfill idle workers (greedy LPT scheduling).
    sample.sort(key=lambda r: -len(r["sequence"]))
    if args.limit: sample = sample[:args.limit]
    print(f"[sample] {len(sample)} sequences across {len(set((r['dataset'],r['family']) for r in sample))} (dataset,family) strata", flush=True)
    print(f"[config] gamma={args.gamma}  procs={args.procs}  longest-first chunksize=1  out={os.path.basename(args.out)}", flush=True)
    tc = Counter((r["dataset"], r["tier"]) for r in sample)
    for k in sorted(tc): print(f"   {k[0]:12s} {k[1]:7s} n={tc[k]}", flush=True)

    t_start=time.time(); perseq=[]; n=len(sample)
    pf=open(args.out+".perseq.jsonl","w")
    with Pool(processes=args.procs, initializer=_init, initargs=(binp,params,args.gamma)) as pool:
        for idx, row in enumerate(pool.imap_unordered(fold_one, sample, chunksize=1)):
            perseq.append(row); pf.write(json.dumps(row)+"\n")
            if idx % 250 == 0 or idx == n-1:
                pf.flush()
                el=time.time()-t_start; done=idx+1
                eta=el/done*(n-done)
                print(f"[{done}/{n}] el={el/60:.1f}m eta={eta/60:.1f}m last={row['dataset']}/{row['family']} L={row['L']} F1={row['valid']['f1']:.3f}", flush=True)
    pf.close()

    good=[r for r in perseq if r["ok"] and r["n_gt"]>0]
    summary={"config":{"engine":"eternafold(contrafold MEA)","params":os.path.basename(params),
                        "gamma":args.gamma,"frac":args.frac,"seed":args.seed,"datasets":args.datasets},
             "n_sequences":len(perseq),"n_aggregated":len(good),
             "n_failed":sum(1 for r in perseq if not r["ok"]),
             "n_nonacgu_seqs":sum(1 for r in perseq if r.get("nonacgu",0)>0),
             "wall_seconds":round(time.time()-t_start,1),
             "valid":aggregate(good,"valid")}
    json.dump(summary, open(args.out+".summary.json","w"), indent=2)
    print("\n=== EternaFold OVERALL (valid structure) ===")
    o=summary["valid"]["overall"]
    print(f"  n={o['n']} microP={o['micro_precision']:.3f} microR={o['micro_recall']:.3f} microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f}")
    print("=== by tier ===")
    for t,v in summary["valid"]["tier"].items():
        print(f"  {t:7s} n={v['n']:5d} F1={v['micro_f1']:.3f} P={v['micro_precision']:.3f} R={v['micro_recall']:.3f} macroF1={v['macro_f1']:.3f}")
    print(f"\nwrote {args.out}.summary.json  (failed={summary['n_failed']}, wall={summary['wall_seconds']}s)")

if __name__ == "__main__":
    main()
