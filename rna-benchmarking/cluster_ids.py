#!/usr/bin/env python3
"""Step-2b: sequence-identity clustering over the archiveII+RNAStrAlign pool, to build a
CLUSTER-DISJOINT split (no homolog of a TEST sequence may remain in TRAIN).

Why not the existing decontamination? That screen is k=15 / 0.8-containment: it removes near-identical
TWINS only. Two 16S from different phyla share <<80% of their 15-mers, so family homologs survive it --
which is precisely the leakage that inflated our 0.898.

Method: k=11 k-mers (shorter k => far more tolerant of mismatches => catches REMOTE homologs; a single
mismatch destroys 15 k-mers at k=15 but only 11 at k=11) -> MinHash(64 perms) -> LSH banding (32x2) to
generate candidates -> EXACT Jaccard against each bucket anchor -> union-find connected components.
Exact-duplicate sequences are collapsed to a representative first (22% of the pool is exact dups).

Jaccard is computed ONCE and cached, so clusters at several thresholds can be compared before choosing.
Emits clusters_<thr>.json {id: cluster_id} plus a stats report.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_backbones as C
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
PRIME = (1 << 61) - 1


class UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def union(s, a, b):
        ra, rb = s.find(a), s.find(b)
        if ra != rb: s.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=11)
    ap.add_argument("--perms", type=int, default=64)
    ap.add_argument("--bands", type=int, default=32)      # rows = perms/bands = 2 -> LSH thr ~ (1/32)^0.5 = 0.18
    ap.add_argument("--thresholds", default="0.2,0.3,0.5")
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--out-prefix", default=os.path.join(HERE, "clusters"))
    args = ap.parse_args()
    rows_per_band = args.perms // args.bands

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"]})
    print(f"[cluster] pool = {len(rows)} sequences", flush=True)

    # collapse exact duplicates -> representatives
    seq_norm = [C._norm(r["sequence"]) for r in rows]
    rep_of, reps = {}, []
    for i, s in enumerate(seq_norm):
        if s not in rep_of:
            rep_of[s] = len(reps); reps.append(i)
    rep_idx = [rep_of[s] for s in seq_norm]
    R = len(reps)
    print(f"[cluster] {R} unique sequences ({len(rows)-R} exact dups collapsed)", flush=True)

    # k-mer sets for representatives
    t0 = time.time()
    kms = []
    for j, i in enumerate(reps):
        a = np.unique(np.asarray(C._kmers(seq_norm[i], K=args.k), dtype=np.uint64))
        kms.append(a)
        if (j + 1) % 8000 == 0: print(f"  kmers {j+1}/{R} ({time.time()-t0:.0f}s)", flush=True)

    # MinHash
    rng = np.random.default_rng(args.seed)
    A = rng.integers(1, PRIME, size=args.perms, dtype=np.uint64)
    Bv = rng.integers(0, PRIME, size=args.perms, dtype=np.uint64)
    sig = np.full((R, args.perms), np.iinfo(np.uint64).max, dtype=np.uint64)
    for j, a in enumerate(kms):
        if a.size == 0: continue
        h = (np.multiply.outer(a, A) + Bv) % PRIME          # (n_kmers, perms)
        sig[j] = h.min(axis=0)
        if (j + 1) % 8000 == 0: print(f"  minhash {j+1}/{R} ({time.time()-t0:.0f}s)", flush=True)

    # LSH banding -> buckets -> exact Jaccard vs bucket anchor -> candidate pairs with jaccard
    pairs = {}
    for b in range(args.bands):
        band = sig[:, b*rows_per_band:(b+1)*rows_per_band]
        buckets = {}
        for j in range(R):
            key = band[j].tobytes()
            buckets.setdefault(key, []).append(j)
        for key, members in buckets.items():
            if len(members) < 2: continue
            anchor = members[0]; ka = kms[anchor]
            for m in members[1:]:
                pk = (anchor, m) if anchor < m else (m, anchor)
                if pk in pairs: continue
                kb = kms[m]
                if ka.size == 0 or kb.size == 0: continue
                inter = np.intersect1d(ka, kb, assume_unique=True).size
                jac = inter / (ka.size + kb.size - inter)
                pairs[pk] = jac
        print(f"  band {b+1}/{args.bands}: cumulative candidate pairs {len(pairs)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[cluster] {len(pairs)} candidate pairs scored", flush=True)

    report = {}
    for thr in [float(x) for x in args.thresholds.split(",")]:
        uf = UF(R)
        for (a, b), j in pairs.items():
            if j >= thr: uf.union(a, b)
        comp = {}
        for j in range(R):
            comp.setdefault(uf.find(j), []).append(j)
        cid_of_rep = {}
        for ci, (root, mem) in enumerate(sorted(comp.items())):
            for m in mem: cid_of_rep[m] = ci
        clusters = {rows[i]["id"]: int(cid_of_rep[rep_idx[i]]) for i in range(len(rows))}
        sizes = sorted((len(m) for m in comp.values()), reverse=True)
        path = f"{args.out_prefix}_thr{thr}.json"
        json.dump(clusters, open(path, "w"))
        report[thr] = {"n_clusters": len(comp), "largest": sizes[:5],
                       "singletons": sum(1 for s in sizes if s == 1), "file": os.path.basename(path)}
        print(f"[thr={thr}] clusters={len(comp)}  largest={sizes[:5]}  singletons={report[thr]['singletons']}", flush=True)
    json.dump(report, open(f"{args.out_prefix}_report.json", "w"), indent=2)
    print(f"\n[saved] {args.out_prefix}_thr*.json + _report.json  ({(time.time()-t0)/60:.1f}m)")


if __name__ == "__main__":
    main()
