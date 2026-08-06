#!/usr/bin/env python3
"""Step-2d: build the BROADENED training corpus from bpRNA_RFAM.

De-leaking makes our number honest but teaches the model nothing. Family BREADTH is the only lever that
adds capability -- bpRNA_RFAM carries the riboswitches/ribozymes/sRNA families we currently fail on.

Filters (each one is load-bearing):
  * id prefix bpRNA_RFAM_  -- EXCLUDES bpRNA_CRW (55,600 comparative rRNA), which would re-import the very
    16S bias we are removing.
  * length <= --max-len (default 150) -- the short tier, where our 0.31 failures actually live (band head).
  * NO pseudoknot brackets ([]{}<>) -- our decoder is nested-only, so PK labels are unlearnable noise.
  * exact-unique sequences.
  * DECONTAMINATION by the SAME criterion as the split (k=11 MinHash/LSH, Jaccard >= --thr connected
    components) against BOTH the cluster-disjoint TEST set AND the RME external eval. A candidate is
    dropped if its cluster contains any test/RME sequence. This is stricter and better-founded than a
    15-mer containment cutoff, which misses clan-level homology -- the silent way to contaminate the one
    honest number we have (RME containment vs bpRNA: HCV 100%, CIDGMP 60%, ADDRSW 53%).

Emits bprna_rfam_clean.json: [{id, sequence, secondary_structure, family}] ready for --extra-train-file.
"""
import argparse, json, os, sys, time
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_backbones as C
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
PRIME = (1 << 61) - 1
PK = set("[]{}<>")


class UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def union(s, a, b):
        ra, rb = s.find(a), s.find(b)
        if ra != rb: s.p[rb] = ra


def cluster(seqs, k, perms, bands, thr, seed, label=""):
    """MinHash+LSH+exact-Jaccard connected components over a list of normalized sequences."""
    R = len(seqs); rpb = perms // bands
    kms = [np.unique(np.asarray(C._kmers(s, K=k), dtype=np.uint64)) for s in seqs]
    rng = np.random.default_rng(seed)
    A = rng.integers(1, PRIME, size=perms, dtype=np.uint64)
    Bv = rng.integers(0, PRIME, size=perms, dtype=np.uint64)
    sig = np.full((R, perms), np.iinfo(np.uint64).max, dtype=np.uint64)
    for j, a in enumerate(kms):
        if a.size: sig[j] = ((np.multiply.outer(a, A) + Bv) % PRIME).min(axis=0)
    uf = UF(R); npairs = 0
    for b in range(bands):
        band = sig[:, b*rpb:(b+1)*rpb]
        buckets = {}
        for j in range(R): buckets.setdefault(band[j].tobytes(), []).append(j)
        for mem in buckets.values():
            if len(mem) < 2: continue
            anchor = mem[0]; ka = kms[anchor]
            if ka.size == 0: continue
            for m in mem[1:]:
                kb = kms[m]
                if kb.size == 0: continue
                inter = np.intersect1d(ka, kb, assume_unique=True).size
                if inter / (ka.size + kb.size - inter) >= thr:
                    uf.union(anchor, m); npairs += 1
    print(f"  [{label}] clustered {R} seqs, {npairs} links", flush=True)
    return [uf.find(j) for j in range(R)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=150)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--k", type=int, default=11)
    ap.add_argument("--perms", type=int, default=64)
    ap.add_argument("--bands", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--split", default=os.path.join(HERE, "split_clusterdisjoint_thr0.2.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "bprna_rfam_clean.json"))
    args = ap.parse_args()
    t0 = time.time()

    ds = load_dataset("multimolecule/bprna")
    sp = "train" if "train" in ds else list(ds.keys())[0]
    n_all = len(ds[sp]); print(f"[bpRNA] total {n_all}")

    cands, seen = [], set()
    n_rfam = n_len = n_pk = 0
    for ex in ds[sp]:
        if not ex["id"].startswith("bpRNA_RFAM_"): continue
        n_rfam += 1
        seq = C._norm(ex["sequence"])
        if len(seq) > args.max_len: continue
        n_len += 1
        ss = ex["secondary_structure"]
        if any(c in PK for c in ss): continue
        n_pk += 1
        if seq in seen: continue
        seen.add(seq)
        cands.append({"id": ex["id"], "sequence": seq, "secondary_structure": ss, "family": "bpRNA_RFAM"})
    print(f"[filter] RFAM {n_rfam} -> <= {args.max_len}nt {n_len} -> nested-only {n_pk} -> exact-unique {len(cands)}")

    # sequences we must NOT be homologous to: cluster-disjoint TEST + RME external eval
    split = json.load(open(args.split)); test_ids = set(split["test_ids"])
    pool = {}
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        d2 = load_dataset(dn); s2 = "test" if "test" in d2 else list(d2.keys())[0]
        for ex in d2[s2]:
            if ex["id"] in test_ids: pool[ex["id"]] = C._norm(ex["sequence"])
    test_seqs = list(pool.values())
    rme_seqs = []
    dd = os.path.join(HERE, "shape_benchmark", "data")
    for n in sorted(os.listdir(dd)):
        g = os.path.join(dd, n, "gold.json")
        if os.path.exists(g): rme_seqs.append(C._norm(json.load(open(g))["sequence"]))
    print(f"[guard] test seqs {len(test_seqs)}, RME golds {len(rme_seqs)}")

    allseq = [c["sequence"] for c in cands] + test_seqs + rme_seqs
    tags = ["cand"] * len(cands) + ["test"] * len(test_seqs) + ["rme"] * len(rme_seqs)
    comp = cluster(allseq, args.k, args.perms, args.bands, args.thr, args.seed, label="decontam")
    dirty = {comp[i] for i, t in enumerate(tags) if t in ("test", "rme")}
    keep = [c for i, c in enumerate(cands) if comp[i] not in dirty]
    dropped = len(cands) - len(keep)
    print(f"[decontam] dropped {dropped} candidates homologous to TEST/RME -> {len(keep)} clean")

    L = [len(c["sequence"]) for c in keep]
    print(f"[final] n={len(keep)}  len: min={min(L)} median={int(np.median(L))} max={max(L)}")
    json.dump(keep, open(args.out, "w"))
    print(f"[saved] {os.path.basename(args.out)}  ({(time.time()-t0)/60:.1f}m)")


if __name__ == "__main__":
    main()
