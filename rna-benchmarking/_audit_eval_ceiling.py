#!/usr/bin/env python3
"""Read-only audit: candidate held-out eval sets + family diversity of the new 52,596 pool."""
import json, os, sys, time
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import compare_backbones as C
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
PRIME = (1 << 61) - 1
PK = set("[]{}<>aAbB")  # bpRNA uses [] {} <> and letter pairs for PK
OUT = {}


class UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def union(s, a, b):
        ra, rb = s.find(a), s.find(b)
        if ra != rb: s.p[rb] = ra


def cluster(seqs, k=11, perms=64, bands=32, thr=0.2, seed=1016, label=""):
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
    print(f"  [{label}] R={R} links={npairs}", flush=True)
    return [uf.find(j) for j in range(R)]


t0 = time.time()
# ---------------------------------------------------------------- load our universe
rows = []
for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
    ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
    for ex in ds[sp]:
        rows.append({"ds": dn.split("/")[-1], "id": ex["id"], "family": ex.get("family", "NA"),
                     "seq": C._norm(ex["sequence"]), "ss": ex["secondary_structure"]})
by_id = {r["id"]: r for r in rows}
split = json.load(open(os.path.join(HERE, "split_clusterdisjoint_thr0.2.json")))
tr_ids, te_ids = set(split["train_ids"]), set(split["test_ids"])
bprna = json.load(open(os.path.join(HERE, "bprna_rfam_clean.json")))
print(f"[load] archiveii+rnastralign {len(rows)}  train {len(tr_ids)} test {len(te_ids)}  bprna_clean {len(bprna)}  ({time.time()-t0:.0f}s)")

# ---------------------------------------------------------------- Q2 family diversity
tr_fam = Counter(by_id[i]["family"] for i in tr_ids if i in by_id)
te_fam = Counter(by_id[i]["family"] for i in te_ids if i in by_id)
OUT["split_train_families"] = dict(tr_fam)
OUT["split_test_families"] = dict(te_fam)
OUT["test_only_families"] = sorted(set(te_fam) - set(tr_fam))
OUT["train_only_families"] = sorted(set(tr_fam) - set(te_fam))

# tier-filtered (short+medium <=?) -- what actually feeds train_probe.py
def tier(L):
    return "short" if L <= 150 else ("medium" if L <= 320 else ("long" if L <= 1024 else "xl"))
tr_sm = [i for i in tr_ids if i in by_id and tier(len(by_id[i]["seq"])) in ("short", "medium")]
OUT["train_short_medium_n"] = len(tr_sm)
OUT["train_short_medium_families"] = dict(Counter(by_id[i]["family"] for i in tr_sm))

# family diversity proxy for the bpRNA half: cluster it
bseqs = [b["sequence"] for b in bprna]
for thr in (0.2, 0.3, 0.5):
    comp = cluster(bseqs, thr=thr, label=f"bprna thr{thr}")
    cc = Counter(comp)
    OUT[f"bprna_clusters_thr{thr}"] = {"n_clusters": len(cc), "largest": cc.most_common(1)[0][1],
                                       "singletons": sum(1 for v in cc.values() if v == 1),
                                       "top10": [v for _, v in cc.most_common(10)]}
    print(f"  bpRNA thr={thr}: {len(cc)} clusters, largest {cc.most_common(1)[0][1]}")

# combined pool cluster diversity at thr 0.2 (the operative "effective family count")
pool_seqs = [by_id[i]["seq"] for i in tr_sm] + bseqs
pool_tag = ["archive"] * len(tr_sm) + ["bprna"] * len(bseqs)
comp = cluster(pool_seqs, thr=0.2, label="full train pool thr0.2")
cc = Counter(comp)
OUT["train_pool_total"] = len(pool_seqs)
OUT["train_pool_clusters_thr0.2"] = {"n_clusters": len(cc), "largest": cc.most_common(1)[0][1],
                                     "top20": [v for _, v in cc.most_common(20)],
                                     "singletons": sum(1 for v in cc.values() if v == 1)}
print(f"[pool] {len(pool_seqs)} seqs -> {len(cc)} clusters thr0.2, largest {cc.most_common(1)[0][1]}")
pool_comp = comp
pool_dirty_base = set()  # filled later

# ---------------------------------------------------------------- Q1 candidate eval sets
cands = {}
for name in ["multimolecule/bprna-new", "multimolecule/casp-rna",
             "multimolecule/pdb-rna_secondary_structure", "multimolecule/rivas"]:
    d = load_dataset(name)
    sp = "test" if "test" in d else list(d.keys())[0]
    recs = [{"id": e["id"], "seq": C._norm(e["sequence"]), "ss": e["secondary_structure"]} for e in d[sp]]
    cands[name] = recs

for name, recs in cands.items():
    L = np.array([len(r["seq"]) for r in recs])
    pk = sum(1 for r in recs if any(c in PK for c in r["ss"]))
    le150 = int((L <= 150).sum()); le320 = int((L <= 320).sum())
    st = {"n": len(recs), "len_min": int(L.min()), "len_med": int(np.median(L)), "len_max": int(L.max()),
          "len_p90": int(np.percentile(L, 90)), "pk_frac": round(pk/len(recs), 4),
          "n_le150": le150, "n_le320": le320}
    OUT[name] = st
    print(f"[cand] {name}: {st}")

# ---------------------------------------------------------------- contamination check
train_seqs = pool_seqs
train_set = set(train_seqs)
# 15-mer universe of training pool
uni15 = set()
for s in train_seqs: uni15.update(C._kmers(s, K=15))
print(f"[contam] train 15-mer universe {len(uni15)}  ({time.time()-t0:.0f}s)")

for name, recs in cands.items():
    exact = sum(1 for r in recs if r["seq"] in train_set)
    conts = []
    for r in recs:
        km = set(C._kmers(r["seq"], K=15))
        conts.append(len(km & uni15) / max(1, len(km)))
    conts = np.array(conts)
    OUT[name].update({"exact_dup_in_train": exact,
                      "contain15_mean": round(float(conts.mean()), 4),
                      "contain15_ge0.5": int((conts >= 0.5).sum()),
                      "contain15_ge0.8": int((conts >= 0.8).sum())})
    print(f"[contam] {name}: exact={exact} contain15 mean={conts.mean():.3f} >=0.5 {int((conts>=0.5).sum())} >=0.8 {int((conts>=0.8).sum())}")

# MinHash cluster contamination for bpRNA-new (the important one)
bn = cands["multimolecule/bprna-new"]
allseq = train_seqs + [r["seq"] for r in bn]
tags = ["train"] * len(train_seqs) + ["new"] * len(bn)
comp2 = cluster(allseq, thr=0.2, label="bprna-new vs train pool")
dirty = {comp2[i] for i, t in enumerate(tags) if t == "train"}
hit = [i for i, t in enumerate(tags) if t == "new" and comp2[i] in dirty]
OUT["bprna_new_cluster_contam_thr0.2"] = {"n_hit": len(hit), "n_total": len(bn),
                                          "frac": round(len(hit)/len(bn), 4)}
print(f"[contam] bpRNA-new cluster-linked to train pool @J>=0.2: {len(hit)}/{len(bn)}")

# also vs the cluster-disjoint TEST set + RME (are they usable together?)
json.dump(OUT, open(os.path.join(HERE, "_audit_eval_ceiling.json"), "w"), indent=2)
print(f"[done] {(time.time()-t0)/60:.1f} min -> _audit_eval_ceiling.json")
