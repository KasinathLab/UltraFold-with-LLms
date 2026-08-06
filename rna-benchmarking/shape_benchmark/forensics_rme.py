#!/usr/bin/env python3
"""Forensic diagnosis of our DGRNA probe on the 7 leakage-free RME molecules.

Dumps raw contact maps for BOTH heads (orig band / partD tiled), then answers:
 (1) HCV_domain2 contact-map shape: confident-wrong vs diffuse
 (2) non-canonical fraction of predicted pairs vs gold
 (3) ranking vs absence: top-k recall at k = 1x/2x/5x n_gold (raw prob, no decoder)
 (4) tier routing + cross-head comparison
 (5) correlation with RNAstructure McCaskill BPP
"""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B
import compare_backbones as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
ULTRAFOLD = os.path.join(REPO, "src/ultrafold/Ultrafold.py")
ORIG = os.path.abspath(os.path.join(HERE, "..", "probe_dgrna.pt"))
PARTD = os.path.abspath(os.path.join(HERE, "..", "probe_dgrna_tiled_partD.pt"))
OUT = os.path.join(HERE, "_forensics")
os.makedirs(OUT, exist_ok=True)

RNAS = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]
CANON = {"AU", "UA", "GC", "CG", "GU", "UG"}


def canon_frac(pairs, seq):
    s = seq.upper().replace("T", "U")
    if not pairs:
        return None, 0, 0
    n = sum(1 for i, j in pairs if (s[i] + s[j]) in CANON)
    return n / len(pairs), n, len(pairs)


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(precision=round(p, 4), recall=round(r, 4), f1=round(f, 4), tp=tp, fp=fp, fn=fn, n_pred=len(pred))


def topk_pairs(cm, k, min_sep=B.MIN_SEP):
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    v = cm[iu]
    idx = np.argsort(-v)[:k]
    return [(int(iu[0][t]), int(iu[1][t]), float(v[t])) for t in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    uf = B.load_engine(os.path.abspath(ULTRAFOLD))
    provs = {
        "orig": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=ORIG, tiled=False, norm="instance"),
        "partD": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=PARTD, tiled=True, norm="channel"),
    }
    report = {}
    for name in RNAS:
        d = os.path.join(DATA, name)
        g = json.load(open(os.path.join(d, "gold.json")))
        seq = g["sequence"]; L = len(seq)
        gold = {(int(i), int(j)) for i, j in g["pairs"]}
        gold = {(i, j) for i, j in gold if j - i >= B.MIN_SEP}
        tier = B.tier_of(L)
        rec = {"L": L, "tier": tier, "deployed_head": "orig" if tier == "short" else "partD",
               "n_gold": len(gold), "gold_canon": canon_frac(gold, seq)}
        for hn, prov in provs.items():
            cm = prov.contactmap(seq, L, tier)
            np.save(os.path.join(OUT, "%s__%s.npy" % (name, hn)), cm.astype(np.float32))
            iu = np.triu_indices(L, k=B.MIN_SEP)
            v = cm[iu]
            gm = np.zeros_like(cm, dtype=bool)
            for i, j in gold: gm[i, j] = True
            gv = cm[tuple(np.array([[i for i, j in gold], [j for i, j in gold]]))] if gold else np.array([])
            h = {}
            h["prob_stats"] = dict(min=float(v.min()), p50=float(np.percentile(v, 50)),
                                   p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                                   p999=float(np.percentile(v, 99.9)), max=float(v.max()),
                                   mean=float(v.mean()), n_cand=int(v.size),
                                   n_ge_0p1=int((v >= 0.1).sum()), n_ge_0p5=int((v >= 0.5).sum()),
                                   n_ge_0p9=int((v >= 0.9).sum()))
            h["gold_prob_stats"] = dict(min=float(gv.min()), median=float(np.median(gv)),
                                        max=float(gv.max()), mean=float(gv.mean())) if gv.size else None
            # rank of gold pairs among all candidates
            order = np.argsort(-v)
            rankmap = np.empty(v.size, dtype=np.int64); rankmap[order] = np.arange(v.size)
            key = {(int(a), int(b)): t for t, (a, b) in enumerate(zip(iu[0], iu[1]))}
            granks = sorted(int(rankmap[key[(i, j)]]) for i, j in gold if (i, j) in key)
            h["gold_ranks"] = dict(best=granks[0], median=int(np.median(granks)), worst=granks[-1],
                                   n_in_top_n=sum(1 for r in granks if r < len(gold)),
                                   all=granks)
            # top-k recall bounds (no decoder)
            for mult in (1, 2, 5, 10):
                k = mult * len(gold)
                tk = {(i, j) for i, j, _ in topk_pairs(cm, k)}
                h["topk_%dx" % mult] = dict(k=k, recall=round(len(tk & gold) / len(gold), 4),
                                            canon=canon_frac(tk, seq)[0])
            # decoders
            for dn, fn_ in (("greedy_tau0.1", lambda c: B.pairs_greedy(c, 0.1)),
                            ("nested_dp_tau0.1", lambda c: B.pairs_nested_dp(c, 0.1)),
                            ("deployed", lambda c: B.pairs_deployed(c, 0.1)),
                            ("threshold_tau0.5", lambda c: {(int(a), int(b)) for a, b in zip(*np.where(np.triu(c, B.MIN_SEP) >= 0.5))})):
                p = fn_(cm)
                h[dn] = dict(prf(p, gold), canon=canon_frac(p, seq)[0])
            h["top30"] = [(i, j, round(pr, 4), seq[i].upper() + seq[j].upper(),
                           (seq[i].upper().replace("T", "U") + seq[j].upper().replace("T", "U")) in CANON,
                           (i, j) in gold) for i, j, pr in topk_pairs(cm, 30)]
            rec[hn] = h
        report[name] = rec
        print("[done] %s L=%d" % (name, L), flush=True)
    json.dump(report, open(os.path.join(OUT, "forensics.json"), "w"), indent=2)
    print("saved", os.path.join(OUT, "forensics.json"))


if __name__ == "__main__":
    main()
