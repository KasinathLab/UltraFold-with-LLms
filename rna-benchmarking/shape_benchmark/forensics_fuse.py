#!/usr/bin/env python3
"""Correct AUC + a cheap late-fusion probe: does BPP x our-map beat either alone?"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); OUT = os.path.join(HERE, "_forensics")
RNAS = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]


def auc(sc, y):
    o = np.argsort(-sc); yy = y[o]
    npos, nneg = int(yy.sum()), int((~yy).sum())
    above = np.cumsum(~yy)[yy].sum()
    return 1.0 - above / (npos * nneg)


def f1(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold)
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def main():
    rows = []
    hdr = ("%-12s | %-22s | %-22s | %-40s" % ("rna", "AUC (ours / bpp)", "topN-rec (ours/bpp)", "F1 nestedDP: ours / bpp / geo / w=.5"))
    print(hdr); print("-" * len(hdr))
    agg = {k: [] for k in ["ours", "bpp", "geo", "mix"]}
    aucs = {"ours": [], "bpp": []}
    for n in RNAS:
        g = json.load(open(os.path.join(DATA, n, "gold.json")))
        seq = g["sequence"].upper().replace("T", "U"); L = len(seq)
        gold = {(int(i), int(j)) for i, j in g["pairs"] if int(j) - int(i) >= B.MIN_SEP}
        hn = "orig" if L <= 150 else "partD"
        cm = np.load(os.path.join(OUT, "%s__%s.npy" % (n, hn))).astype(np.float64)
        bp = np.load(os.path.join(OUT, "%s__bpp.npy" % n)).astype(np.float64)
        iu = np.triu_indices(L, k=B.MIN_SEP)
        key = {(int(x), int(yy)): t for t, (x, yy) in enumerate(zip(iu[0], iu[1]))}
        y = np.zeros(len(iu[0]), bool)
        for p_ in gold:
            if p_ in key: y[key[p_]] = True
        a, b = cm[iu], bp[iu]
        Aa, Ab = auc(a, y), auc(b, y)
        aucs["ours"].append(Aa); aucs["bpp"].append(Ab)
        k = len(gold)
        ra = y[np.argsort(-a)[:k]].sum() / k
        rb = y[np.argsort(-b)[:k]].sum() / k
        geo = np.sqrt(np.clip(cm, 1e-9, 1) * np.clip(bp, 1e-9, 1))
        mix = 0.5 * cm + 0.5 * bp
        F = {}
        for nm, M in (("ours", cm), ("bpp", bp), ("geo", geo), ("mix", mix)):
            F[nm] = f1(B.pairs_nested_dp(M, 0.1 if nm != "geo" else 0.03), gold)
            agg[nm].append(F[nm])
        print("%-12s | %8.4f / %8.4f | %8.3f / %8.3f | %.3f / %.3f / %.3f / %.3f" %
              (n, Aa, Ab, ra, rb, F["ours"], F["bpp"], F["geo"], F["mix"]))
    print("-" * len(hdr))
    print("MEAN         | %8.4f / %8.4f |                     | %.3f / %.3f / %.3f / %.3f" %
          (np.mean(aucs["ours"]), np.mean(aucs["bpp"]),
           np.mean(agg["ours"]), np.mean(agg["bpp"]), np.mean(agg["geo"]), np.mean(agg["mix"])))


if __name__ == "__main__":
    main()
