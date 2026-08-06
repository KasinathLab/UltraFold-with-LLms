#!/usr/bin/env python3
"""Decoder sweep + canonical-mask ablation on the cached forensic contact maps."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "_forensics")
DATA = os.path.join(HERE, "data")
RNAS = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]
CANON = {"AU", "UA", "GC", "CG", "GU", "UG"}


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0, p, r


def canon_mask(seq):
    s = seq.upper().replace("T", "U")
    L = len(s)
    M = np.zeros((L, L), np.float32)
    for i in range(L):
        for j in range(L):
            if (s[i] + s[j]) in CANON:
                M[i, j] = 1.0
    return M


def thr(cm, tau):
    return {(int(a), int(b)) for a, b in zip(*np.where(np.triu(cm, B.MIN_SEP) >= tau))}


def main():
    rows = {}
    for head in ["deployed", "orig", "partD"]:
        res = {}
        for n in RNAS:
            g = json.load(open(os.path.join(DATA, n, "gold.json")))
            seq = g["sequence"]; L = len(seq)
            gold = {(int(i), int(j)) for i, j in g["pairs"] if int(j) - int(i) >= B.MIN_SEP}
            hn = ("orig" if L <= 150 else "partD") if head == "deployed" else head
            cm = np.load(os.path.join(OUT, "%s__%s.npy" % (n, hn)))
            M = canon_mask(seq)
            variants = {}
            for tau in (0.1, 0.3, 0.5, 0.7, 0.9):
                variants["thr@%.1f" % tau] = thr(cm, tau)
                variants["greedy@%.1f" % tau] = B.pairs_greedy(cm, tau)
                variants["nestedDP@%.1f" % tau] = B.pairs_nested_dp(cm, tau)
                variants["nestedDP_canon@%.1f" % tau] = B.pairs_nested_dp(cm * M, tau)
                variants["greedy_canon@%.1f" % tau] = B.pairs_greedy(cm * M, tau)
            # centered DP: subtract 0.5 so weak pairs cost score (classic Nussinov-with-prior)
            for off in (0.3, 0.5):
                cm2 = cm - off
                variants["nestedDP_center%.1f" % off] = B.pairs_nested_dp(np.maximum(cm2, 0) + (cm2 < 0) * -1e9 * 0, 1e-9) if False else None
            variants = {k: v for k, v in variants.items() if v is not None}
            res[n] = {k: prf(v, gold) + (len(v),) for k, v in variants.items()}
        rows[head] = res
    json.dump(rows, open(os.path.join(OUT, "decoder_sweep.json"), "w"), indent=2)
    # print mean F1 per variant
    for head, res in rows.items():
        keys = sorted(res[RNAS[0]].keys())
        print("=== head route: %s ===" % head)
        best = sorted(keys, key=lambda k: -np.mean([res[n][k][0] for n in RNAS]))
        for k in best[:14]:
            print("  %-24s meanF1=%.4f  meanP=%.4f meanR=%.4f   per-RNA: %s" % (
                k, np.mean([res[n][k][0] for n in RNAS]), np.mean([res[n][k][1] for n in RNAS]),
                np.mean([res[n][k][2] for n in RNAS]),
                " ".join("%.2f" % res[n][k][0] for n in RNAS)))
        print()


if __name__ == "__main__":
    main()
