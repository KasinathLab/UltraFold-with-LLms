#!/usr/bin/env python3
"""PILOT / FALSIFIER for the pseudo-reactivity proposal.

Q: does OUR head's per-BASE paired/unpaired marginal carry signal that ViennaRNA's
   own per-base marginal does not already have?
If AUROC(ours) <= AUROC(physics) and a joint logistic gives ~0 weight to ours,
the whole "LLM as pseudo-SHAPE restraint" channel is dead.

Uses the CACHED maps in shape_benchmark/_forensics (no GPU, no model load).
"""
import json, os, glob
import numpy as np

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
FOR = os.path.join(HERE, "shape_benchmark", "_forensics")
DATA = os.path.join(HERE, "shape_benchmark", "data")
MIN_SEP = 4
RME7 = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]


def auroc(y, s):
    y = np.asarray(y, float); s = np.asarray(s, float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.empty(len(s)); order = np.argsort(s, kind="mergesort")
    sr = s[order]
    # average ranks for ties
    ranks = np.empty(len(s), float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sr[j + 1] == sr[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    r[order] = ranks
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rows = []
allo, allp, ally = [], [], []
for name in RME7:
    g = json.load(open(os.path.join(DATA, name, "gold.json")))
    seq = g["sequence"]; L = len(seq)
    gold = {(i, j) for i, j in map(tuple, g["pairs"]) if j - i >= MIN_SEP}
    y = np.zeros(L)
    for i, j in gold:
        y[i] = 1; y[j] = 1
    tier = "short" if L <= 150 else "medium"
    ours = np.load(os.path.join(FOR, "%s__%s.npy" % (name, "orig" if tier == "short" else "partD")))
    # deployed routing == orig for L<=150 else partD
    bpp = np.load(os.path.join(FOR, "%s__bpp.npy" % name))
    # mask |i-j| < MIN_SEP
    idx = np.arange(L)
    band = np.abs(idx[:, None] - idx[None, :]) < MIN_SEP
    o = ours.copy(); o[band] = 0.0
    p = bpp.copy(); p[band] = 0.0
    po_ours = np.clip(o.sum(1), 0, 1)      # our P(base i paired)
    po_phys = np.clip(p.sum(1), 0, 1)      # physics P(base i paired)
    a_o = auroc(y, po_ours); a_p = auroc(y, po_phys)
    rows.append((name, L, int(y.sum()), round(a_o, 4), round(a_p, 4), round(a_o - a_p, 4)))
    allo.append(po_ours); allp.append(po_phys); ally.append(y)

print("%-13s %5s %5s %8s %8s %8s" % ("molecule", "L", "npair", "AUROCour", "AUROCphy", "delta"))
for r in rows:
    print("%-13s %5d %5d %8.4f %8.4f %+8.4f" % r)

O = np.concatenate(allo); P = np.concatenate(allp); Y = np.concatenate(ally)
print("\nPOOLED n=%d  paired_frac=%.3f" % (len(Y), Y.mean()))
print("  AUROC ours   = %.4f" % auroc(Y, O))
print("  AUROC physics= %.4f" % auroc(Y, P))

# joint logistic: does ours add on top of physics?
from sklearn.linear_model import LogisticRegression
X1 = P.reshape(-1, 1)
X2 = np.stack([P, O], 1)
m1 = LogisticRegression(max_iter=2000).fit(X1, Y)
m2 = LogisticRegression(max_iter=2000).fit(X2, Y)
print("  logit(phys)      coef=%s  AUROC(in-sample)=%.4f" % (m1.coef_, auroc(Y, m1.decision_function(X1))))
print("  logit(phys,ours) coef=%s  AUROC(in-sample)=%.4f" % (m2.coef_, auroc(Y, m2.decision_function(X2))))

# leave-one-molecule-out honest check
accs = []
for k, name in enumerate(RME7):
    tr = [i for i in range(7) if i != k]
    Xtr = np.stack([np.concatenate([allp[i] for i in tr]), np.concatenate([allo[i] for i in tr])], 1)
    Ytr = np.concatenate([ally[i] for i in tr])
    Xte = np.stack([allp[k], allo[k]], 1); Yte = ally[k]
    mm = LogisticRegression(max_iter=2000).fit(Xtr, Ytr)
    a_joint = auroc(Yte, mm.decision_function(Xte))
    mp = LogisticRegression(max_iter=2000).fit(Xtr[:, :1], Ytr)
    a_phys = auroc(Yte, mp.decision_function(Xte[:, :1]))
    accs.append((name, round(a_phys, 4), round(a_joint, 4), round(a_joint - a_phys, 4)))
print("\nLOMO (train on 6, test on 1):  phys-only vs phys+ours")
for a in accs:
    print("  %-13s %.4f -> %.4f  (%+.4f)" % a)
print("  mean delta = %+.4f" % np.mean([a[3] for a in accs]))
