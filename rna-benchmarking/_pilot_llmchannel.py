#!/usr/bin/env python3
"""PILOT: bound the effect size of the LLM channel on top of the 3-engine physics ensemble.
Two entry points:
  (A) energy-space: vienna fc.sc_add_bp(matrix) with dG_ij = -kT*lam*log(p_ij_llm/p0), clipped.
      lam=0 is exactly pure vienna (null).
  (B) probability-space 4th ensemble member with weight w (w=0 = pure 3-engine ensemble).
NOTE: this is an effect-size probe on the TEST molecules; in the real protocol lam/w are
tuned on bpRNA-new-TUNE. Reported as a bound, not a result.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import physics_features as pf
import RNA

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
FOR = os.path.join(HERE, "shape_benchmark", "_forensics")
DATA = os.path.join(HERE, "shape_benchmark", "data")
MS = 4
RME7 = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]
KT = 0.6163  # kcal/mol at 37C
P0 = 0.02    # reference pair prob (prior odds); dG=0 when p_llm == P0
CLIP = 1.5   # kcal/mol


def vienna_bpp_with_sc(seq, Ollm=None, lam=0.0, clip=CLIP):
    s = pf._clean(seq); L = len(s)
    fc = RNA.fold_compound(s)
    if Ollm is not None and lam > 0:
        M = np.zeros((L + 1, L + 1), dtype=np.float64)
        p = np.clip(Ollm, 1e-6, 1 - 1e-6)
        dg = -KT * lam * np.log(p / P0)
        dg = np.clip(dg, -clip, clip)
        M[1:, 1:] = dg
        fc.sc_add_bp(M.tolist())
    fc.pf()
    bp = fc.bpp()
    P = np.zeros((L, L), dtype=np.float32)
    for i in range(1, L + 1):
        row = bp[i]
        for j in range(i + 1, L + 1):
            if row[j] > 0:
                P[i - 1, j - 1] = row[j]
    return P + P.T


data = {}
for name in RME7:
    g = json.load(open(os.path.join(DATA, name, "gold.json")))
    seq = g["sequence"]; L = len(seq)
    gold = {(i, j) for i, j in map(tuple, g["pairs"]) if j - i >= MS}
    E = pf.bpp_matrix(seq, backend="eternafold")
    R = np.load(os.path.join(FOR, "%s__bpp.npy" % name)).astype(np.float32)
    tier = "short" if L <= 150 else "medium"
    O = np.load(os.path.join(FOR, "%s__%s.npy" % (name, "orig" if tier == "short" else "partD"))).astype(np.float32)
    data[name] = (seq, gold, E, R, O)

print("=== (A) energy-space: vienna+sc_add_bp(LLM), then 3-engine arith ensemble, MEA g=1 ===")
for lam in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
    f1s = []
    for name in RME7:
        seq, gold, E, R, O = data[name]
        V = vienna_bpp_with_sc(seq, O, lam)
        A = (V + E + R) / 3.0
        f1s.append(pf.prf(pf.decode_mea(A, 1.0), gold)["f1"])
    print("  lam=%.2f  mean F1=%.4f   per-mol=%s" % (lam, np.mean(f1s), [round(x, 3) for x in f1s]), flush=True)

print("\n=== (B) probability-space: (1-w)*mean(V,E,R) + w*ours, MEA g=1 ===")
Vbase = {n: vienna_bpp_with_sc(data[n][0], None, 0.0) for n in RME7}
for w in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
    f1s = []
    for name in RME7:
        seq, gold, E, R, O = data[name]
        A = (Vbase[name] + E + R) / 3.0
        M = (1 - w) * A + w * O
        f1s.append(pf.prf(pf.decode_mea(M, 1.0), gold)["f1"])
    print("  w=%.2f  mean F1=%.4f   per-mol=%s" % (w, np.mean(f1s), [round(x, 3) for x in f1s]), flush=True)

print("\n=== (C) gamma sensitivity of the pure 3-engine ensemble ===")
for gam in [0.5, 1.0, 1.5, 2.0, 3.0, 6.0]:
    f1s = []
    for name in RME7:
        seq, gold, E, R, O = data[name]
        A = (Vbase[name] + E + R) / 3.0
        f1s.append(pf.prf(pf.decode_mea(A, gam), gold)["f1"])
    print("  gamma=%.1f  mean F1=%.4f" % (gam, np.mean(f1s)), flush=True)
