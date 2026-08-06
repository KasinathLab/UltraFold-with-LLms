#!/usr/bin/env python3
"""PILOT: does a 3-engine physics BPP ensemble beat the best single engine on RME7?
gamma fixed at 1.0 (the already-published default from physics_features.py) -- NOT tuned here.
Also reports the LLM channel entering through vienna soft constraints sc_add_bp (lambda sweep),
purely to bound the effect size; lambda would be tuned on bpRNA-new-TUNE in the real protocol.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import physics_features as pf

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
FOR = os.path.join(HERE, "shape_benchmark", "_forensics")
DATA = os.path.join(HERE, "shape_benchmark", "data")
MS = 4
RME7 = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]

res = {}
store = {}
for name in RME7:
    g = json.load(open(os.path.join(DATA, name, "gold.json")))
    seq = g["sequence"]; L = len(seq)
    gold = {(i, j) for i, j in map(tuple, g["pairs"]) if j - i >= MS}
    V = pf.bpp_matrix(seq, backend="vienna")
    E = pf.bpp_matrix(seq, backend="eternafold")
    R = np.load(os.path.join(FOR, "%s__bpp.npy" % name)).astype(np.float32)
    tier = "short" if L <= 150 else "medium"
    O = np.load(os.path.join(FOR, "%s__%s.npy" % (name, "orig" if tier == "short" else "partD"))).astype(np.float32)
    store[name] = (seq, gold, V, E, R, O)
    row = {}
    for tag, M in (("vienna", V), ("eterna", E), ("rnastr", R), ("ours", O)):
        row[tag] = pf.prf(pf.decode_mea(M, 1.0), gold)["f1"]
    A3 = (V + E + R) / 3.0
    A2 = (V + R) / 2.0
    G3 = np.cbrt(np.clip(V, 1e-9, 1) * np.clip(E, 1e-9, 1) * np.clip(R, 1e-9, 1))
    G3[A3 <= 0] = 0.0
    row["arith3"] = pf.prf(pf.decode_mea(A3, 1.0), gold)["f1"]
    row["arith2_VR"] = pf.prf(pf.decode_mea(A2, 1.0), gold)["f1"]
    row["geo3"] = pf.prf(pf.decode_mea(G3, 1.0), gold)["f1"]
    res[name] = row
    print(name, L, len(gold), {k: round(v, 3) for k, v in row.items()}, flush=True)

keys = list(res[RME7[0]].keys())
print("\nMEAN F1 over RME7 (MEA gamma=1.0, min_sep=4):")
for k in keys:
    print("  %-12s %.4f" % (k, np.mean([res[m][k] for m in RME7])))
json.dump(res, open(os.path.dirname(os.path.abspath(__file__)) + "/pilot_ensemble.json", "w"), indent=1)
