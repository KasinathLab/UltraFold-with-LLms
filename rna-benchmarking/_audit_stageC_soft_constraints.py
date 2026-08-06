#!/usr/bin/env python3
"""_audit_stageC_soft_constraints.py — Evaluates Energy-Space Soft Constraints
(ViennaRNA sc_add_bp with neural probabilities as dG soft constraints) on bpRNA-new (n=500).
"""

import json
import os
import sys
import time
import numpy as np
import RNA

sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import benchmark_real as B
import compare_backbones as C
import physics_features as pf
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
KT = 0.6163  # kcal/mol at 37C
P0 = 0.02  # reference pair probability
CLIP = 1.5  # max dG shift in kcal/mol


def f1(pred, gold):
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    return (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)


def vienna_bpp_with_sc(seq, Ollm=None, lam=0.0, clip=CLIP):
    s = pf._clean(seq)
    L = len(s)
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


def main():
    phys = json.load(open(os.path.join(HERE, "_audit_physics_bprnanew.json")))
    want = {r["id"]: r["f1"] for r in phys["per_seq"]}

    ds = load_dataset("multimolecule/bprna-new")["test"]
    recs = [
        {
            "id": e["id"],
            "seq": C._norm(e["sequence"]),
            "ss": e["secondary_structure"],
        }
        for e in ds
        if e["id"] in want
    ]
    recs.sort(key=lambda r: r["id"])

    uf = B.load_engine(
        "/mnt/work_1/vemu9934/UltraFold-with-LLms/src/ultrafold/Ultrafold.py"
    )

    lambdas = [0.0, 0.1, 0.25, 0.5, 1.0]

    for seed in [0, 1, 2]:
        band_ckpt = os.path.join(HERE, f"probe_dgrna_leakfree_band_s{seed}.pt")
        tiled_ckpt = os.path.join(HERE, f"probe_dgrna_leakfree_tiled_s{seed}.pt")

        band_prov = C.ProbeProvider(
            "dgrna", uf, "cuda", head_ckpt=band_ckpt, norm="instance"
        )
        tiled_prov = C.ProbeProvider(
            "dgrna", uf, "cuda", head_ckpt=tiled_ckpt, tiled=True, norm="channel"
        )

        print(
            f"\n=== Evaluating Energy-Space Soft Constraints for Seed {seed} (n={len(recs)}) ==="
        )
        scores_by_lam = {lam: [] for lam in lambdas}

        t0 = time.time()
        for k, r in enumerate(recs):
            gold = {
                (i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP
            }
            if not gold:
                continue
            L = len(r["seq"])
            prov = band_prov if L <= 320 else tiled_prov

            emb = prov.embed(r["seq"])
            cm = prov._map(r["seq"], emb=emb)
            prob_map = 1.0 / (1.0 + np.exp(-cm))

            for lam in lambdas:
                if lam == 0.0:
                    bpp = pf.bpp_matrix(r["seq"], backend="vienna")
                else:
                    bpp = vienna_bpp_with_sc(r["seq"], prob_map, lam=lam)
                pred = pf.decode_mea(bpp, gamma=1.0)
                scores_by_lam[lam].append(f1(pred, gold))

            if (k + 1) % 100 == 0:
                print(
                    f"  {k+1}/{len(recs)} ({(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

        summary = {
            f"lambda_{lam:.2f}": round(float(np.mean(scores_by_lam[lam])), 4)
            for lam in lambdas
        }
        print(f"Seed {seed} Macro-F1 across Lambda values:", summary)
        with open(
            os.path.join(HERE, f"results_soft_constraints_seed{seed}.json"), "w"
        ) as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
