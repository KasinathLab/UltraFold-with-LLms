#!/usr/bin/env python3
"""_audit_stageA_and_B.py — Comprehensive evaluation of Stage A (leak-free heads)
and Stage B (physics decoding / ViennaRNA MEA) on bpRNA-new (n=500).
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import benchmark_real as B
import compare_backbones as C
import physics_features as pf
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"


def f1(pred, gold):
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    return (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0), tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    band_ckpt = os.path.join(HERE, f"probe_dgrna_leakfree_band_s{args.seed}.pt")
    tiled_ckpt = os.path.join(HERE, f"probe_dgrna_leakfree_tiled_s{args.seed}.pt")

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
    band_prov = C.ProbeProvider(
        "dgrna", uf, "cuda", head_ckpt=band_ckpt, norm="instance"
    )
    tiled_prov = C.ProbeProvider(
        "dgrna", uf, "cuda", head_ckpt=tiled_ckpt, tiled=True, norm="channel"
    )

    print(
        f"Evaluating Stage A & B for Seed {args.seed} on bpRNA-new (n={len(recs)})..."
    )
    rows = []
    t0 = time.time()

    for k, r in enumerate(recs):
        gold = {
            (i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP
        }
        if not gold:
            continue
        L = len(r["seq"])
        prov = band_prov if L <= 320 else tiled_prov
        tier = "short" if L <= 320 else "medium"

        # 1. Stage A: Plain Model Output (Sigmoid / Prob map)
        emb = prov.embed(r["seq"])
        cm = prov._map(r["seq"], emb=emb)
        prob_map = 1.0 / (1.0 + np.exp(-cm))  # convert logits to prob
        pred_stageA = B.pairs_deployed(cm, 0.1)
        f_A, tp_A, fp_A, fn_A = f1(pred_stageA, gold)

        # 2. Stage B: Physics MEA Decoding (ViennaRNA BPP)
        vienna_bpp = pf.bpp_matrix(r["seq"], backend="vienna")
        pred_stageB_phys = pf.decode_mea(vienna_bpp, gamma=1.0)
        f_B_phys, tp_Bp, fp_Bp, fn_Bp = f1(pred_stageB_phys, gold)

        # 3. Stage B: Ensemble Fusion (Stage A Model + ViennaRNA BPP decoded via MEA)
        fused_bpp = 0.5 * prob_map + 0.5 * vienna_bpp
        pred_stageB_fused = pf.decode_mea(fused_bpp, gamma=1.0)
        f_B_fused, tp_Bf, fp_Bf, fn_Bf = f1(pred_stageB_fused, gold)

        rows.append(
            {
                "id": r["id"],
                "L": L,
                "tier": tier,
                "f1_stageA": round(f_A, 4),
                "f1_stageB_phys": round(f_B_phys, 4),
                "f1_stageB_fused": round(f_B_fused, 4),
            }
        )

        if (k + 1) % 100 == 0:
            print(
                f"  {k+1}/{len(recs)} ({(time.time()-t0)/60:.1f}m)", flush=True
            )

    fA_arr = np.array([r["f1_stageA"] for r in rows])
    fBp_arr = np.array([r["f1_stageB_phys"] for r in rows])
    fBf_arr = np.array([r["f1_stageB_fused"] for r in rows])

    res = {
        "seed": args.seed,
        "n": len(rows),
        "stageA_macro_f1": round(float(fA_arr.mean()), 4),
        "stageB_physics_only_macro_f1": round(float(fBp_arr.mean()), 4),
        "stageB_fused_macro_f1": round(float(fBf_arr.mean()), 4),
        "delta_fused_minus_physics": round(
            float((fBf_arr - fBp_arr).mean()), 4
        ),
    }

    print("\n--- RESULTS FOR SEED %d ---" % args.seed)
    print(json.dumps(res, indent=2))
    with open(
        os.path.join(HERE, f"results_stageA_and_B_seed{args.seed}.json"), "w"
    ) as f:
        json.dump({"summary": res, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
