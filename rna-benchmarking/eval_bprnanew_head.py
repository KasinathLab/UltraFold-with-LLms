#!/usr/bin/env python3
"""Cross-family bpRNA-new eval for ARBITRARY probe heads (parametrized copy of _audit_ours_bprnanew.py).
Same n=500 subsample + same physics floor (_audit_physics_bprnanew.json) so the comparison is paired.

    ./.venv/bin/python eval_bprnanew_head.py \
        --band probe_dgrna_leakfree_band_s0.pt --tiled probe_dgrna_leakfree_tiled_s0.pt \
        --out _eval_bprnanew_leakfree_s0.json
"""
import argparse, json, os, sys, time
import numpy as np
HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--band", required=True, help="band/short head checkpoint (L<=150 routing)")
ap.add_argument("--tiled", required=True, help="tiled head checkpoint (L>150 routing)")
ap.add_argument("--out", default=os.path.join(HERE, "_eval_bprnanew_head.json"))
args = ap.parse_args()

phys = json.load(open(os.path.join(HERE, "_audit_physics_bprnanew.json")))
want = {r["id"]: r["f1"] for r in phys["per_seq"]}
ds = load_dataset("multimolecule/bprna-new")["test"]
recs = [{"id": e["id"], "seq": C._norm(e["sequence"]), "ss": e["secondary_structure"]}
        for e in ds if e["id"] in want]
recs.sort(key=lambda r: r["id"])
print(f"[ours] {len(recs)} sequences (same as physics subsample)", flush=True)

uf = B.load_engine("/mnt/work_1/vemu9934/UltraFold-with-LLms/src/ultrafold/Ultrafold.py")
# norm is auto-resolved from each checkpoint's .json sidecar (Stage-0 anti-silent-misload fix)
short = C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=args.band, norm="instance")
tiled = C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=args.tiled, tiled=True, norm="channel")
print(f"[heads] band={os.path.basename(args.band)} tiled={os.path.basename(args.tiled)}", flush=True)


def f1(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    return (2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0), tp, fp, fn


rows = []; t0 = time.time()
for k, r in enumerate(recs):
    gold = {(i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
    if not gold: continue
    L = len(r["seq"])
    prov = short if L <= 150 else tiled
    emb = prov.embed(r["seq"])
    cm = prov._map(r["seq"], emb=emb)
    pred = B.pairs_deployed(cm, 0.1)
    f, tp, fp, fn = f1(pred, gold)
    rows.append({"id": r["id"], "L": L, "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn,
                 "phys_f1": want[r["id"]], "tier": "short" if L <= 150 else "medium"})
    if (k+1) % 100 == 0: print(f"  {k+1}/{len(recs)} ({(time.time()-t0)/60:.1f}m)", flush=True)

per = np.array([r["f1"] for r in rows]); ph = np.array([r["phys_f1"] for r in rows])
tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
se = float(per.std(ddof=1)/np.sqrt(len(per)))
d = per - ph; dse = float(d.std(ddof=1)/np.sqrt(len(d)))
summary = {"band": os.path.basename(args.band), "tiled": os.path.basename(args.tiled),
           "n": len(rows), "ours_micro_f1": round(2*tp/(2*tp+fp+fn), 4),
           "ours_macro_f1": round(float(per.mean()), 4), "ours_macro_se": round(se, 4),
           "ours_macro_ci95": [round(per.mean()-1.96*se, 4), round(per.mean()+1.96*se, 4)],
           "physics_macro_f1": round(float(ph.mean()), 4),
           "delta_ours_minus_physics": round(float(d.mean()), 4),
           "delta_se": round(dse, 4),
           "delta_ci95": [round(d.mean()-1.96*dse, 4), round(d.mean()+1.96*dse, 4)],
           "ours_frac_zero": round(float((per == 0).mean()), 4),
           "win_rate_vs_physics": round(float((per > ph).mean()), 4)}
for t in ("short", "medium"):
    s = [r for r in rows if r["tier"] == t]
    if s: summary[f"macro_{t}"] = {"n": len(s), "ours": round(float(np.mean([x['f1'] for x in s])), 4),
                                   "physics": round(float(np.mean([x['phys_f1'] for x in s])), 4)}
print(json.dumps(summary, indent=2))
json.dump({"summary": summary, "per_seq": rows}, open(args.out, "w"), indent=2)
print(f"[saved] {os.path.basename(args.out)}")
