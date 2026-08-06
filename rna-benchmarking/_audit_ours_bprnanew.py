#!/usr/bin/env python3
"""Score the CURRENT deployed heads on the SAME bpRNA-new subsample used for the physics floor.
This is our honest cross-family number today, at n=500 instead of n=7."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
phys = json.load(open(os.path.join(HERE, "_audit_physics_bprnanew.json")))
want = {r["id"]: r["f1"] for r in phys["per_seq"]}

ds = load_dataset("multimolecule/bprna-new")["test"]
recs = [{"id": e["id"], "seq": C._norm(e["sequence"]), "ss": e["secondary_structure"]}
        for e in ds if e["id"] in want]
recs.sort(key=lambda r: r["id"])
print(f"[ours] {len(recs)} sequences (same as physics subsample)", flush=True)

uf = B.load_engine("/mnt/work_1/vemu9934/UltraFold-with-LLms/src/ultrafold/Ultrafold.py")
short = C.ProbeProvider("dgrna", uf, "cuda",
                        head_ckpt=os.path.join(HERE, "probe_dgrna.pt"), norm="instance")
tiled = C.ProbeProvider("dgrna", uf, "cuda",
                        head_ckpt=os.path.join(HERE, "probe_dgrna_tiled_partD.pt"),
                        tiled=True, norm="channel")


def f1(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    return (2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0), tp, fp, fn


rows = []; t0 = time.time()
for k, r in enumerate(recs):
    gold = {(i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
    if not gold: continue
    L = len(r["seq"])
    prov = short if L <= 150 else tiled           # the deployed tier routing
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
summary = {"n": len(rows), "ours_micro_f1": round(2*tp/(2*tp+fp+fn), 4),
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
json.dump({"summary": summary, "per_seq": rows},
          open(os.path.join(HERE, "_audit_ours_bprnanew.json"), "w"), indent=2)
print("[saved] _audit_ours_bprnanew.json")
