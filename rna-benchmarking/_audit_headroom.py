#!/usr/bin/env python3
"""Headroom analysis on the bpRNA-new n=500 cross-family subsample:
  * EternaFold/CONTRAfold (the strongest cheap 'physics-ish' baseline) on the SAME sequences
  * oracle-select(ours, physics) = upper bound of any per-sequence gating scheme
  * pair-level complementarity: what fraction of gold pairs does EACH method uniquely recover
This bounds how much a physics-hybrid could possibly buy us."""
import json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
RS = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
DP = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
ENV = dict(os.environ, PATH=RS + ":" + os.environ.get("PATH", ""), DATAPATH=DP)
EF = "/mnt/work_1/vemu9934/UltraFold-with-LLms/tools/physics/EternaFold/src/contrafold"


def f1(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    return (2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0)


def ct_pairs(p):
    pr = set()
    for ln in open(p):
        q = ln.split()
        if len(q) >= 6 and q[0].isdigit():
            try: i, j = int(q[0]), int(q[4])
            except ValueError: continue
            if j > i: pr.add((i-1, j-1))
    return {(i, j) for i, j in pr if j - i >= B.MIN_SEP}


def rnastructure(seq):
    with tempfile.TemporaryDirectory() as d:
        fa = os.path.join(d, "s.fa"); ct = os.path.join(d, "s.ct")
        open(fa, "w").write(">s\n" + seq + "\n")
        subprocess.run([os.path.join(RS, "Fold"), fa, ct, "-m", "1"], env=ENV,
                       capture_output=True, text=True, timeout=1800)
        return ct_pairs(ct) if os.path.exists(ct) and os.path.getsize(ct) else set()


def eternafold(seq):
    with tempfile.TemporaryDirectory() as d:
        fa = os.path.join(d, "s.fa")
        open(fa, "w").write(">s\n" + seq + "\n")
        r = subprocess.run([EF, "predict", fa], capture_output=True, text=True, timeout=1800)
        db = None
        for ln in r.stdout.splitlines():
            s = ln.strip()
            if s and set(s) <= set(".()<>{}[]") and len(s) == len(seq): db = s
        return {(i, j) for i, j in B.db_to_pairs(db) if j - i >= B.MIN_SEP} if db else set()


ph = json.load(open(os.path.join(HERE, "_audit_physics_bprnanew.json")))
ours = json.load(open(os.path.join(HERE, "_audit_ours_bprnanew.json")))
ids = [r["id"] for r in ours["per_seq"]]
ours_f1 = {r["id"]: r["f1"] for r in ours["per_seq"]}
phys_f1 = {r["id"]: r["f1"] for r in ph["per_seq"]}
ds = load_dataset("multimolecule/bprna-new")["test"]
recs = {e["id"]: (C._norm(e["sequence"]), e["secondary_structure"]) for e in ds if e["id"] in set(ids)}

seqs = [recs[i][0] for i in ids]
golds = [{(a, b) for a, b in B.db_to_pairs(recs[i][1]) if b - a >= B.MIN_SEP} for i in ids]

print(f"[ef] running EternaFold on {len(seqs)} seqs", flush=True)
t0 = time.time()
have_ef = os.path.exists(EF)
if have_ef:
    with ThreadPoolExecutor(max_workers=10) as ex:
        ef_pred = list(ex.map(eternafold, seqs))
    ef = np.array([f1(p, g) for p, g in zip(ef_pred, golds)])
    print(f"  EternaFold macro-F1 {ef.mean():.4f} ({(time.time()-t0)/60:.1f}m)")
else:
    ef = None; print("  EternaFold binary MISSING at", EF)

o = np.array([ours_f1[i] for i in ids]); p = np.array([phys_f1[i] for i in ids])
res = {"n": len(ids), "ours": round(float(o.mean()), 4), "rnastructure": round(float(p.mean()), 4)}
if ef is not None:
    res["eternafold"] = round(float(ef.mean()), 4)
    res["oracle_ours_or_eternafold"] = round(float(np.maximum(o, ef).mean()), 4)
    res["oracle_all_three"] = round(float(np.maximum(np.maximum(o, p), ef).mean()), 4)
    res["oracle_two_physics"] = round(float(np.maximum(p, ef).mean()), 4)
res["oracle_ours_or_rnastructure"] = round(float(np.maximum(o, p).mean()), 4)
res["ours_beats_rnastructure_frac"] = round(float((o > p).mean()), 4)
res["ours_beats_by_gt0.1_frac"] = round(float((o > p + 0.1).mean()), 4)

# pair-level complementarity vs RNAstructure
print("[pairs] recomputing our pair sets for complementarity...", flush=True)
uf = B.load_engine("/mnt/work_1/vemu9934/UltraFold-with-LLms/src/ultrafold/Ultrafold.py")
short = C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=os.path.join(HERE, "probe_dgrna.pt"), norm="instance")
tiled = C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=os.path.join(HERE, "probe_dgrna_tiled_partD.pt"),
                        tiled=True, norm="channel")
with ThreadPoolExecutor(max_workers=10) as ex:
    rs_pred = list(ex.map(rnastructure, seqs))
our_pred = []
for s in seqs:
    prov = short if len(s) <= 150 else tiled
    our_pred.append(B.pairs_deployed(prov._map(s, emb=prov.embed(s)), 0.1))

G = sum(len(g) for g in golds)
only_ours = sum(len((op & g) - rp) for op, rp, g in zip(our_pred, rs_pred, golds))
only_rs = sum(len((rp & g) - op) for op, rp, g in zip(our_pred, rs_pred, golds))
both = sum(len(op & rp & g) for op, rp, g in zip(our_pred, rs_pred, golds))
union_f1 = float(np.mean([f1(op | rp, g) for op, rp, g in zip(our_pred, rs_pred, golds)]))
inter_f1 = float(np.mean([f1(op & rp, g) for op, rp, g in zip(our_pred, rs_pred, golds)]))
res["gold_pairs"] = G
res["gold_recovered_only_by_ours"] = only_ours
res["gold_recovered_only_by_rnastructure"] = only_rs
res["gold_recovered_by_both"] = both
res["gold_recovered_by_neither"] = G - only_ours - only_rs - both
res["union_macro_f1"] = round(union_f1, 4)
res["intersection_macro_f1"] = round(inter_f1, 4)
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(HERE, "_audit_headroom.json"), "w"), indent=2)
