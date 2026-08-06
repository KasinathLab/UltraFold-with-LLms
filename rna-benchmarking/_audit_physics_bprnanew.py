#!/usr/bin/env python3
"""Physics floor (RNAstructure Fold, sequence-only) on a deterministic subsample of bpRNA-new.
This is the number our model has to beat on a genuinely cross-family set."""
import json, os, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

RS = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
DP = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
ENV = dict(os.environ, PATH=RS + ":" + os.environ.get("PATH", ""), DATAPATH=DP)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
MAXLEN = int(sys.argv[2]) if len(sys.argv) > 2 else 320


def ct_pairs(p):
    pr = set()
    for ln in open(p):
        q = ln.split()
        if len(q) >= 6 and q[0].isdigit():
            try: i, j = int(q[0]), int(q[4])
            except ValueError: continue
            if j > i: pr.add((i - 1, j - 1))
    return {(i, j) for i, j in pr if j - i >= B.MIN_SEP}


def fold(seq):
    with tempfile.TemporaryDirectory() as d:
        fa = os.path.join(d, "s.fa"); ct = os.path.join(d, "s.ct")
        open(fa, "w").write(">s\n" + seq + "\n")
        subprocess.run([os.path.join(RS, "Fold"), fa, ct, "-m", "1"], env=ENV,
                       capture_output=True, text=True, timeout=1800)
        return ct_pairs(ct) if os.path.exists(ct) and os.path.getsize(ct) else set()


def f1(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0, tp, fp, fn


ds = load_dataset("multimolecule/bprna-new")["test"]
recs = [{"id": e["id"], "seq": C._norm(e["sequence"]), "ss": e["secondary_structure"]} for e in ds]
recs = [r for r in recs if len(r["seq"]) <= MAXLEN]
recs.sort(key=lambda r: r["id"])
step = max(1, len(recs) // N)
sample = recs[::step][:N]
print(f"[phys] bpRNA-new <= {MAXLEN}nt: {len(recs)} -> sampling {len(sample)}", flush=True)

golds = []
keep = []
for r in sample:
    g = {(i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
    if g: golds.append(g); keep.append(r)
t0 = time.time()
with ThreadPoolExecutor(max_workers=10) as ex:
    preds = list(ex.map(lambda r: fold(r["seq"]), keep))
print(f"[phys] folded {len(keep)} in {(time.time()-t0)/60:.1f}m", flush=True)

per = []; mi = [0, 0, 0]
for p, g in zip(preds, golds):
    f, tp, fp, fn = f1(p, g); per.append(f); mi[0] += tp; mi[1] += fp; mi[2] += fn
tp, fp, fn = mi
micro = 2 * tp / (2 * tp + fp + fn)
macro = float(np.mean(per))
se = float(np.std(per, ddof=1) / np.sqrt(len(per)))
L = np.array([len(r["seq"]) for r in keep])
out = {"n": len(per), "micro_f1": round(micro, 4), "macro_f1": round(macro, 4),
       "macro_se": round(se, 4), "macro_ci95": [round(macro - 1.96*se, 4), round(macro + 1.96*se, 4)],
       "len_med": int(np.median(L)), "len_max": int(L.max()),
       "frac_zero_f1": round(float(np.mean(np.array(per) == 0)), 4)}
print(json.dumps(out, indent=2))
json.dump({"summary": out, "per_seq": [{"id": r["id"], "L": len(r["seq"]), "f1": round(f, 4)}
                                       for r, f in zip(keep, per)]},
          open("/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/_audit_physics_bprnanew.json", "w"), indent=2)
print("[saved] _audit_physics_bprnanew.json")
