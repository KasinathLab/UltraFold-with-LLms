#!/usr/bin/env python
"""
rinalmo_tau_ablation.py — paper-faithful tau ablation for RiNALMo on the 20%
ArchiveII+RNAStralign sample (seed 1016).

The RiNALMo paper does NOT hard-code tau=0.5; it TUNES the threshold on a
validation set for a "balanced pairing ratio". This script reproduces that:
  * stratified val(30%)/test(70%) split by (dataset,family,tier);
  * per-tier adaptive windows from the sweep (short=full pass, medium=400, long/xl=200);
  * ONE batched-GPU inference pass -> merged contact map per sequence (maps cached
    to RAM /dev/shm); small windows (200) are batched (bs=32), large (400) sequential;
  * one greedy max-weight matching pass per map RECORDS each accepted pair's prob,
    so the entire tau grid is decoded for FREE (pairs@tau = accepted with prob>=tau);
  * decode parallelised across all CPU cores;
  * on VAL pick (a) balanced-pairing-ratio tau and (b) val-F1-max tau; report TEST
    per-tier micro/macro F1 at those tau, the full tau curve, and the tau=0.5 baseline.

GPU: batched bf16 + expandable_segments. RAM: maps in /dev/shm. CPU: decode Pool.
Out: results_tau_ablation.json
"""
from __future__ import annotations
import os, sys, json, time, argparse, shutil
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
from collections import defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
from datasets import load_dataset

WIN_BY_TIER = {"short": None, "medium": 400, "long": 200, "xl": 200}  # None = full single pass
OVL = 0.75
BS = {200: 32, 400: 4, None: 1}     # safe batch sizes (W=400 batching hurts -> tiny)
TAU_GRID = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
TAU_MIN = 0.02
TIERS = ["short", "medium", "long", "xl"]
SHM = "/dev/shm/rinalmo_tau_maps"

tok = model = None
def step_for(win): return max(1, int(round(win * (1 - OVL))))


def batched_forward(seqs, device="cuda"):
    import torch
    enc = tok(list(seqs), return_tensors="pt", padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**enc)
    probs = model.postprocess(outputs=out, input_ids=enc["input_ids"]).float().cpu().numpy()
    while probs.ndim > 3:
        probs = probs[..., 0] if probs.shape[-1] == 1 else probs.squeeze(-1)
    res = []
    for b, s in enumerate(seqs):
        L = len(s); cm = probs[b, :L, :L]; res.append((cm + cm.T) / 2.0)
    return res


def merged_map(seq, tier, device="cuda"):
    win = WIN_BY_TIER[tier]; L = len(seq)
    if win is None or L <= win:
        return batched_forward([seq], device)[0]
    step = step_for(win); bs = BS[win]
    starts = list(range(0, max(1, L - win + 1), step))
    if starts[-1] != L - win:
        starts.append(L - win)
    subs = [seq[s:min(s + win, L)] for s in starts]
    acc = np.zeros((L, L), np.float32); cnt = np.zeros((L, L), np.float32)
    for i in range(0, len(subs), bs):
        for j, cm in enumerate(batched_forward(subs[i:i + bs], device)):
            s = starts[i + j]; w = cm.shape[0]
            acc[s:s + w, s:s + w] += cm; cnt[s:s + w, s:s + w] += 1.0
    cnt[cnt == 0] = 1.0
    return acc / cnt


# ---- parallel decode worker: one greedy pass records accepted-pair probs --------
def greedy_record(path, min_sep=4, tau_min=TAU_MIN):
    cm = np.load(path).astype(np.float32)
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    p = cm[iu]
    sel = np.nonzero(p >= tau_min)[0]
    order = sel[np.argsort(-p[sel])]
    used = np.zeros(L, bool); acc = []
    I, J = iu[0], iu[1]
    for t in order:
        i, j = int(I[t]), int(J[t])
        if not used[i] and not used[j]:
            used[i] = used[j] = True; acc.append((round(float(p[t]), 4), i, j))
    return acc

def _decode_one(args):
    idx, path = args
    return idx, greedy_record(path)


def pairs_at_tau(accepted, tau):
    return {(i, j) for pr, i, j in accepted if pr >= tau}


def metrics_from_pairs(pred, gt, L):
    return B.metrics(pred, gt, L)


def stratified_split(sample, val_frac, seed):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for i, r in enumerate(sample):
        buckets[(r["dataset"], r["family"], r["tier"])].append(i)
    val = set()
    for k in sorted(buckets):
        idx = np.array(buckets[k]); rng.shuffle(idx)
        nval = max(1, int(round(len(idx) * val_frac))) if len(idx) > 1 else 0
        val.update(int(x) for x in idx[:nval])
    return val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--val_frac", type=float, default=0.30)
    ap.add_argument("--split_seed", type=int, default=7)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results_tau_ablation"))
    args = ap.parse_args()

    import torch
    global tok, model
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, args.frac, args.seed,
                                 strat_key=lambda r: (r["dataset"], r["family"]))
    for r in sample:
        r["tier"] = B.tier_of(len(r["sequence"]))
    sample.sort(key=lambda r: -len(r["sequence"]))
    if args.limit:
        sample = sample[:args.limit]
    valset = stratified_split(sample, args.val_frac, args.split_seed)
    n = len(sample)
    print(f"[sample] {n} seqs | val={len(valset)} test={n-len(valset)} | windows {WIN_BY_TIER}", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    tok, model = uf._load_rinalmo_ss("cuda")

    # ---- stage 1: batched GPU inference -> merged maps cached to /dev/shm --------
    if os.path.isdir(SHM):
        shutil.rmtree(SHM)
    os.makedirs(SHM, exist_ok=True)
    meta = []
    t0 = time.time()
    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = sorted((i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP)
        if not gt:
            continue
        cm = merged_map(seq, r["tier"], "cuda")
        path = os.path.join(SHM, f"{idx}.npy")
        np.save(path, cm.astype(np.float16))
        meta.append({"idx": idx, "id": r["id"], "tier": r["tier"], "family": r["family"],
                     "L": L, "split": "val" if idx in valset else "test",
                     "gt": gt, "path": path})
        del cm
        if idx % 200 == 0 or idx == n - 1:
            el = time.time() - t0
            print(f"[infer {idx+1}/{n}] el={el/60:.1f}m eta={el/(idx+1)*(n-idx-1)/60:.1f}m L={L}", flush=True)
    print(f"[infer done] {len(meta)} maps in {(time.time()-t0)/60:.1f}m -> /dev/shm", flush=True)

    # ---- stage 2: parallel decode (one greedy pass, records pair probs) ----------
    t1 = time.time()
    accepted = {}
    with Pool(args.procs) as pool:
        for k, (idx, acc) in enumerate(pool.imap_unordered(_decode_one,
                                       [(m["idx"], m["path"]) for m in meta], chunksize=8)):
            accepted[idx] = acc
            if k % 1000 == 0:
                print(f"[decode {k}/{len(meta)}] el={(time.time()-t1)/60:.1f}m", flush=True)
    print(f"[decode done] {(time.time()-t1)/60:.1f}m", flush=True)

    # ---- stage 3: derive metrics at every tau (free) -----------------------------
    # acc[split][tier][tau] = [tp,fp,fn, sum_f1, n_seq, pred_pairs, gt_pairs]
    A = {sp: {t: {tau: [0,0,0,0.0,0,0,0] for tau in TAU_GRID} for t in TIERS+["overall"]}
         for sp in ("val", "test")}
    Lmap = {m["idx"]: m["L"] for m in meta}
    for m in meta:
        acc = accepted.get(m["idx"], [])
        gt = set(map(tuple, m["gt"])); L = m["L"]; sp = m["split"]; tier = m["tier"]
        for tau in TAU_GRID:
            pred = pairs_at_tau(acc, tau)
            mm = metrics_from_pairs(pred, gt, L)
            for scope in (tier, "overall"):
                a = A[sp][scope][tau]
                a[0]+=mm["tp"]; a[1]+=mm["fp"]; a[2]+=mm["fn"]; a[3]+=mm["f1"]; a[4]+=1
                a[5]+=len(pred); a[6]+=len(gt)

    def micro_f1(a):
        tp,fp,fn=a[0],a[1],a[2]
        p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
        return (2*p*r/(p+r) if p+r else 0), p, r
    def macro_f1(a): return a[3]/a[4] if a[4] else 0

    # ---- stage 4: select tau on VAL, report on TEST ------------------------------
    val_ov = A["val"]["overall"]
    # (a) balanced pairing ratio: pred_pairs/gt_pairs closest to 1.0
    bal_tau = min(TAU_GRID, key=lambda tau: abs(val_ov[tau][5]/max(1,val_ov[tau][6]) - 1.0))
    # (b) val F1-max
    f1max_tau = max(TAU_GRID, key=lambda tau: micro_f1(val_ov[tau])[0])

    def report(tau):
        out = {"tau": tau}
        for scope in ["overall"] + TIERS:
            a = A["test"][scope][tau]
            f, p, r = micro_f1(a)
            out[scope] = {"n": a[4], "micro_f1": round(f,4), "micro_p": round(p,4),
                          "micro_r": round(r,4), "macro_f1": round(macro_f1(a),4),
                          "pred/gt": round(a[5]/max(1,a[6]),3)}
        return out

    result = {
        "config": {"windows": WIN_BY_TIER, "overlap": OVL, "val_frac": args.val_frac,
                   "split_seed": args.split_seed, "tau_grid": TAU_GRID, "decoder": "greedy"},
        "selected_tau": {"balanced_ratio": bal_tau, "val_f1max": f1max_tau, "current_default": 0.5},
        "test_at_balanced_ratio": report(bal_tau),
        "test_at_val_f1max": report(f1max_tau),
        "test_at_default_0.5": report(0.5),
        "test_tau_curve": {scope: {str(tau): round(micro_f1(A["test"][scope][tau])[0],4)
                                   for tau in TAU_GRID} for scope in ["overall"]+TIERS},
        "val_balanced_ratio_check": {str(tau): round(val_ov[tau][5]/max(1,val_ov[tau][6]),3) for tau in TAU_GRID},
    }
    json.dump(result, open(args.out + ".json", "w"), indent=2)

    print("\n=== TAU ABLATION (validation-tuned, reported on TEST) ===")
    print(f"selected: balanced-ratio tau={bal_tau}  val-F1max tau={f1max_tau}  (current default 0.5)")
    for name, tau in [("balanced-ratio", bal_tau), ("val-F1max", f1max_tau), ("default", 0.5)]:
        o = report(tau)["overall"]
        print(f"  test @ {name:14s} (tau={tau}): microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f} P={o['micro_p']:.3f} R={o['micro_r']:.3f} pred/gt={o['pred/gt']}")
    print("\n  per-tier test micro-F1 (default 0.5 -> val-F1max):")
    d=report(0.5); b=report(f1max_tau)
    for t in TIERS:
        print(f"    {t:7s}: {d[t]['micro_f1']:.3f} -> {b[t]['micro_f1']:.3f}  ({b[t]['micro_f1']-d[t]['micro_f1']:+.3f})")
    shutil.rmtree(SHM, ignore_errors=True)
    print(f"\nwrote {args.out}.json  | total {(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
