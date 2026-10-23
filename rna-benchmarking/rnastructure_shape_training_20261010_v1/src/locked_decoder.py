#!/usr/bin/env python
"""
benchmark_real.py — Multi-molecule, length-stratified benchmark of the UltraFold
RiNALMo-giga-ss secondary-structure engine against REAL ground-truth structures
from ArchiveII and RNAStralign.

Unlike docs/BENCHMARK.md (n=1 ESR1 mRNA, computational physics "goldens", DMS veto),
this run uses experimentally/comparatively-determined structures as ground truth, so
precision/recall/F1/MCC measure ACCURACY, not agreement-with-physics.

NOTE ON DMS: ArchiveII / RNAStralign carry no chemical-probing data, so the
evidence-aware accessibility veto (the hybrid's DMS step) is inapplicable here and
is OFF (reactivity=None). This benchmark therefore measures the RiNALMo SS head's
intrinsic folding accuracy across RNA types and lengths.

Inference faithfully reuses the engine's own contact-map function
(Ultrafold._rinalmo_ss_contactmap, reactivity=None):
  * seq <= CTX (1022 usable tokens): single full-context forward pass.
  * seq  > CTX: overlapping windows (default 1000 / step 512), mean-present merge
    of the per-window contact maps into the full LxL map. (The shipping engine uses
    150/30 windows; --engine-windows reproduces that for comparison.)

Decoding (both reported):
  * threshold @ tau (default 0.5): contact-map metric, matches docs/BENCHMARK.md
    operating point and rna-benchmarking/evaluate_models.py.
  * greedy max-weight matching: a VALID one-pair-per-base structure (the real fold
    output); pairs taken in descending prob, |i-j|>=4, each base used once.

Outputs: <out>.perseq.jsonl (one row/sequence) and <out>.summary.json (aggregates).
"""
from __future__ import annotations
import argparse, json, math, os, sys, time, importlib.util
from collections import defaultdict, Counter
import numpy as np

# Minimum sequence separation for a pair (hairpin loop >= 3 nt). Used CONSISTENTLY
# for the decoders, the ground-truth filter, and the candidate/TN space so that
# pairs the model can never emit (j-i<MIN_SEP) are not charged as false negatives.
MIN_SEP = 4

# ---- length tiers (nt) -------------------------------------------------------
TIERS = [("short", 0, 150), ("medium", 151, 600), ("long", 601, 1200), ("xl", 1201, 10**9)]
def tier_of(L:int)->str:
    for name, lo, hi in TIERS:
        if lo <= L <= hi: return name
    return "xl"

# ---- dot-bracket -> pair set (supports nested () and pseudoknot brackets) -----
_OPEN = {'(':')','[':']','{':'}','<':'>'}
_CLOSE = {v:k for k,v in _OPEN.items()}
def db_to_pairs(db:str):
    stacks = defaultdict(list)
    pairs = set()
    for i,c in enumerate(db):
        if c in _OPEN:
            stacks[c].append(i)
        elif c in _CLOSE:
            st = stacks[_CLOSE[c]]
            if st:
                j = st.pop()
                pairs.add((min(i,j), max(i,j)))
    return pairs

# ---- load the engine module (reuse its exact RiNALMo contact-map fn) ----------
def load_engine(engine_path:str):
    engine_dir = os.path.dirname(engine_path)
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)   # engine imports sibling modules (RNAtools, ...)
    spec = importlib.util.spec_from_file_location("uf_engine", engine_path)
    uf = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(uf)
    except SystemExit:
        pass
    assert hasattr(uf, "_rinalmo_ss_contactmap"), "engine missing _rinalmo_ss_contactmap"
    return uf

# ---- contact map for any length (single pass or windowed merge) ---------------
def contactmap_for_seq(uf, model, tok, seq, device, ctx, win, step):
    L = len(seq)
    # each window must fit the model context, else the windowed sub-sequence
    # itself exceeds RiNALMo's 1024-token limit and is silently truncated.
    assert win <= ctx, f"win ({win}) must be <= ctx ({ctx})"
    if L <= ctx:
        return uf._rinalmo_ss_contactmap(model, tok, seq, device, reactivity=None)
    acc = np.zeros((L, L), dtype=np.float32)
    cnt = np.zeros((L, L), dtype=np.float32)
    starts = list(range(0, max(1, L - win + 1), step))
    if starts[-1] != L - win:
        starts.append(L - win)   # ensure 3' end fully covered
    for s in starts:
        e = min(s + win, L)
        sub = seq[s:e]
        cm = uf._rinalmo_ss_contactmap(model, tok, sub, device, reactivity=None)
        w = cm.shape[0]
        acc[s:s+w, s:s+w] += cm
        cnt[s:s+w, s:s+w] += 1.0
    cnt[cnt == 0] = 1.0
    return acc / cnt

# ---- decoders ----------------------------------------------------------------
def pairs_threshold(cm, tau, min_sep=MIN_SEP):
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    m = cm[iu] >= tau
    return {(int(a), int(b)) for a, b, keep in zip(iu[0], iu[1], m) if keep}

def pairs_greedy(cm, tau, min_sep=MIN_SEP):
    """Valid one-pair-per-base structure: max-weight greedy matching RESTRICTED to
    contacts with prob >= tau. Pairs are taken in descending probability; each base
    is used at most once; |i-j| >= min_sep. By construction this is a SUBSET of the
    threshold@tau set (it only resolves multi-pairing conflicts, never adds pairs),
    so its recall <= threshold recall and its precision >= threshold precision. It
    is the conservative 'valid structure' decode, not an unconstrained fold."""
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    probs = cm[iu]
    keep = probs >= tau
    cand = [(float(probs[t]), int(iu[0][t]), int(iu[1][t])) for t in np.nonzero(keep)[0]]
    cand.sort(reverse=True)
    used = np.zeros(L, dtype=bool)
    out = set()
    for _, i, j in cand:
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            out.add((i, j))
    return out

def pairs_nested_dp(cm, tau, min_sep=MIN_SEP):
    """Max-weight NON-crossing (nested) structure decode -- the global optimum counterpart
    to pairs_greedy's myopic matching. dp over the inclusive interval [i, j]:
        dp[i][j] = max( dp[i+1][j],  max_k  cm[i,k] + dp[i+1][k-1] + dp[k+1][j] )
    candidate k pruned to cm[i,k] >= tau and k-i >= min_sep. Because the labels are
    nested-only (0 pseudoknot pairs), forbidding crossings turns every crossing greedy
    pair into a guaranteed false positive that this decode drops (higher precision), while
    the global optimum also recovers true pairs greedy blocked with a conflicting crossing
    (higher recall) -- a strict, family-agnostic improvement over pairs_greedy on this
    benchmark. O(L^3) time: use for L <= ~600 and route longer sequences to pairs_greedy."""
    L = cm.shape[0]
    cand = [[] for _ in range(L)]
    for i in range(L):
        row = cm[i]
        for k in range(i + min_sep, L):
            if row[k] >= tau:
                cand[i].append(k)
    dp = [[0.0] * L for _ in range(L)]
    bk = [[-1] * L for _ in range(L)]          # -1 => i unpaired; else k = partner of i
    for span in range(1, L):
        for i in range(0, L - span):
            j = i + span
            best = dp[i + 1][j] if i + 1 <= j else 0.0
            choice = -1
            dpi1 = dp[i + 1]; row = cm[i]
            for k in cand[i]:
                if k > j:
                    break
                left = dpi1[k - 1] if (i + 1 <= k - 1) else 0.0
                right = dp[k + 1][j] if (k + 1 <= j) else 0.0
                val = float(row[k]) + left + right
                if val > best:
                    best = val; choice = k
            dp[i][j] = best; bk[i][j] = choice
    pairs = set(); stack = [(0, L - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        c = bk[i][j]
        if c == -1:
            stack.append((i + 1, j))
        else:
            pairs.add((i, c)); stack.append((i + 1, c - 1)); stack.append((c + 1, j))
    return pairs

def pairs_deployed(cm, tau, dp_maxlen=600, min_sep=MIN_SEP):
    """Deployed decoder (v2): optimal nested DP for L <= dp_maxlen (short+medium), and the
    myopic greedy matching for longer sequences (long/xl) where the O(L^3) DP is infeasible
    and the tiled long-range map already performs well. Family-agnostic."""
    return (pairs_nested_dp(cm, tau, min_sep) if cm.shape[0] <= dp_maxlen
            else pairs_greedy(cm, tau, min_sep))

# ---- metrics -----------------------------------------------------------------
def metrics(pred:set, gt:set, L:int, min_sep=MIN_SEP):
    # NOTE: caller must pass gt already filtered to {(i,j): j-i>=min_sep}; the
    # candidate/TN space below counts only sep>=min_sep, so an unfiltered gt would
    # charge structurally unpredictable pairs as FN and can drive tn negative.
    tp = len(pred & gt); fp = len(pred - gt); fn = len(gt - pred)
    # candidate space = number of (i,j), j-i>=min_sep
    cand = sum(max(0, L - sep) for sep in range(min_sep, L))
    tn = cand - tp - fp - fn
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec  = tp/(tp+fn) if (tp+fn) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    denom = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
    mcc = ((tp*tn - fp*fn)/math.sqrt(float(denom))) if denom > 0 else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, cand=cand,
                precision=prec, recall=rec, f1=f1, mcc=float(mcc))

# ---- stratified 20% sample ---------------------------------------------------
def stratified_sample(rows, frac, seed, strat_key):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[strat_key(r)].append(r)
    picked = []
    for key in sorted(buckets):
        grp = buckets[key]
        idx = np.arange(len(grp))
        rng.shuffle(idx)
        n = max(1, int(round(len(grp) * frac)))   # >=1 so every family represented
        picked.extend(grp[i] for i in idx[:n])
    return picked

def aggregate(perseq, decoder_key):
    """micro (pooled TP/FP/FN) + macro (mean per-seq F1) over a list of rows."""
    def agg(rows):
        TP=FP=FN=TN=CAND=0
        f1s=[]; mccs=[]
        for r in rows:
            m = r[decoder_key]
            TP+=m["tp"]; FP+=m["fp"]; FN+=m["fn"]; TN+=m["tn"]; CAND+=m["cand"]
            f1s.append(m["f1"]); mccs.append(m["mcc"])
        P = TP/(TP+FP) if (TP+FP) else 0.0
        R = TP/(TP+FN) if (TP+FN) else 0.0
        F = 2*P*R/(P+R) if (P+R) else 0.0
        den=(TP+FP)*(TP+FN)*(TN+FP)*(TN+FN)
        MCC=((TP*TN-FP*FN)/math.sqrt(float(den))) if den>0 else 0.0
        return dict(n=len(rows), micro_precision=P, micro_recall=R, micro_f1=F,
                    micro_mcc=float(MCC), macro_f1=float(np.mean(f1s)) if f1s else 0.0,
                    macro_mcc=float(np.mean(mccs)) if mccs else 0.0,
                    TP=TP, FP=FP, FN=FN)
    out = {"overall": agg(perseq)}
    for axis in ("dataset", "tier", "family"):
        d = defaultdict(list)
        for r in perseq: d[r[axis]].append(r)
        out[axis] = {k: agg(v) for k, v in sorted(d.items())}
    # dataset x tier cross-tab
    ct = defaultdict(list)
    for r in perseq: ct[f'{r["dataset"]}/{r["tier"]}'].append(r)
    out["dataset_x_tier"] = {k: agg(v) for k, v in sorted(ct.items())}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(__file__), "..", "src", "ultrafold", "Ultrafold.py"))
    ap.add_argument("--datasets", nargs="+", default=["multimolecule/archiveii", "multimolecule/rnastralign"])
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--ctx", type=int, default=1022)
    ap.add_argument("--win", type=int, default=1000)
    ap.add_argument("--step", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="pilot: cap total sequences (0=all)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results_real"))
    args = ap.parse_args()

    from datasets import load_dataset
    uf = load_engine(os.path.abspath(args.engine))
    tok, model = uf._load_rinalmo_ss(args.device)
    import torch

    # ---- build the stratified sample across both datasets --------------------
    rows = []
    for dsname in args.datasets:
        ds = load_dataset(dsname)
        split = "test" if "test" in ds else list(ds.keys())[0]
        short = dsname.split("/")[-1]
        for ex in ds[split]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family","NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    print(f"[load] total pool = {len(rows)} sequences", flush=True)
    sample = stratified_sample(rows, args.frac, args.seed,
                               strat_key=lambda r: (r["dataset"], r["family"]))
    # tier label
    for r in sample:
        r["L"] = len(r["sequence"]); r["tier"] = tier_of(r["L"])
    sample.sort(key=lambda r: r["L"])  # short first -> fast warmup, progress feel
    if args.limit:
        # keep tier/family diversity in pilot: round-robin by (dataset,family)
        by = defaultdict(list)
        for r in sample: by[(r["dataset"], r["family"])].append(r)
        order, keys = [], list(by)
        while len(order) < args.limit and any(by[k] for k in keys):
            for k in keys:
                if by[k]: order.append(by[k].pop())
                if len(order) >= args.limit: break
        sample = order
    print(f"[sample] frac={args.frac} -> {len(sample)} sequences", flush=True)
    tc = Counter((r["dataset"], r["tier"]) for r in sample)
    for k in sorted(tc): print(f"   {k[0]:12s} {k[1]:7s} n={tc[k]}", flush=True)

    # ---- run -----------------------------------------------------------------
    perseq = []
    pf = open(args.out + ".perseq.jsonl", "w")
    t_start = time.time(); n = len(sample)
    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T","U").replace("t","u").upper()
        # GT pairs restricted to the SAME candidate space the decoders use
        # (j-i >= MIN_SEP); sub-MIN_SEP pairs are unpredictable and must not be FN.
        gt_all = db_to_pairs(r["ss"])
        gt = {(i,j) for (i,j) in gt_all if j-i >= MIN_SEP}
        L = len(seq)
        # windowing recall ceiling: GT pairs spanning farther than one window can
        # never be recovered by the windowed merge (only counted when windowed).
        windowed = L > args.ctx
        n_gt_beyond_win = sum(1 for (i,j) in gt if (j-i) >= args.win) if windowed else 0
        t0 = time.time()
        try:
            cm = contactmap_for_seq(uf, model, tok, seq, args.device, args.ctx, args.win, args.step)
            thr = pairs_threshold(cm, args.tau)
            grd = pairs_greedy(cm, args.tau)
            ok = True; err = ""
        except Exception as e:
            cm = None; thr = set(); grd = set(); ok = False; err = repr(e)
        dt = time.time() - t0
        row = {"dataset": r["dataset"], "id": r["id"], "family": r["family"],
               "tier": r["tier"], "L": L, "n_gt": len(gt), "n_gt_subminsep": len(gt_all)-len(gt),
               "windowed": windowed, "n_gt_beyond_win": n_gt_beyond_win,
               "ok": ok, "err": err, "secs": round(dt,3),
               "threshold": metrics(thr, gt, L), "greedy": metrics(grd, gt, L)}
        perseq.append(row)
        pf.write(json.dumps(row)+"\n"); pf.flush()
        if idx < 5 or idx % 100 == 0 or idx == n-1:
            el = time.time()-t_start; eta = el/(idx+1)*(n-idx-1)
            tm = row["threshold"]
            print(f"[{idx+1}/{n}] {r['dataset']}/{r['family']} L={L} "
                  f"thrF1={tm['f1']:.3f} P={tm['precision']:.3f} R={tm['recall']:.3f} "
                  f"({dt:.2f}s, el={el/60:.1f}m, eta={eta/60:.1f}m)", flush=True)
    pf.close()

    # ---- aggregate + save ----------------------------------------------------
    # aggregate only over successful, non-empty-GT sequences; failures and any
    # structureless sequences are reported separately rather than scored as F1=0.
    good = [r for r in perseq if r["ok"] and r["n_gt"] > 0]
    summary = {
        "config": {k: getattr(args, k) for k in
                   ["datasets","frac","seed","tau","ctx","win","step","limit"]},
        "n_sequences": len(perseq),
        "n_aggregated": len(good),
        "n_failed": sum(1 for r in perseq if not r["ok"]),
        "n_empty_gt": sum(1 for r in perseq if r["ok"] and r["n_gt"] == 0),
        "n_windowed": sum(1 for r in perseq if r.get("windowed")),
        "gt_pairs_beyond_window": sum(r.get("n_gt_beyond_win",0) for r in perseq),
        "wall_seconds": round(time.time()-t_start, 1),
        "threshold": aggregate(good, "threshold"),
        "greedy": aggregate(good, "greedy"),
    }
    with open(args.out + ".summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== OVERALL (threshold @ tau) ===")
    o = summary["threshold"]["overall"]
    print(f"  n={o['n']} microP={o['micro_precision']:.3f} microR={o['micro_recall']:.3f} "
          f"microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f} microMCC={o['micro_mcc']:.3f}")
    print("=== by tier (threshold) ===")
    for t,v in summary["threshold"]["tier"].items():
        print(f"  {t:7s} n={v['n']:5d} microF1={v['micro_f1']:.3f} macroF1={v['macro_f1']:.3f} "
              f"P={v['micro_precision']:.3f} R={v['micro_recall']:.3f}")
    print(f"\nwrote {args.out}.summary.json  and  {args.out}.perseq.jsonl")

if __name__ == "__main__":
    main()
