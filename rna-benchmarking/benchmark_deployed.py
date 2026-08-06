#!/usr/bin/env python
"""benchmark_deployed.py — the DEPLOYED benchmark, all length tiers, using the ACTUAL shipped code path.

This is the canonical "run the benchmark the way it was reported" script (portable copy of the
scratch `final_benchmark.py`). Length-routed heads + the deployed nested/greedy decoder:
  short  (0-150)    : orig band head  (probe_dgrna.pt, instance)          + nested-DP  (L<=600)
  medium (151-600)  : Part-D tiled head (probe_dgrna_tiled_partD.pt, chan)+ nested-DP  (L<=600)
  long   (601-1200) : Part-D tiled head                                   + greedy     (L>600)
  xl     (1201+)    : Part-D tiled head                                   + greedy     (L>600)
Decoder = benchmark_real.pairs_deployed(cm, tau) EXACTLY as deployed (nested-DP for L<=600, greedy above).
Reports per-tier P/R/F1(+n), pooled, per-family, and long-range span recall. Crash-safe partial dumps.

Split: stratified `frac` sample of ArchiveII+RNAStrAlign, seed 1016 (the standard test split).

Run (full, ~ tens of min on one GPU):
    .venv/bin/python benchmark_deployed.py
Smoke test (first N longest seqs — exercises the tiled/xl path):
    .venv/bin/python benchmark_deployed.py --limit 25

NOTE: the pooled/per-tier headline this reproduces is family-leakage-inflated; the HONEST numbers are
the provably-unseen (compare_backbones.py) and leave-family-out (eval_lfo.py) evals. See README.md §7.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset


def span_b(d):
    return "<200" if d < 200 else ("200-1000" if d <= 1000 else ">1000")


def prf(a):
    tp, fp, fn = a
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--dp-maxlen", type=int, default=600)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N (longest) sequences")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(HERE, "results_deployed_benchmark.json"))
    args = ap.parse_args()

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn)
        spn = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[spn]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, args.frac, args.seed, strat_key=lambda r: (r["dataset"], r["family"]))
    for r in sample:
        r["tier"] = B.tier_of(len(r["sequence"]))
    sample.sort(key=lambda r: -len(r["sequence"]))
    if args.limit:
        sample = sample[:args.limit]
    print(f"[deployed-bench] n={len(sample)}  tiers={dict(Counter(r['tier'] for r in sample))}  "
          f"decoder=pairs_deployed(tau={args.tau},dp_maxlen={args.dp_maxlen})", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    orig = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.join(HERE, "probe_dgrna.pt"),
                           tiled=False, norm="instance")
    partD = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.join(HERE, "probe_dgrna_tiled_partD.pt"),
                            tiled=True, norm="channel")

    def route(tier):
        return orig if tier == "short" else partD

    acc = {"tier": defaultdict(lambda: [0, 0, 0]), "fam": defaultdict(lambda: [0, 0, 0]), "ov": [0, 0, 0]}
    spanacc = defaultdict(lambda: [0, 0])

    def dump():
        out = {"config": {"tau": args.tau, "dp_maxlen": args.dp_maxlen, "n": len(sample), "limit": args.limit,
                          "routing": {"short": "orig/instance", "medium": "partD/channel",
                                      "long": "partD/channel", "xl": "partD/channel"},
                          "decoder": "nested-DP for L<=dp_maxlen (short+medium), greedy above (long+xl)"},
               "per_tier": {t: prf(acc["tier"][t]) for t in ["short", "medium", "long", "xl"]},
               "pooled": prf(acc["ov"]),
               "per_family": {f: {**prf(a), "n_gt": a[0] + a[2]} for f, a in acc["fam"].items()},
               "span_recall": {b: {"recall": round(spanacc[b][0] / spanacc[b][1], 4) if spanacc[b][1] else None,
                                   "n_gt": spanacc[b][1]} for b in ["<200", "200-1000", ">1000"]}}
        json.dump(out, open(args.out, "w"), indent=2)
        return out

    t0 = time.time()
    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gt:
            continue
        cm = route(r["tier"]).contactmap(seq, L, r["tier"])
        pred = B.pairs_deployed(cm, args.tau, dp_maxlen=args.dp_maxlen)   # canonical deployed decoder
        tp, fp, fn = len(pred & gt), len(pred - gt), len(gt - pred)
        for a in (acc["tier"][r["tier"]], acc["fam"][r["family"]], acc["ov"]):
            a[0] += tp; a[1] += fp; a[2] += fn
        for (i, j) in gt:
            b = span_b(j - i)
            spanacc[b][1] += 1
            if (i, j) in pred:
                spanacc[b][0] += 1
        del cm
        if idx % 400 == 0 or idx == len(sample) - 1:
            print(f"  {idx+1}/{len(sample)} {(time.time()-t0)/60:.1f}m pooled_f1={prf(acc['ov'])['f1']}", flush=True)
            dump()

    out = dump()
    print("\n=== DEPLOYED BENCHMARK — per tier (micro P/R/F1) ===")
    for t in ["short", "medium", "long", "xl"]:
        a = out["per_tier"][t]
        print(f"  {t:7s}  F1={a['f1']:.4f}  P={a['precision']:.3f}  R={a['recall']:.3f}  (n_gt_pairs={a['tp']+a['fn']})")
    p = out["pooled"]
    print(f"  POOLED   F1={p['f1']:.4f}  P={p['precision']:.3f}  R={p['recall']:.3f}")
    print("\n=== per family (micro-F1, by n_gt) ===")
    fams = out["per_family"]
    for f in sorted(fams, key=lambda k: -fams[k]["n_gt"]):
        a = fams[f]
        print(f"  {f:16s} n_gt={a['n_gt']:8d}  F1={a['f1']:.4f}  P={a['precision']:.3f}  R={a['recall']:.3f}")
    print("\n=== long-range span recall ===")
    for bkt in ["<200", "200-1000", ">1000"]:
        a = out["span_recall"][bkt]
        print(f"  {bkt:9s} recall={a['recall']}  (n_gt={a['n_gt']})")
    print(f"\n[saved] {args.out} ({(time.time()-t0)/60:.1f}m)")


if __name__ == "__main__":
    main()
