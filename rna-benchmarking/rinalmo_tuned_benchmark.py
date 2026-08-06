#!/usr/bin/env python
"""
rinalmo_tuned_benchmark.py — the FULLY-TUNED RiNALMo on the full 20% sample, in the
same results format as the other engines so make_charts_tables.py can consume it.

Tuned config (from the window sweep + validation-tuned tau ablation):
  * per-tier adaptive window: short=full single pass, medium=400/75%, long&xl=200/75%
  * tau = 0.1 (validation F1-optimum; old default 0.5 was recall-starved)
  * greedy valid-structure decode (comparable to EternaFold MEA / RNAstructure MFE)
Batched bf16 GPU inference (small windows batched, large sequential), expandable_segments.

Out: results_rinalmo_tuned.{summary.json,perseq.jsonl}
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
from datasets import load_dataset

WIN_BY_TIER = {"short": None, "medium": 400, "long": 200, "xl": 200}
OVL = 0.75
BS = {200: 32, 400: 4, None: 1}
TAU = 0.1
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
    return [(lambda L, cm: (cm + cm.T) / 2.0)(len(s), probs[b, :len(s), :len(s)])
            for b, s in enumerate(seqs)]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results_rinalmo_tuned"))
    args = ap.parse_args()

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
    n = len(sample)
    print(f"[sample] {n} seqs | windows {WIN_BY_TIER} | tau={args.tau}", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    tok, model = uf._load_rinalmo_ss("cuda")

    t0 = time.time(); perseq = []
    pf = open(args.out + ".perseq.jsonl", "w")
    for idx, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper(); L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        ok = bool(gt)
        cm = merged_map(seq, r["tier"], "cuda")
        grd = B.pairs_greedy(cm, args.tau)
        thr = B.pairs_threshold(cm, args.tau)
        row = {"dataset": r["dataset"], "id": r["id"], "family": r["family"], "tier": r["tier"],
               "L": L, "n_gt": len(gt), "ok": ok, "engine": "rinalmo_tuned",
               "greedy": B.metrics(grd, gt, L), "threshold": B.metrics(thr, gt, L)}
        perseq.append(row); pf.write(json.dumps(row) + "\n")
        del cm
        if idx % 200 == 0 or idx == n - 1:
            pf.flush(); el = time.time() - t0
            print(f"[{idx+1}/{n}] el={el/60:.1f}m eta={el/(idx+1)*(n-idx-1)/60:.1f}m L={L} F1={row['greedy']['f1']:.3f}", flush=True)
    pf.close()

    good = [r for r in perseq if r["ok"] and r["n_gt"] > 0]
    summary = {"config": {"engine": "rinalmo_tuned (adaptive window + tau=%.2f, greedy)" % args.tau,
                          "windows": WIN_BY_TIER, "overlap": OVL, "tau": args.tau,
                          "frac": args.frac, "seed": args.seed},
               "n_sequences": len(perseq), "n_aggregated": len(good),
               "n_failed": sum(1 for r in perseq if not r["ok"]),
               "wall_seconds": round(time.time() - t0, 1),
               "greedy": B.aggregate(good, "greedy"),
               "threshold": B.aggregate(good, "threshold")}
    json.dump(summary, open(args.out + ".summary.json", "w"), indent=2)
    o = summary["greedy"]["overall"]
    print(f"\n=== RiNALMo-tuned OVERALL (greedy, tau={args.tau}): microF1={o['micro_f1']:.3f} macroF1={o['macro_f1']:.3f} P={o['micro_precision']:.3f} R={o['micro_recall']:.3f}")
    for t, v in summary["greedy"]["tier"].items():
        print(f"  {t:7s} n={v['n']:5d} F1={v['micro_f1']:.3f}")
    print(f"wall={summary['wall_seconds']}s")


if __name__ == "__main__":
    main()
