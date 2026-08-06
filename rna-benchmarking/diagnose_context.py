#!/usr/bin/env python
"""
diagnose_context.py -- separate the TWO possible causes of the >2048 far-recall collapse
BEFORE spending ~2h retraining. Uses the Part B tile-native head (probe_dgrna_tiled.pt,
norm=channel) with NO retraining.

The collapse (results_tiled_dgrna_partB.json): far recall@tau0.1 is 0.763 for seqs L<=2048
but only 0.316 for L>2048. Two coupled causes, with OPPOSITE fixes:

  (H) HEAD CAP    -- train_probe_tiled.py --max-embed 1000 capped training reads at 1000nt,
                     so the head never trained on far tiles / high positions.  FIX = retrain
                     on longer reads (the parked plan). CHEAP.
  (E) EMBEDDER CAP-- DGRNA itself was trained to ~2048nt; embeddings past 2048 may be OOD
                     garbage. FIX = context extension (RoPE), a MUCH bigger job. Retraining
                     the head on longer reads canNOT fix this -- the head would be fed the
                     same garbage embeddings.

Decisive test = CROP-INVARIANCE. Take a far pair (i,j) whose deepest position j>2048 and that
the full-seq head MISSES. Re-embed the SAME nucleotides inside a shorter window so i,j land at
LOW local positions (<2048 or even <1000), and re-score:
  * if the pair RECOVERS when cropped low  -> it was the POSITION (cause E): full-seq
    embeddings at j>2048 are OOD.  Retraining the head is a DEAD END; need context extension.
  * if it stays missed even when cropped low -> NOT position: those deep pairs are intrinsically
    hard / under-trained (cause H-ish); more/longer far-pair training can help.

Because DGRNA is BIDIRECTIONAL, cropping also removes outer context (a confound). We calibrate
it (1c): crop WELL-PREDICTED in-context pairs (j<1500) to the same small window and measure how
often they survive pure context-loss. If survival ~1.0, the crop test is clean.

Also (1a): far recall stratified by deepest position j in fine buckets -> shows whether the
decline is a gradual ramp from ~1000 (head cap) or a cliff at 2048 (embedder cap).

Reuses the exact seed-1016 long+xl sample. No training. ~20-30 min.
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

FAR = 200
POS_BUCKETS = [(0, 500), (500, 1000), (1000, 1500), (1500, 2048), (2048, 2500), (2500, 10**9)]


def bucket_label(j):
    for lo, hi in POS_BUCKETS:
        if lo <= j < hi:
            return f"{lo}-{hi if hi < 10**9 else 'inf'}"
    return "?"


def far_pairs(gt):
    """upper-tri far GT pairs (i<j, j-i>FAR)."""
    return [(i, j) for (i, j) in gt if j - i > FAR]


def crop_window(i, j, L, cap):
    """Center a window of length min(cap,L) on [i,j]; return (w0, w1) or None if span won't fit."""
    span = j - i
    if span + 1 > cap - 8:          # leave a little margin inside the window
        return None
    center = (i + j) // 2
    half = cap // 2
    w0 = max(0, center - half)
    w1 = min(L, w0 + cap)
    w0 = max(0, w1 - cap)
    if not (w0 <= i and j < w1):
        return None
    return w0, w1


def predict_crop(prov, seq, i, j, cap, tau):
    """Crop [i,j] into a <=cap window, re-embed, tiled-score; return pred(bool) or None if unfittable."""
    L = len(seq)
    win = crop_window(i, j, L, cap)
    if win is None:
        return None
    w0, w1 = win
    sub = seq[w0:w1]
    cm = prov.contactmap(sub, len(sub), B.tier_of(len(sub)))
    return bool(cm[i - w0, j - w0] >= tau)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "probe_dgrna_tiled.pt"))
    ap.add_argument("--norm", default="channel", choices=["instance", "channel"])
    ap.add_argument("--embedder", default="dgrna")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--halo", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap-mid", type=int, default=100, help="strided cap on 1500<L<=2048 seqs")
    ap.add_argument("--cap-low", type=int, default=100, help="strided cap on 700<L<=1500 seqs")
    ap.add_argument("--calib-n", type=int, default=120, help="#in-context pairs for the 1c confound calibration")
    ap.add_argument("--out", default=os.path.join(HERE, "results_context_diagnosis.json"))
    args = ap.parse_args()
    tau = args.tau

    # ---- exact seed-1016 sample (same construction as tiled_experiment/compare_backbones) ----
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
    longs = [r for r in sample if len(r["sequence"]) > C.ProbeProvider.TILED_MINLEN]
    longs.sort(key=lambda r: len(r["sequence"]))

    def stride(items, k):
        if k <= 0 or len(items) <= k:
            return items
        idx = np.linspace(0, len(items) - 1, k).round().astype(int)
        return [items[i] for i in sorted(set(idx))]

    deep = [r for r in longs if len(r["sequence"]) > 2048]                     # ALL of these (crucial)
    mid = stride([r for r in longs if 1500 < len(r["sequence"]) <= 2048], args.cap_mid)
    low = stride([r for r in longs if len(r["sequence"]) <= 1500], args.cap_low)
    eval_set = low + mid + deep
    print(f"[sample] long+xl total={len(longs)}  L>2048={len(deep)} (ALL kept)  "
          f"1500<L<=2048={len(mid)}  700<L<=1500={len(low)}  -> eval {len(eval_set)} seqs", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    prov = C.ProbeProvider(args.embedder, uf, args.device, head_ckpt=args.ckpt,
                           tiled=True, tile=args.tile, halo=args.halo, norm=args.norm)
    print(f"[provider] {prov.name} trained={prov.trained} dim={prov.dim} norm={args.norm} "
          f"ckpt={os.path.basename(args.ckpt)} tau={tau}", flush=True)

    # ---- accumulators ----
    posb = {bucket_label((lo + hi) // 2 if hi < 10**9 else lo + 1): {"tp": 0, "n": 0}
            for (lo, hi) in POS_BUCKETS}
    crop = {"full": {"tp": 0, "n": 0}, "crop2048": {"tp": 0, "n": 0}, "crop1000": {"tp": 0, "n": 0}}
    calib = {"kept": 0, "n": 0}          # 1c: in-context pred pairs surviving a 1000-crop
    perseq = []

    t0 = time.time(); n = len(eval_set)
    for idx, r in enumerate(eval_set):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        fp = far_pairs(gt)
        if not fp:
            continue
        cm_full = prov.contactmap(seq, L, r["tier"])          # full-seq tiled map, once

        srec = {"id": r["id"], "L": L, "n_far": len(fp), "deep_far": 0,
                "deep_full_tp": 0, "deep_c2048_tp": 0, "deep_c2048_n": 0,
                "deep_c1000_tp": 0, "deep_c1000_n": 0}
        for (i, j) in fp:
            pred_full = bool(cm_full[i, j] >= tau)
            lab = bucket_label(j)
            posb[lab]["n"] += 1
            posb[lab]["tp"] += int(pred_full)

            if j > 2048:                                       # the collapsed set -> crop controls
                srec["deep_far"] += 1
                crop["full"]["n"] += 1; crop["full"]["tp"] += int(pred_full)
                srec["deep_full_tp"] += int(pred_full)
                p2 = predict_crop(prov, seq, i, j, 2000, tau)
                if p2 is not None:
                    crop["crop2048"]["n"] += 1; crop["crop2048"]["tp"] += int(p2)
                    srec["deep_c2048_n"] += 1; srec["deep_c2048_tp"] += int(p2)
                p1 = predict_crop(prov, seq, i, j, 1000, tau)
                if p1 is not None:
                    crop["crop1000"]["n"] += 1; crop["crop1000"]["tp"] += int(p1)
                    srec["deep_c1000_n"] += 1; srec["deep_c1000_tp"] += int(p1)

            elif j < 1500 and pred_full and calib["n"] < args.calib_n:
                # 1c confound calibration: does a GOOD in-context pair survive pure context loss?
                pc = predict_crop(prov, seq, i, j, 1000, tau)
                if pc is not None:
                    calib["n"] += 1; calib["kept"] += int(pc)

        perseq.append(srec)
        if idx % 20 == 0 or idx == n - 1:
            el = (time.time() - t0) / 60
            cf = crop["full"]; c2 = crop["crop2048"]; c1 = crop["crop1000"]
            def rr(d):
                return (d["tp"] / d["n"]) if d["n"] else float("nan")
            print(f"  [{idx+1}/{n}] L={L} el={el:.1f}m "
                  f"| deep: full={rr(cf):.3f}(n={cf['n']}) crop2048={rr(c2):.3f}(n={c2['n']}) "
                  f"crop1000={rr(c1):.3f}(n={c1['n']}) | calib kept={calib['kept']}/{calib['n']}", flush=True)
            json.dump(_summary(posb, crop, calib, perseq, args), open(args.out, "w"), indent=2)

    summ = _summary(posb, crop, calib, perseq, args)
    json.dump(summ, open(args.out, "w"), indent=2)
    _report(summ)
    print(f"\n[saved] {args.out}", flush=True)


def _rate(d):
    return round(d["tp"] / d["n"], 4) if d["n"] else None


def _summary(posb, crop, calib, perseq, args):
    return {
        "config": {"ckpt": os.path.basename(args.ckpt), "norm": args.norm, "tau": args.tau,
                   "FAR": FAR, "n_seqs": len(perseq)},
        "far_recall_by_deepest_pos": {k: {"recall": _rate(v), "n_far_gt": v["n"]} for k, v in posb.items()},
        "crop_invariance_deep": {                       # pairs with deepest pos j>2048
            "full_seq": {"recall": _rate(crop["full"]), "n": crop["full"]["n"]},
            "crop_to_2048": {"recall": _rate(crop["crop2048"]), "n": crop["crop2048"]["n"]},
            "crop_to_1000": {"recall": _rate(crop["crop1000"]), "n": crop["crop1000"]["n"]},
        },
        "confound_calibration_1c": {                    # in-context good pairs surviving a 1000-crop
            "survival": (round(calib["kept"] / calib["n"], 4) if calib["n"] else None),
            "n": calib["n"],
        },
        "perseq": perseq,
    }


def _report(s):
    print("\n" + "=" * 68)
    print("CONTEXT DIAGNOSIS -- is the >2048 far-recall collapse HEAD-cap or EMBEDDER-cap?")
    print("=" * 68)
    print(f"  head ckpt={s['config']['ckpt']} norm={s['config']['norm']} tau={s['config']['tau']}\n")
    print("  (1a) far recall by DEEPEST position j of the pair:")
    for lo, hi in POS_BUCKETS:
        k = bucket_label((lo + hi) // 2 if hi < 10**9 else lo + 1)
        v = s["far_recall_by_deepest_pos"][k]
        print(f"        j in {k:>10s}:  recall={v['recall']}  (n_far_gt={v['n_far_gt']})")
    c = s["crop_invariance_deep"]
    print("\n  (1b) CROP-INVARIANCE on the collapsed set (pairs with j>2048):")
    print(f"        full seq (j>2048, as-is) : recall={c['full_seq']['recall']}  (n={c['full_seq']['n']})")
    print(f"        cropped into <=2048 ctx  : recall={c['crop_to_2048']['recall']}  (n={c['crop_to_2048']['n']})")
    print(f"        cropped into <=1000 ctx  : recall={c['crop_to_1000']['recall']}  (n={c['crop_to_1000']['n']})")
    cc = s["confound_calibration_1c"]
    print(f"\n  (1c) confound: good in-context pairs surviving a 1000-crop = {cc['survival']} (n={cc['n']})")
    print("       (near 1.0 => context-loss is cheap => the crop test in 1b is clean)\n")
    print("  READING IT:")
    print("   * 1b crop RECOVERS the pairs (crop1000 >> full) + 1c ~1.0")
    print("       => EMBEDDER cap: emb past 2048 is OOD. Retraining the head is a DEAD END;")
    print("          need context extension (RoPE). The parked 'longer reads' plan won't fix >2048.")
    print("   * 1b crop does NOT recover (crop1000 ~ full, both low)")
    print("       => not position: deep pairs are under-trained/hard -> longer-read training can help.")
    print("   * 1a is a gradual ramp down from ~1000 (not a cliff at 2048)")
    print("       => HEAD cap contributes -> longer-read training helps those mid buckets regardless.")


if __name__ == "__main__":
    main()
