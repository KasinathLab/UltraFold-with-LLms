#!/usr/bin/env python3
"""eval_lfo.py — leave-family-out evaluation.

Scores a leave-family-out (LFO) head and the DEPLOYED head on the held-out family's
TEST sequences, with the SAME split/decode/metric, so the only difference is whether
that family was in training. This is the honest number George asked for: it measures
how much of the family's F1 was family-memorization vs. genuine generalization.

Both heads are scored from ONE embedding pass per sequence (frozen DGRNA is shared).
Long/xl sequences use tiled inference (the full L×L forward OOMs a 24 GB card at ~2,900 nt).

Usage:
  # 16S (tiled / channel head):
  .venv/bin/python eval_lfo.py --family 16S_rRNA --lfo-ckpt probe_lfo_16S.pt \
      --deployed-ckpt probe_dgrna_tiled_partD.pt --norm channel --tiled --tiers medium,long,xl
  # 5S / tRNA (short / instance band head):
  .venv/bin/python eval_lfo.py --family 5S_rRNA --lfo-ckpt probe_lfo_5S.pt \
      --deployed-ckpt probe_dgrna.pt --norm instance --tiers short
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_real as B
import compare_backbones as C
from train_probe import split_train_test

HERE = os.path.dirname(os.path.abspath(__file__))


def build_testset(frac, seed):
    from datasets import load_dataset
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn)
        sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    test, _ = split_train_test(rows, frac, seed, lambda r: (r["dataset"], r["family"]))
    return test


def cm_for(prov, seq, emb, tiled):
    L = len(seq)
    if tiled and L > C.ProbeProvider.TILED_MINLEN:
        return prov._map_tiled(seq, emb=emb)
    return prov._map(seq, emb=emb)


def micro(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--lfo-ckpt", required=True)
    ap.add_argument("--deployed-ckpt", required=True)
    ap.add_argument("--embedder", default="dgrna")
    ap.add_argument("--norm", default="channel", choices=["channel", "instance"])
    ap.add_argument("--tiled", action="store_true")
    ap.add_argument("--tiers", default="medium,long,xl")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--halo", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--dp-maxlen", type=int, default=600)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tiers = set(args.tiers.split(","))

    test = build_testset(args.frac, args.seed)
    fam = [r for r in test if r["family"] == args.family and B.tier_of(len(r["sequence"])) in tiers]
    print(f"[eval] family={args.family} tiers={sorted(tiers)}: {len(fam)} test sequences", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    kw = dict(tiled=args.tiled, tile=args.tile, halo=args.halo, norm=args.norm)
    prov_lfo = C.ProbeProvider(args.embedder, uf, args.device, head_ckpt=args.lfo_ckpt, **kw)
    prov_dep = C.ProbeProvider(args.embedder, uf, args.device, head_ckpt=args.deployed_ckpt, **kw)
    embed = prov_lfo.embed  # frozen DGRNA is shared (cached); use one embedder for both heads

    acc = {"lfo": [0, 0, 0], "deployed": [0, 0, 0]}  # tp, fp, fn
    t0 = time.time()
    for k, r in enumerate(fam):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gt:
            continue
        emb = embed(seq)
        for tag, prov in (("lfo", prov_lfo), ("deployed", prov_dep)):
            cm = cm_for(prov, seq, emb, args.tiled)
            pred = B.pairs_deployed(cm, args.tau, dp_maxlen=args.dp_maxlen, min_sep=B.MIN_SEP)
            acc[tag][0] += len(pred & gt)
            acc[tag][1] += len(pred - gt)
            acc[tag][2] += len(gt - pred)
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(fam)}  ({(time.time()-t0)/60:.1f}m)", flush=True)

    res = {"family": args.family, "n_seqs": len(fam), "tiers": sorted(tiers),
           "tau": args.tau, "dp_maxlen": args.dp_maxlen, "lfo_ckpt": args.lfo_ckpt,
           "deployed_ckpt": args.deployed_ckpt}
    for tag in ("deployed", "lfo"):
        p, rc, f = micro(*acc[tag])
        res[tag] = {"precision": p, "recall": rc, "microF1": f,
                    "tp": acc[tag][0], "fp": acc[tag][1], "fn": acc[tag][2]}
    res["delta_microF1"] = round(res["lfo"]["microF1"] - res["deployed"]["microF1"], 4)

    print("\n================= LEAVE-FAMILY-OUT =================")
    print(f"family={args.family}  n={res['n_seqs']} seqs")
    print(f"  DEPLOYED (family IN train):   F1={res['deployed']['microF1']:.4f}  "
          f"P={res['deployed']['precision']:.4f} R={res['deployed']['recall']:.4f}")
    print(f"  LFO      (family OUT of train): F1={res['lfo']['microF1']:.4f}  "
          f"P={res['lfo']['precision']:.4f} R={res['lfo']['recall']:.4f}")
    print(f"  Δ microF1 (LFO - deployed) = {res['delta_microF1']:+.4f}")
    out = args.out or os.path.join(HERE, f"results_lfo_{args.family}.json")
    json.dump(res, open(out, "w"), indent=2)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
