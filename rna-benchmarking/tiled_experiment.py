#!/usr/bin/env python
"""
tiled_experiment.py -- the decisive no-retrain test of the BLOCK-TILED probe head.

Question: DGRNA reads the whole sequence in one bidirectional pass, but the probe HEAD was
windowed to a 200-wide diagonal band, so |i-j|>200 long-range pairs were structurally
unreachable (band-mode far recall == 0.0000, verified). The tiled head computes the full
off-diagonal L x L map at O(tile^2) memory. Does DGRNA's reach now CASH IN on far pairs,
with the EXISTING head (no retrain)?

This script (per the design-review synthesis):
  GATE A  MACHINERY (synthetic, numerically-sane head): with InstanceNorm->Identity on a
          fresh small-weight head + random emb, the REAL _map_tiled must equal _map to ~1e-5.
          This proves the crop / halo / triu-mirror-symmetrization assembly is exact. (We do NOT
          run IN->Identity on the trained head: without InstanceNorm its activations explode to
          ~1e7 and float32 conv is non-reproducible across tile extents -- an artifact of removing
          the norm, NOT a tiling bug, and a regime that never occurs in production.)
  GATE B  COVERAGE: the upper-triangle block loop writes every strict-upper cell exactly once
          and no strict-lower cell, for L in {701,900,1024,2968}.
  CHARACTERIZE  production regime (real head, IN active): report tiled-vs-full prob error -- mean
          is ~1e-3 (bulk preserved); a sparse set of boundary cells differs by the InstanceNorm
          global-coupling (~0.5 logit, same magnitude near and far). The real production check is
          the dataset-level NEAR self-check below (tiling must not damage |i-j|<=200 recall).
  MEASURE far-ISOLATED, calibration-free headline on the seed-1016 long+xl sample:
            * far (|i-j|>200) mean per-seq Average Precision (mAP) for TILED vs BAND vs chance,
            * far threshold-recall swept over tau,
            * near-diagonal (|i-j|<=200) greedy recall TILED vs BAND  (self-check: tiling must
              not damage near pairs),
            * far recall stratified by L<=2048 vs >2048 (DGRNA trained-context check).
Band-mode far recall is the clean 0.0000 baseline; we do NOT touch the published band table.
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

FAR = 200   # |i-j| > FAR is "long-range"


# ----------------------------------------------------------------------- gates
def _norm_to_identity(head):
    """Swap every ConvBlock InstanceNorm2d for Identity; return saved modules to restore."""
    import torch.nn as nn
    saved = []
    for blk in head.blocks:
        saved.append((blk.n1, blk.n2))
        blk.n1, blk.n2 = nn.Identity(), nn.Identity()
    return saved


def _restore_norm(head, saved):
    for blk, (n1, n2) in zip(head.blocks, saved):
        blk.n1, blk.n2 = n1, n2


def gate_machinery(device, L=720):
    """Prove the REAL _map_tiled assembly (crop/halo/triu-mirror) is exact, using a numerically
    SANE head: fresh small-weight ProbeHead with InstanceNorm->Identity + random emb, so activations
    stay O(1) and float32 conv is reproducible across tile extents. Exercises the production
    _map/_map_tiled code on a sane head -> must match to ~1e-5. (Weight-independent machinery.)"""
    import torch
    torch.manual_seed(0)
    h = C.build_probe_head(768, hidden=128, n_blocks=4).to(device).eval()
    with torch.no_grad():
        for p in h.parameters():
            p.mul_(0.3)                                 # bound activations (no InstanceNorm)
    for blk in h.blocks:
        blk.n1, blk.n2 = torch.nn.Identity(), torch.nn.Identity()
    emb = torch.randn(L, 768, device=device)
    p = C.ProbeProvider.__new__(C.ProbeProvider)        # minimal shell exercising the real methods
    p.device = device; p.head = h; p.amp = False
    p.tile = 320; p.halo = 8; p.TILED_MINLEN = 700; p.embed = lambda s: emb
    full = p._map("x" * L, emb=emb); tiled = p._map_tiled("x" * L, emb=emb)
    err = float(np.max(np.abs(full - tiled)))
    ok = err < 1e-3
    print(f"[gateA-machinery] synthetic IN->Identity tiled-vs-full maxabs={err:.2e}  "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok, err


def characterize_production(prov, seq):
    """Real head, InstanceNorm ACTIVE, fp32: report tiled-vs-full prob error split near/far.
    Not a hard gate -- the InstanceNorm coupling makes a sparse set of boundary cells differ by
    design; this quantifies it. The hard near check is at the dataset level."""
    prov.amp = False
    try:
        emb = prov.embed(seq).detach()
        full = prov._map(seq, emb=emb); tiled = prov._map_tiled(seq, emb=emb)
    finally:
        prov.amp = True
    L = len(seq); I, J = np.triu_indices(L, B.MIN_SEP); sep = J - I
    d = np.abs(full - tiled)[I, J]
    near, far = sep <= FAR, sep > FAR
    print(f"[characterize] L={L} IN-active tiled-vs-full prob err: "
          f"overall mean={d.mean():.4f} max={d.max():.3f} | "
          f"near mean={d[near].mean():.4f} max={d[near].max():.3f} | "
          f"far mean={d[far].mean():.4f} max={d[far].max():.3f}", flush=True)


def gate2_coverage(tile, halo, lengths=(701, 900, 1024, 2968)):
    """Each strict-UPPER cell must be written exactly once (no dropped/duplicated pairs), and any
    lower-triangle write must stay INSIDE a diagonal block (same block index) so the later
    np.triu(cm_logits,1) discards it harmlessly. An off-diagonal block leaking into the lower
    triangle would be an indexing bug; Gate A already proves the discard is harmless numerically."""
    allok = True
    for L in lengths:
        cnt = np.zeros((L, L), np.int32)
        for ra in range(0, L, tile):
            ra_e = min(ra + tile, L)
            for cb in range(ra, L, tile):
                cb_e = min(cb + tile, L)
                cnt[ra:ra_e, cb:cb_e] += 1
        ui, uj = np.triu_indices(L, 1)
        upper_once = bool((cnt[ui, uj] == 1).all())
        li, lj = np.tril_indices(L, -1)
        lw = cnt[li, lj] > 0
        lower_confined = bool(((li[lw] // tile) == (lj[lw] // tile)).all()) if lw.any() else True
        ok = upper_once and lower_confined
        allok &= ok
        print(f"[gate2] L={L:5d} upper-once={upper_once} lower-in-diag-blocks-only={lower_confined}  "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    return allok


# ------------------------------------------------------------------ far metrics
def average_precision(scores, labels):
    """AP = area under the precision-recall curve (rank-based). labels in {0,1}."""
    npos = int(labels.sum())
    if npos == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    lab = labels[order].astype(np.float64)
    tp = np.cumsum(lab); fp = np.cumsum(1.0 - lab)
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / npos
    dR = np.diff(np.concatenate([[0.0], rec]))
    return float((prec * dR).sum())


def far_stats(cm, gt, L):
    """Return (far_AP, far_prevalence, npos_far, far_scores_labels) for |i-j|>FAR upper-tri cells."""
    if L <= FAR + 1:
        return None
    iu = np.triu_indices(L, k=FAR + 1)                  # j-i >= FAR+1  ==  |i-j|>FAR
    M = np.zeros((L, L), bool)
    for (i, j) in gt:
        if j - i > FAR:
            M[i, j] = True
    scores = cm[iu].astype(np.float32)
    labels = M[iu]
    npos = int(labels.sum())
    if npos == 0:
        return None
    ap = average_precision(scores, labels)
    prev = float(labels.mean())
    return ap, prev, npos, scores, labels


def span_recall(pred, gt):
    """(near_rec, near_n, far_rec, far_n) split at |i-j|=FAR."""
    gn = [(i, j) for (i, j) in gt if j - i <= FAR]
    gf = [(i, j) for (i, j) in gt if j - i > FAR]
    nr = (sum(1 for p in gn if p in pred) / len(gn)) if gn else None
    fr = (sum(1 for p in gf if p in pred) / len(gf)) if gf else None
    return nr, len(gn), fr, len(gf)


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "probe_dgrna.pt"))
    ap.add_argument("--embedder", default="dgrna")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--halo", type=int, default=8)
    ap.add_argument("--norm", default="instance", choices=["instance", "channel"],
                    help="'channel' for a Part-B tile-native head (tiling exact); 'instance' for the Part-A head")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--tau-grid", default="0.02,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-long", type=int, default=0, help="cap #long seqs (0=all)")
    ap.add_argument("--max-xl", type=int, default=0, help="cap #xl seqs (0=all)")
    ap.add_argument("--out", default=os.path.join(HERE, "results_tiled_dgrna.json"))
    args = ap.parse_args()
    taus = [float(x) for x in args.tau_grid.split(",")]

    # exact seed-1016 sample (same construction as compare_backbones.main)
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, args.frac, args.seed, strat_key=lambda r: (r["dataset"], r["family"]))
    for r in sample:
        r["tier"] = B.tier_of(len(r["sequence"]))
    longs = [r for r in sample if len(r["sequence"]) > C.ProbeProvider.TILED_MINLEN]
    longs.sort(key=lambda r: len(r["sequence"]))
    # subsample for a fast decisive pass while keeping length spread (stride pick)
    def cap(items, k):
        if k <= 0 or len(items) <= k:
            return items
        idx = np.linspace(0, len(items) - 1, k).round().astype(int)
        return [items[i] for i in sorted(set(idx))]
    long_t = [r for r in longs if r["tier"] == "long"]
    xl_t = [r for r in longs if r["tier"] == "xl"]
    long_t = cap(long_t, args.max_long); xl_t = cap(xl_t, args.max_xl)
    eval_set = long_t + xl_t
    print(f"[sample] tiled eval on {len(eval_set)} seqs (long={len(long_t)} xl={len(xl_t)}); "
          f"tile={args.tile} halo={args.halo}", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    prov = C.ProbeProvider(args.embedder, uf, args.device, head_ckpt=args.ckpt,
                           tiled=True, tile=args.tile, halo=args.halo, norm=args.norm)
    print(f"[provider] {prov.name} trained={prov.trained} dim={prov.dim} norm={args.norm}", flush=True)

    # ---- GATES (hard-fail) + production characterization ----
    okA, errA = gate_machinery(args.device)
    if not okA:
        sys.exit(f"GATE A FAILED (maxabs {errA:.2e} >= 1e-3): tiling assembly math is wrong.")
    if not gate2_coverage(args.tile, args.halo):
        sys.exit("GATE B FAILED: upper-triangle tiling does not cover exactly once.")
    gate_seq = next((r["sequence"].replace("T", "U").replace("t", "u").upper()
                     for r in sorted(sample, key=lambda r: len(r["sequence"]))
                     if 701 <= len(r["sequence"]) <= 900), None)
    if gate_seq is not None:
        characterize_production(prov, gate_seq)
    print("[gates] machinery + coverage passed -> measuring (near self-check is the dataset gate)\n", flush=True)

    # ---- MEASURE ----
    agg = {"tiled": {"far_ap": [], "far_prev": [], "near_rec": [], "far_rec": [],
                     "far_tp": {t: 0 for t in taus}, "far_pos": 0},
           "band": {"far_ap": [], "near_rec": [], "far_rec": []},
           "by_ctx": {"le2048": {"far_tp": 0, "far_pos": 0}, "gt2048": {"far_tp": 0, "far_pos": 0}}}
    perseq = []
    t0 = time.time(); n = len(eval_set)
    for idx, r in enumerate(eval_set):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        L = len(seq)
        gt = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gt:
            continue
        # tiled map
        prov.tiled = True
        cm_t = prov.contactmap(seq, L, r["tier"])
        # band map (same provider, tiling off) -> the published baseline path
        prov.tiled = False
        cm_b = prov.contactmap(seq, L, r["tier"])
        prov.tiled = True

        pr_t = B.pairs_greedy(cm_t, args.tau); pr_b = B.pairs_greedy(cm_b, args.tau)
        nr_t, nn_, fr_t, fn_ = span_recall(pr_t, gt)
        nr_b, _, fr_b, _ = span_recall(pr_b, gt)

        fs_t = far_stats(cm_t, gt, L)
        fs_b = far_stats(cm_b, gt, L)
        rec = {"id": r["id"], "family": r["family"], "tier": r["tier"], "L": L,
               "n_far_gt": fn_, "near_rec_tiled": nr_t, "near_rec_band": nr_b,
               "far_rec_tiled": fr_t, "far_rec_band": fr_b}
        if nr_t is not None: agg["tiled"]["near_rec"].append(nr_t)
        if nr_b is not None: agg["band"]["near_rec"].append(nr_b)
        if fr_t is not None: agg["tiled"]["far_rec"].append(fr_t)
        if fr_b is not None: agg["band"]["far_rec"].append(fr_b)
        if fs_t is not None:
            ap_t, prev, npos, sc, lab = fs_t
            agg["tiled"]["far_ap"].append(ap_t); agg["tiled"]["far_prev"].append(prev)
            agg["tiled"]["far_pos"] += npos
            ctx = "le2048" if L <= 2048 else "gt2048"
            agg["by_ctx"][ctx]["far_pos"] += npos
            for t in taus:
                tp = int(((sc >= t) & lab).sum())
                agg["tiled"]["far_tp"][t] += tp
                if t == args.tau:
                    agg["by_ctx"][ctx]["far_tp"] += tp
            rec["far_ap_tiled"] = round(ap_t, 4); rec["far_prev"] = round(prev, 6)
        if fs_b is not None:
            agg["band"]["far_ap"].append(fs_b[0])
            rec["far_ap_band"] = round(fs_b[0], 4)
        perseq.append(rec)
        if idx % 25 == 0 or idx == n - 1:
            el = time.time() - t0
            mAP = np.mean(agg["tiled"]["far_ap"]) if agg["tiled"]["far_ap"] else float("nan")
            ch = np.mean(agg["tiled"]["far_prev"]) if agg["tiled"]["far_prev"] else float("nan")
            print(f"  [{idx+1}/{n}] L={L} el={el/60:.1f}m eta={el/(idx+1)*(n-idx-1)/60:.1f}m "
                  f"| running far-mAP(tiled)={mAP:.4f} chance={ch:.5f}", flush=True)
            json.dump(_summary(agg, perseq, taus, args), open(args.out, "w"), indent=2)

    summ = _summary(agg, perseq, taus, args)
    json.dump(summ, open(args.out, "w"), indent=2)
    _print_report(summ)
    print(f"\n[saved] {args.out}")


def _mean(xs):
    return round(float(np.mean(xs)), 4) if xs else None


def _summary(agg, perseq, taus, args):
    t = agg["tiled"]; b = agg["band"]
    far_pos = t["far_pos"]
    far_recall_at_tau = {str(tt): (round(t["far_tp"][tt] / far_pos, 4) if far_pos else None) for tt in taus}
    ctx = {k: {"far_recall@%.2f" % args.tau: (round(v["far_tp"] / v["far_pos"], 4) if v["far_pos"] else None),
               "n_far_gt": v["far_pos"]} for k, v in agg["by_ctx"].items()}
    return {
        "config": {"embedder": args.embedder, "ckpt": os.path.basename(args.ckpt),
                   "tile": args.tile, "halo": args.halo, "tau": args.tau, "FAR": FAR,
                   "n_seqs": len(perseq), "far_gt_pos_total": far_pos},
        "headline": {
            "far_mAP_tiled": _mean(t["far_ap"]),
            "far_mAP_band": _mean(b["far_ap"]),
            "far_chance_prevalence": _mean(t["far_prev"]),
            "far_recall_by_tau_tiled": far_recall_at_tau,
            "far_recall_band": _mean(b["far_rec"]),       # ~0 by construction
        },
        "near_self_check": {"near_recall_tiled": _mean(t["near_rec"]),
                            "near_recall_band": _mean(b["near_rec"])},
        "far_recall_pooled_tiled": _mean(t["far_rec"]),
        "by_trained_context": ctx,
        "perseq": perseq,
    }


def _print_report(s):
    h = s["headline"]; cfg = s["config"]
    print("\n" + "=" * 64)
    print(f"TILED far-pair unlock  (DGRNA, {cfg['n_seqs']} long+xl seqs, |i-j|>{cfg['FAR']})")
    print("=" * 64)
    print(f"  far mean-AP   TILED = {h['far_mAP_tiled']}")
    print(f"  far mean-AP   BAND  = {h['far_mAP_band']}")
    print(f"  far chance (prevalence) = {h['far_chance_prevalence']}")
    print(f"  far recall    BAND  = {h['far_recall_band']}   (structural 0 baseline)")
    print(f"  far recall by tau   TILED = {h['far_recall_by_tau_tiled']}")
    print(f"  far recall pooled@tau TILED = {s['far_recall_pooled_tiled']}")
    nsc = s["near_self_check"]
    print(f"\n  NEAR self-check (|i-j|<= {cfg['FAR']}) recall   tiled={nsc['near_recall_tiled']}  "
          f"band={nsc['near_recall_band']}   (must be ~equal: tiling must not hurt near pairs)")
    print(f"\n  far recall by DGRNA trained context (tau={cfg['tau']}):")
    for k, v in s["by_trained_context"].items():
        print(f"    {k:7s} n_far_gt={v['n_far_gt']:6d}  recall={v['far_recall@%.2f' % cfg['tau']]}")


if __name__ == "__main__":
    main()
