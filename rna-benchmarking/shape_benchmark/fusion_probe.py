#!/usr/bin/env python3
"""Zero-training fusion probe: does mixing our DGRNA probe's LxL probability map with a
McCaskill (RNAstructure partition) base-pair-probability matrix beat either alone?

  P_fused_lin(w) = w * P_ours + (1-w) * P_phys           w in {0.0, 0.1, ... 1.0}
  P_fused_geo(w) = P_ours**w * P_phys**(1-w)             (geometric mean version)

Decoded with the DEPLOYED decoder (benchmark_real.pairs_deployed, tau=0.1, MIN_SEP=4)
and also with plain pairs_greedy, scored vs gold on the 7 leakage-free RME molecules.

Also reports decoder-free ranking quality: precision/recall of the top-k raw upper-triangle
cells at k = 1x/2x/5x |gold|, for ours and for physics.

HONESTY: choosing w on these same 7 molecules is test-set tuning. The full curve is
reported; w=0 is pure physics, w=1 is pure ours. No w is claimed as "the" setting.

Run: .venv/bin/python shape_benchmark/fusion_probe.py
"""
import glob, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B
import compare_backbones as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
ETERNA_SRC = os.path.join(REPO, "tools/physics/EternaFold/src")
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
ULTRAFOLD = os.path.join(REPO, "src/ultrafold/Ultrafold.py")
ORIG = os.path.join(HERE, "..", "probe_dgrna.pt")
PARTD = os.path.join(HERE, "..", "probe_dgrna_tiled_partD.pt")
TOOL_ENV = dict(os.environ, PATH=RS_BIN + ":" + ETERNA_SRC + ":" + os.environ.get("PATH", ""),
                DATAPATH=DATAPATH)
SCRATCH = "/mnt/work_1/vemu9934/_tmp/fusion_probe"
MIN_SEP = B.MIN_SEP
TAU = 0.1
WS = [round(0.1 * k, 1) for k in range(11)]
RME = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn, "n_pred": len(pred)}


def bpp_matrix(d, name, L):
    """McCaskill BPP via RNAstructure partition + ProbabilityPlot -t.
    Text output column 3 is -log10(P) -> P = 10**(-x). 1-indexed i<j."""
    os.makedirs(SCRATCH, exist_ok=True)
    fa = glob.glob(os.path.join(d, "*.fasta"))[0]
    pfs = os.path.join(SCRATCH, name + ".pfs")
    txt = os.path.join(SCRATCH, name + ".bpp.txt")
    if not os.path.exists(txt):
        r = subprocess.run([os.path.join(RS_BIN, "partition"), fa, pfs],
                           env=TOOL_ENV, capture_output=True, text=True, timeout=7200)
        if not os.path.exists(pfs):
            raise RuntimeError("partition failed rc=%d %s" % (r.returncode, r.stderr[-300:]))
        r = subprocess.run([os.path.join(RS_BIN, "ProbabilityPlot"), pfs, txt, "-t"],
                           env=TOOL_ENV, capture_output=True, text=True, timeout=7200)
        if not os.path.exists(txt):
            raise RuntimeError("ProbabilityPlot failed rc=%d %s" % (r.returncode, r.stderr[-300:]))
    M = np.zeros((L, L), np.float32)
    with open(txt) as fh:
        lines = fh.read().splitlines()
    for ln in lines[2:]:                      # line0 = length, line1 = header
        p = ln.split()
        if len(p) < 3:
            continue
        try:
            i = int(p[0]) - 1; j = int(p[1]) - 1; v = float(p[2])
        except ValueError:
            continue
        pr = 10.0 ** (-v)
        M[i, j] = pr; M[j, i] = pr
    return M


def topk_stats(cm, gold, L, ks):
    iu = np.triu_indices(L, k=MIN_SEP)
    v = cm[iu]
    order = np.argsort(-v)
    out = {}
    for tag, k in ks:
        k = min(k, len(order))
        sel = order[:k]
        pred = {(int(iu[0][t]), int(iu[1][t])) for t in sel}
        tp = len(pred & gold)
        out[tag] = {"k": int(k), "precision": round(tp / k, 4) if k else 0.0,
                    "recall": round(tp / len(gold), 4) if gold else 0.0, "tp": tp}
    return out


def main():
    uf = B.load_engine(os.path.abspath(ULTRAFOLD))
    provs = {"orig": C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=os.path.abspath(ORIG),
                                     tiled=False, norm="instance"),
             "partD": C.ProbeProvider("dgrna", uf, "cuda", head_ckpt=os.path.abspath(PARTD),
                                      tiled=True, norm="channel")}
    out_path = os.path.join(HERE, "results_fusion_probe.json")
    results = {"config": {"tau": TAU, "min_sep": MIN_SEP, "ws": WS,
                          "decoder": "benchmark_real.pairs_deployed (nested DP for L<=600)",
                          "physics": "RNAstructure partition + ProbabilityPlot -t (McCaskill BPP, sequence only)",
                          "note": "w=1 is pure ours, w=0 is pure physics. Selecting w on these 7 molecules would be test-set tuning."},
               "molecules": {}}

    for name in RME:
        d = os.path.join(DATA, name)
        g = json.load(open(os.path.join(d, "gold.json")))
        seq = g["sequence"]; L = len(seq)
        gold = {(i, j) for i, j in map(tuple, g["pairs"]) if j - i >= MIN_SEP}
        tier = B.tier_of(L)
        prov = provs["orig"] if tier == "short" else provs["partD"]
        P_ours = np.asarray(prov.contactmap(seq, L, tier), np.float32)
        P_phys = bpp_matrix(d, name, L)
        print("[%s] L=%d gold=%d tier=%s  ours max=%.3f phys max=%.3f" %
              (name, L, len(gold), tier, P_ours.max(), P_phys.max()), flush=True)

        rec = {"length": L, "n_gold": len(gold), "tier": tier,
               "kind": g.get("reactivity_kind"), "sweep": {}, "sweep_geo": {}, "topk": {}}
        ks = [("1x", len(gold)), ("2x", 2 * len(gold)), ("5x", 5 * len(gold))]
        rec["topk"]["ours"] = topk_stats(P_ours, gold, L, ks)
        rec["topk"]["physics"] = topk_stats(P_phys, gold, L, ks)

        eps = 1e-9
        for w in WS:
            lin = w * P_ours + (1.0 - w) * P_phys
            geo = np.exp(w * np.log(P_ours + eps) + (1.0 - w) * np.log(P_phys + eps))
            rec["sweep"][str(w)] = {
                "deployed": prf(B.pairs_deployed(lin, TAU), gold),
                "greedy": prf(B.pairs_greedy(lin, TAU), gold)}
            rec["sweep_geo"][str(w)] = {
                "deployed": prf(B.pairs_deployed(geo, TAU), gold),
                "greedy": prf(B.pairs_greedy(geo, TAU), gold)}
        results["molecules"][name] = rec
        json.dump(results, open(out_path, "w"), indent=2)   # incremental save

    # aggregate: mean F1 across molecules (and micro over pooled pairs proxy = mean here)
    agg = {}
    for sk in ("sweep", "sweep_geo"):
        agg[sk] = {}
        for w in WS:
            for dec in ("deployed", "greedy"):
                f1s = [results["molecules"][m][sk][str(w)][dec]["f1"] for m in RME]
                tp = sum(results["molecules"][m][sk][str(w)][dec]["tp"] for m in RME)
                fp = sum(results["molecules"][m][sk][str(w)][dec]["fp"] for m in RME)
                fn = sum(results["molecules"][m][sk][str(w)][dec]["fn"] for m in RME)
                agg[sk].setdefault(str(w), {})[dec] = {
                    "mean_f1": round(float(np.mean(f1s)), 4),
                    "micro_f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0}
    agg["topk_mean"] = {}
    for src in ("ours", "physics"):
        agg["topk_mean"][src] = {t: {"precision": round(float(np.mean([results["molecules"][m]["topk"][src][t]["precision"] for m in RME])), 4),
                                     "recall": round(float(np.mean([results["molecules"][m]["topk"][src][t]["recall"] for m in RME])), 4)}
                                 for t in ("1x", "2x", "5x")}
    results["aggregate"] = agg
    json.dump(results, open(out_path, "w"), indent=2)

    print("\n=== AGGREGATE (mean F1 over 7 RME molecules) ===")
    print("  %-5s %-12s %-12s %-12s %-12s" % ("w", "lin/deploy", "lin/greedy", "geo/deploy", "geo/greedy"))
    for w in WS:
        print("  %-5s %-12.4f %-12.4f %-12.4f %-12.4f" % (
            w, agg["sweep"][str(w)]["deployed"]["mean_f1"], agg["sweep"][str(w)]["greedy"]["mean_f1"],
            agg["sweep_geo"][str(w)]["deployed"]["mean_f1"], agg["sweep_geo"][str(w)]["greedy"]["mean_f1"]))
    print("\n[saved] %s" % out_path)


if __name__ == "__main__":
    main()
