#!/usr/bin/env python3
"""SHAPE/DMS benchmark harness (generalized from run_stage0.py) — FAIR evidence-on head-to-head.

For each RNA dir under shape_benchmark/data/ (gold.json carries reactivity_kind = SHAPE|DMS):
  A. RNAstructure Fold + reactivity  (-sh for SHAPE, -dms for DMS)   "SuperFold engine, evidence ON"
  a. RNAstructure Fold (sequence only)                               auxiliary: what evidence adds
  B. UltraFold --engine eternafold (+ --DMS for DMS) on the .map     "UltraFold, evidence ON"
  C. our DGRNA model, sequence ONLY, with the DEPLOYED length routing:
        short (L<=150) -> orig band head (probe_dgrna.pt, instance)
        else           -> partD tiled head (probe_dgrna_tiled_partD.pt, channel)
        decoder = pairs_deployed (nested-DP L<=600, greedy above)

Scores every method vs gold (P/R/F1, min_sep>=4) + long-range span recall. Saves results_bench.json.
Run:  .venv/bin/python shape_benchmark/run_bench.py                 (all RNAs)
      .venv/bin/python shape_benchmark/run_bench.py --only ADDRSW,CIDGMP
"""
import argparse, glob, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B
import compare_backbones as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
MIN_SEP = B.MIN_SEP
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
ETERNA_SRC = os.path.join(REPO, "tools/physics/EternaFold/src")
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
FOLD = os.path.join(RS_BIN, "Fold")
ULTRAFOLD = os.path.join(REPO, "src/ultrafold/Ultrafold.py")
ORIG = os.path.join(HERE, "..", "probe_dgrna.pt")
PARTD = os.path.join(HERE, "..", "probe_dgrna_tiled_partD.pt")
TOOL_ENV = dict(os.environ, PATH=RS_BIN + ":" + ETERNA_SRC + ":" + os.environ.get("PATH", ""), DATAPATH=DATAPATH)


def ct_to_pairs(path):
    pairs = set(); seen = False
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2 and ("ENERGY" in ln or "dG" in ln or (p[0].isdigit() and len(p) < 5)):
            if seen: break
            seen = True; continue
        if len(p) >= 6:
            try: i = int(p[0]); j = int(p[4])
            except ValueError: continue
            if j > i: pairs.add((i - 1, j - 1))
    return {(i, j) for (i, j) in pairs if j - i >= MIN_SEP}


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def span_recall(pred, gold):
    bk = {"<200": [0, 0], "200-1000": [0, 0], ">1000": [0, 0]}
    for (i, j) in gold:
        d = j - i; b = "<200" if d < 200 else ("200-1000" if d <= 1000 else ">1000")
        bk[b][1] += 1
        if (i, j) in pred: bk[b][0] += 1
    return {b: {"recall": round(c[0] / c[1], 4) if c[1] else None, "n": c[1]} for b, c in bk.items()}


def run_rnastructure(d, kind, evidence):
    fa = glob.glob(os.path.join(d, "*.fasta"))[0]
    sh = glob.glob(os.path.join(d, "*.shape"))[0]
    out = os.path.join(d, "_rs_%s.ct" % ("ev" if evidence else "seq"))
    flag = ("-dms" if kind == "DMS" else "-sh")
    cmd = [FOLD, fa, out, "-m", "1"] + ([flag, sh] if evidence else [])
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, capture_output=True, text=True, timeout=3600)
    dt = time.time() - t0
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        return None, dt, "no ct (rc=%d): %s" % (r.returncode, r.stderr[:160])
    return ct_to_pairs(out), dt, ""


def run_ultrafold(d, kind):
    mp = glob.glob(os.path.join(d, "*.map"))[0]
    wd = os.path.join(d, "_uf"); os.makedirs(wd, exist_ok=True)
    cmd = [sys.executable, ULTRAFOLD, os.path.abspath(mp), "--engine", "eternafold", "--np", "8"]
    if kind == "DMS": cmd.append("--DMS")
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, cwd=wd, capture_output=True, text=True, timeout=7200)
    dt = time.time() - t0
    cts = sorted(glob.glob(os.path.join(wd, "results", "merged_wPK_*.ct"))) or \
          sorted(glob.glob(os.path.join(wd, "results", "merged_*.ct")))
    if not cts:
        return None, dt, "no ct (rc=%d): %s" % (r.returncode, (r.stderr or r.stdout)[-200:])
    return ct_to_pairs(cts[-1]), dt, ""


def run_our_model(seq, provs):
    L = len(seq); tier = B.tier_of(L)
    prov = provs["orig"] if tier == "short" else provs["partD"]
    t0 = time.time()
    cm = prov.contactmap(seq, L, tier)
    return B.pairs_deployed(cm, 0.1), time.time() - t0, tier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-ultrafold", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results_bench.json"))
    args = ap.parse_args()
    rnas = sorted(n for n in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, n)))
    if args.only: rnas = args.only.split(",")
    print("[bench] RNAs: %s" % rnas, flush=True)

    uf = B.load_engine(os.path.abspath(ULTRAFOLD))
    provs = {"orig": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.abspath(ORIG), tiled=False, norm="instance"),
             "partD": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.abspath(PARTD), tiled=True, norm="channel")}

    results = {}
    for name in rnas:
        d = os.path.join(DATA, name)
        g = json.load(open(os.path.join(d, "gold.json")))
        seq = g["sequence"]; kind = g.get("reactivity_kind", "SHAPE")
        gold = {(i, j) for i, j in map(tuple, g["pairs"])}
        print("\n=== %s  L=%d  kind=%s  gold=%d  leakfree=%s ===" % (name, len(seq), kind, len(gold), g.get("leakage_free", "?")), flush=True)
        M = {}
        pred, dt, tier = run_our_model(seq, provs)
        M["our_model_seqonly"] = (pred, dt, "tier=" + tier)
        print("  our_model_seqonly      %5.1fs  OK (%s head)" % (dt, "orig" if tier == "short" else "partD"), flush=True)
        pred, dt, err = run_rnastructure(d, kind, evidence=True)
        M["rnastructure_%s" % kind] = (pred, dt, err)
        print("  rnastructure_%-4s      %5.1fs  %s" % (kind, dt, "OK" if pred is not None else "FAIL " + err), flush=True)
        pred, dt, err = run_rnastructure(d, kind, evidence=False)
        M["rnastructure_seqonly"] = (pred, dt, err)
        print("  rnastructure_seqonly   %5.1fs  %s" % (dt, "OK" if pred is not None else "FAIL " + err), flush=True)
        if not args.skip_ultrafold:
            pred, dt, err = run_ultrafold(d, kind)
            M["ultrafold_%s" % kind] = (pred, dt, err)
            print("  ultrafold_%-4s         %5.1fs  %s" % (kind, dt, "OK" if pred is not None else "FAIL " + err), flush=True)
        scored = {}
        for m, (pred, dt, extra) in M.items():
            if pred is None: scored[m] = {"error": extra, "secs": round(dt, 1)}
            else: scored[m] = dict(prf(pred, gold), secs=round(dt, 1), span_recall=span_recall(pred, gold), n_pred=len(pred))
        results[name] = {"length": len(seq), "kind": kind, "n_gold": len(gold),
                         "leakage_free": g.get("leakage_free"), "family": g.get("family"),
                         "reactivity_coverage": g.get("reactivity_coverage"), "methods": scored}
        json.dump(results, open(args.out, "w"), indent=2)

    print("\n" + "=" * 92)
    print("SHAPE/DMS BENCHMARK   (P / R / F1 vs gold; evidence ON for the reactivity tools; our model = sequence only)")
    print("=" * 92)
    hdr = "  %-22s %6s %6s %6s   %-8s %5s" % ("method", "P", "R", "F1", "kind", "secs")
    for name, R in results.items():
        print("\n%s  (L=%d, %s, gold=%d, react_cov=%s, leak_free=%s)" % (name, R["length"], R["kind"], R["n_gold"], R.get("reactivity_coverage"), R.get("leakage_free")))
        print(hdr)
        order = [k for k in ["ultrafold_SHAPE", "ultrafold_DMS", "rnastructure_SHAPE", "rnastructure_DMS", "rnastructure_seqonly", "our_model_seqonly"] if k in R["methods"]]
        for m in order:
            a = R["methods"][m]
            if "error" in a: print("  %-22s  FAIL %s" % (m, a["error"][:44])); continue
            print("  %-22s %6.3f %6.3f %6.3f   %-8s %5.1f" % (m, a["precision"], a["recall"], a["f1"], R["kind"], a["secs"]))
    print("\n[saved] %s" % args.out)


if __name__ == "__main__":
    main()
