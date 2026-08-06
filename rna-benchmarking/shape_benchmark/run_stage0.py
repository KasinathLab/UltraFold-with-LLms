#!/usr/bin/env python3
"""Stage-0 SHAPE benchmark harness — a fair, evidence-on head-to-head on RNAs that have BOTH
SHAPE/DMS reactivity AND a trusted reference structure.

For each RNA (a subdir of shape_benchmark/data/ built by prep_*.py: gold.json + .fasta/.shape/.map):
  A. RNAstructure Fold -sh   -> SHAPE-directed thermodynamic MFE   ("SuperFold engine, SHAPE ON")
  a. RNAstructure Fold       -> sequence-only MFE  (auxiliary: shows what SHAPE contributes)
  B. UltraFold --engine eternafold on the .map -> SHAPE-directed windowed folding ("UltraFold, SHAPE ON")
  C. our DGRNA model         -> sequence ONLY (partD tiled head + deployed greedy/nested decoder)

Scores every method vs the gold structure with the SAME metric (P/R/F1, min_sep>=4), plus
long-range span recall (<200 / 200-1000 / >1000) and pseudoknot-pair recall. Saves results_stage0.json.

Env for the external engines is set inside each subprocess (PATH/DATAPATH), so no shell setup needed.
Run:  .venv/bin/python shape_benchmark/run_stage0.py            (all RNAs under data/)
      .venv/bin/python shape_benchmark/run_stage0.py --only 16S
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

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
PARTD = os.path.join(HERE, "..", "probe_dgrna_tiled_partD.pt")

TOOL_ENV = dict(os.environ,
                PATH=f"{RS_BIN}:{ETERNA_SRC}:{os.environ.get('PATH','')}",
                DATAPATH=DATAPATH)


def ct_to_pairs(path):
    """Parse FIRST structure of an RNAstructure/UltraFold .ct -> set of 0-indexed pairs i<j."""
    pairs = set()
    with open(path) as f:
        lines = f.readlines()
    seen_header = False
    for ln in lines:
        p = ln.split()
        if len(p) >= 2 and ("ENERGY" in ln or "dG" in ln or p[0].isdigit() and len(p) < 5):
            # header line ("<L>  ENERGY = ...") -- stop if it's the 2nd structure
            if seen_header:
                break
            seen_header = True
            continue
        if len(p) >= 6:
            try:
                i = int(p[0]); j = int(p[4])
            except ValueError:
                continue
            if j > i:
                pairs.add((i - 1, j - 1))
    return {(i, j) for (i, j) in pairs if j - i >= MIN_SEP}


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


def span_recall(pred, gold):
    buckets = {"<200": [0, 0], "200-1000": [0, 0], ">1000": [0, 0]}
    for (i, j) in gold:
        d = j - i
        b = "<200" if d < 200 else ("200-1000" if d <= 1000 else ">1000")
        buckets[b][1] += 1
        if (i, j) in pred:
            buckets[b][0] += 1
    return {b: {"recall": round(c[0] / c[1], 4) if c[1] else None, "n": c[1]} for b, c in buckets.items()}


# ---------- runners ----------
def run_rnastructure(d, shape_on):
    fa = os.path.join(d, os.path.basename(d) + ".fasta")
    if not os.path.exists(fa):
        fa = glob.glob(os.path.join(d, "*.fasta"))[0]
    sh = glob.glob(os.path.join(d, "*.shape"))[0]
    out = os.path.join(d, f"_rnastructure_{'sh' if shape_on else 'seq'}.ct")
    cmd = [FOLD, fa, out, "-m", "1"] + (["-sh", sh] if shape_on else [])
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, capture_output=True, text=True, timeout=3600)
    dt = time.time() - t0
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        return None, dt, f"no ct (rc={r.returncode}): {r.stderr[:160]}"
    return ct_to_pairs(out), dt, ""


def run_ultrafold(d, engine="eternafold"):
    mp = glob.glob(os.path.join(d, "*.map"))[0]
    wd = os.path.join(d, f"_uf_{engine}")
    os.makedirs(wd, exist_ok=True)
    cmd = [sys.executable, ULTRAFOLD, os.path.abspath(mp), "--engine", engine, "--np", "8"]
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, cwd=wd, capture_output=True, text=True, timeout=7200)
    dt = time.time() - t0
    cts = sorted(glob.glob(os.path.join(wd, "results", "merged_wPK_*.ct"))) or \
        sorted(glob.glob(os.path.join(wd, "results", "merged_*.ct")))
    if not cts:
        return None, dt, f"no ct (rc={r.returncode}): {(r.stderr or r.stdout)[-200:]}"
    return ct_to_pairs(cts[-1]), dt, ""


def run_our_model(seq, prov):
    L = len(seq)
    tier = B.tier_of(L)
    t0 = time.time()
    cm = prov.contactmap(seq, L, tier)
    pred = B.pairs_deployed(cm, 0.1)
    return pred, time.time() - t0, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="run just this RNA subdir name (e.g. 16S)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-ultrafold", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results_stage0.json"))
    args = ap.parse_args()

    rnas = sorted(n for n in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, n)))
    if args.only:
        rnas = [args.only]
    print(f"[stage0] RNAs: {rnas}", flush=True)

    # our model (shared frozen DGRNA + partD tiled head)
    uf = B.load_engine(os.path.abspath(ULTRAFOLD))
    prov = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.abspath(PARTD),
                           tiled=True, norm="channel")

    results = {}
    for name in rnas:
        d = os.path.join(DATA, name)
        gold_j = json.load(open(os.path.join(d, "gold.json")))
        seq = gold_j["sequence"]
        gold = {(i, j) for i, j in map(tuple, gold_j["pairs"])}
        pk_pairs = set()  # gold pairs that are pseudoknotted are already in `gold`; recall reported overall
        print(f"\n=== {name}  L={len(seq)}  gold_pairs={len(gold)} ===", flush=True)

        methods = {}
        # C: our model (fast, GPU) first
        pred, dt, err = run_our_model(seq, prov)
        methods["our_model_seqonly"] = (pred, dt, err)
        print(f"  our_model_seqonly     {dt:5.1f}s  {'OK' if pred is not None else 'FAIL '+err}", flush=True)
        # A: RNAstructure + SHAPE
        pred, dt, err = run_rnastructure(d, shape_on=True)
        methods["rnastructure_SHAPE"] = (pred, dt, err)
        print(f"  rnastructure_SHAPE    {dt:5.1f}s  {'OK' if pred is not None else 'FAIL '+err}", flush=True)
        # a: RNAstructure seq-only (auxiliary)
        pred, dt, err = run_rnastructure(d, shape_on=False)
        methods["rnastructure_seqonly"] = (pred, dt, err)
        print(f"  rnastructure_seqonly  {dt:5.1f}s  {'OK' if pred is not None else 'FAIL '+err}", flush=True)
        # B: UltraFold + SHAPE (eternafold engine)
        if not args.skip_ultrafold:
            pred, dt, err = run_ultrafold(d, engine="eternafold")
            methods["ultrafold_SHAPE"] = (pred, dt, err)
            print(f"  ultrafold_SHAPE       {dt:5.1f}s  {'OK' if pred is not None else 'FAIL '+err}", flush=True)

        scored = {}
        for m, (pred, dt, err) in methods.items():
            if pred is None:
                scored[m] = {"error": err, "secs": round(dt, 1)}
                continue
            scored[m] = {**prf(pred, gold), "secs": round(dt, 1),
                         "span_recall": span_recall(pred, gold), "n_pred": len(pred)}
        results[name] = {"length": len(seq), "n_gold": len(gold),
                         "span_hist": gold_j["span_hist"], "methods": scored}
        json.dump(results, open(args.out, "w"), indent=2)

    # print table
    print("\n" + "=" * 78)
    print("STAGE-0 SHAPE BENCHMARK  (P / R / F1 vs gold; SHAPE-on unless noted)")
    print("=" * 78)
    for name, R in results.items():
        print(f"\n{name}  (L={R['length']}, gold_pairs={R['n_gold']}, span={R['span_hist']})")
        print(f"  {'method':24s} {'P':>6s} {'R':>6s} {'F1':>6s}   {'<200':>6s} {'200-1k':>7s} {'>1k':>5s}  {'secs':>6s}")
        order = ["ultrafold_SHAPE", "rnastructure_SHAPE", "rnastructure_seqonly", "our_model_seqonly"]
        for m in order:
            a = R["methods"].get(m)
            if not a:
                continue
            if "error" in a:
                print(f"  {m:24s}  FAIL: {a['error'][:40]}")
                continue
            sr = a["span_recall"]
            def g(b): return f"{sr[b]['recall']}" if sr[b]['recall'] is not None else "-"
            print(f"  {m:24s} {a['precision']:6.3f} {a['recall']:6.3f} {a['f1']:6.3f}   "
                  f"{g('<200'):>6s} {g('200-1000'):>7s} {g('>1000'):>5s}  {a['secs']:6.1f}")
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
