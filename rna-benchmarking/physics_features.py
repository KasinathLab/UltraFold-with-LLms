#!/usr/bin/env python3
"""physics_features.py -- base-pair-probability (BPP) matrix extraction for RNA sequences.

Public API
----------
    bpp_matrix(seq, backend="vienna", **kw) -> np.ndarray (L, L) float32, symmetric, zero diagonal
    bpp_batch(seqs, backend=..., n_jobs=...) -> list of (L,L) arrays
    decode_threshold(P, tau=0.5, min_sep=4)  -> set of (i, j) 0-indexed pairs, i < j
    decode_mea(P, gamma=1.0, min_sep=4)      -> set of (i, j) via CONTRAfold-style MEA DP

MEASURED RESULTS (2026-07-23, this box) -- mean F1 on the 7 leakage-free RME molecules,
reference = RNAstructure MFE seq-only mean 0.769:
    vienna/mea_g1        0.7975   <-- recommended
    vienna/thresh0.5     0.7954
    rnastructure/th0.5   0.7888
    rnastructure/mea_g1  0.7619
    eternafold/mea_g1    0.6082
Per-sequence BPP wall-clock (median, 1 core): L=95 0.013s | L=198 0.049s | L=1542 8.01s (vienna)
                                              L=95 0.60s  | L=198 1.12s  | L=1542 33.1s (rnastructure)
                                              L=95 0.036s | L=198 0.136s | L=1542 11.8s (eternafold)
Whole 52,596-sequence training corpus with vienna: 29,349 s = 8.15 h on 1 core (measured on a
1,000-sequence random sample of the real corpus); ~47 min with bpp_batch(n_jobs=16) on this
32-core box (10.5x measured speedup).

Backends (all verified working on this box, 2026-07-23):
    "vienna"        ViennaRNA python bindings (v2.7.2, already in .venv). McCaskill partition
                    function, Turner 2004. FASTEST -- pure in-process, no file I/O.
    "rnastructure"  `partition` + `ProbabilityPlot -t` via subprocess. Turner 2004 (RNAstructure
                    parameterisation). Slower (process spawn + disk), but is the exact engine
                    used by shape_benchmark/run_bench.py, and supports SHAPE/DMS restraints.
    "eternafold"    EternaFold/CONTRAfold `contrafold predict --posteriors`. ML-trained
                    CONTRAfold-family model.

CLI
---
    .venv/bin/python physics_features.py --validate           # score all 7 RME molecules
    .venv/bin/python physics_features.py --timing             # timing at L=95/198/1542
    .venv/bin/python physics_features.py --seq GGGAAACCC
"""
import argparse, glob, json, os, re, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
ETERNA_SRC = os.path.join(REPO, "tools/physics/EternaFold/src")
SHAPE_DATA = os.path.join(HERE, "shape_benchmark", "data")
MIN_SEP = 4

TOOL_ENV = dict(os.environ, DATAPATH=DATAPATH,
                PATH=RS_BIN + ":" + ETERNA_SRC + ":" + os.environ.get("PATH", ""))


def _clean(seq):
    """Uppercase, T->U, non-ACGU -> N."""
    s = seq.strip().upper().replace("T", "U")
    return "".join(c if c in "ACGU" else "N" for c in s)


# --------------------------------------------------------------------------- vienna
def bpp_vienna(seq, temperature=37.0, shape_file=None):
    import RNA
    s = _clean(seq)
    L = len(s)
    md = RNA.md()
    md.temperature = temperature
    fc = RNA.fold_compound(s, md)
    if shape_file:
        fc.sc_add_SHAPE_deigan(shape_file, 1.8, -0.6)
    fc.pf()
    bp = fc.bpp()  # 1-indexed list-of-lists, upper triangle only
    P = np.zeros((L, L), dtype=np.float32)
    for i in range(1, L + 1):
        row = bp[i]
        for j in range(i + 1, L + 1):
            v = row[j]
            if v > 0:
                P[i - 1, j - 1] = v
    return P + P.T


# --------------------------------------------------------------------- rnastructure
def bpp_rnastructure(seq, shape_file=None, dms=False, smp=True, workdir=None):
    s = _clean(seq)
    L = len(s)
    tmp = workdir or tempfile.mkdtemp(prefix="bpp_rs_")
    own = workdir is None
    fa = os.path.join(tmp, "in.fasta")
    pfs = os.path.join(tmp, "out.pfs")
    txt = os.path.join(tmp, "out.txt")
    with open(fa, "w") as fh:
        fh.write(">q\n%s\n" % s)
    exe = os.path.join(RS_BIN, "partition-smp" if smp else "partition")
    cmd = [exe, fa, pfs]
    if shape_file:
        cmd += (["-dms", shape_file] if dms else ["-sh", shape_file])
    r = subprocess.run(cmd, env=TOOL_ENV, capture_output=True, text=True, timeout=7200)
    if not os.path.exists(pfs):
        raise RuntimeError("partition failed rc=%d: %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))
    r = subprocess.run([os.path.join(RS_BIN, "ProbabilityPlot"), pfs, txt, "-t"],
                       env=TOOL_ENV, capture_output=True, text=True, timeout=3600)
    if not os.path.exists(txt):
        raise RuntimeError("ProbabilityPlot failed rc=%d: %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))
    P = np.zeros((L, L), dtype=np.float32)
    with open(txt) as fh:
        for ln in fh:
            p = ln.split()
            if len(p) != 3:
                continue
            try:
                i, j, v = int(p[0]), int(p[1]), float(p[2])
            except ValueError:
                continue  # header lines
            # ProbabilityPlot -t emits -log10(prob)
            P[i - 1, j - 1] = 10.0 ** (-v)
    if own:
        for f in (fa, pfs, txt):
            if os.path.exists(f):
                os.remove(f)
        os.rmdir(tmp)
    return np.maximum(P, P.T)


# ----------------------------------------------------------------------- eternafold
def bpp_eternafold(seq, posterior_cutoff=1e-4):
    s = _clean(seq)
    L = len(s)
    tmp = tempfile.mkdtemp(prefix="bpp_ef_")
    fa = os.path.join(tmp, "in.fasta")
    post = os.path.join(tmp, "post.txt")
    with open(fa, "w") as fh:
        fh.write(">q\n%s\n" % s)
    exe = os.path.join(ETERNA_SRC, "contrafold")
    r = subprocess.run([exe, "predict", fa, "--posteriors", str(posterior_cutoff), post],
                       env=TOOL_ENV, capture_output=True, text=True, timeout=7200)
    if not os.path.exists(post):
        raise RuntimeError("contrafold failed rc=%d: %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))
    P = np.zeros((L, L), dtype=np.float32)
    with open(post) as fh:
        for ln in fh:
            p = ln.split()
            if len(p) < 2:
                continue
            i = int(p[0])
            for tok in p[2:]:
                j, v = tok.split(":")
                j, v = int(j), float(v)
                if j > i:
                    P[i - 1, j - 1] = v
    for f in (fa, post):
        if os.path.exists(f):
            os.remove(f)
    os.rmdir(tmp)
    return np.maximum(P, P.T)


_BACKENDS = {"vienna": bpp_vienna, "rnastructure": bpp_rnastructure, "eternafold": bpp_eternafold}


def bpp_matrix(seq, backend="vienna", **kw):
    """Return LxL float32 symmetric base-pair-probability matrix (0-indexed, zero diagonal)."""
    if backend not in _BACKENDS:
        raise ValueError("backend must be one of %s" % sorted(_BACKENDS))
    P = _BACKENDS[backend](seq, **kw)
    np.fill_diagonal(P, 0.0)
    return P.astype(np.float32)


def bpp_batch(seqs, backend="vienna", n_jobs=1, **kw):
    if n_jobs <= 1:
        return [bpp_matrix(s, backend=backend, **kw) for s in seqs]
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(partial(_bpp_worker, backend=backend, kw=kw), seqs))


def _bpp_worker(s, backend, kw):
    return bpp_matrix(s, backend=backend, **kw)


# ------------------------------------------------------------------------- decoders
def decode_threshold(P, tau=0.5, min_sep=MIN_SEP):
    """Greedy non-conflicting selection of pairs with prob >= tau, highest first."""
    L = P.shape[0]
    idx = np.triu_indices(L, k=min_sep)
    cand = [(P[i, j], i, j) for i, j in zip(*idx) if P[i, j] >= tau]
    cand.sort(reverse=True)
    used, pairs = set(), set()
    for _, i, j in cand:
        if i in used or j in used:
            continue
        used.add(i); used.add(j); pairs.add((int(i), int(j)))
    return pairs


def decode_mea(P, gamma=1.0, min_sep=MIN_SEP):
    """Maximum expected accuracy (CONTRAfold-style Nussinov DP) on the BPP matrix.

    Objective: sum_{(i,j) paired} 2*gamma*P[i,j]  +  sum_{i unpaired} q_i,
    with q_i = 1 - sum_j P[i,j] the marginal probability that i is unpaired.
    Returns a nested pair set (0-indexed, i < j, j - i >= min_sep).
    """
    L = P.shape[0]
    if L == 0:
        return set()
    S = 2.0 * gamma * P
    q = np.clip(1.0 - P.sum(axis=1), 0.0, 1.0)
    # M[i][j] = best score over the inclusive window i .. j-1  (empty when j <= i)
    M = np.zeros((L + 1, L + 1), dtype=np.float64)
    BT = np.full((L + 1, L + 1), -1, dtype=np.int32)  # -1 => last base unpaired; else partner k
    for span in range(1, L + 1):
        for i in range(0, L - span + 1):
            j = i + span - 1                       # last base of the window
            best = M[i][j] + q[j]                  # j unpaired
            choice = -1
            # j pairs with k, i <= k <= j-min_sep
            kmax = j - min_sep
            if kmax >= i:
                ks = np.arange(i, kmax + 1)
                pv = P[ks, j]
                ks = ks[pv > 0]
                if ks.size:
                    left = M[i, ks]                       # window i..k-1
                    right = M[ks + 1, j]                  # window k+1..j-1
                    vals = left + S[ks, j] + right
                    a = int(np.argmax(vals))
                    if vals[a] > best:
                        best, choice = float(vals[a]), int(ks[a])
            M[i][j + 1] = best
            BT[i][j + 1] = choice
    pairs = set()
    stack = [(0, L)]
    while stack:
        i, j = stack.pop()
        if j - i < 1:
            continue
        k = BT[i][j]
        if k < 0:
            stack.append((i, j - 1))
        else:
            pairs.add((int(k), int(j - 1)))
            stack.append((i, k))
            stack.append((k + 1, j - 1))
    return {(i, j) for i, j in pairs if j - i >= min_sep}


# ------------------------------------------------------------------------- scoring
def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn}


RME7 = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]


def validate(backends=("vienna", "rnastructure", "eternafold"), out=None):
    ref = {"ADDRSW": 1.000, "CIDGMP": 0.690, "GLYCFN": 0.535, "HCV_domain2": 0.868,
           "ASH1-E1": 0.723, "ASH1-E2A": 0.566, "RPS28B": 1.000}
    res = {}
    for name in RME7:
        d = os.path.join(SHAPE_DATA, name)
        g = json.load(open(os.path.join(d, "gold.json")))
        seq = g["sequence"]
        gold = {(i, j) for i, j in map(tuple, g["pairs"]) if j - i >= MIN_SEP}
        row = {"length": len(seq), "n_gold": len(gold),
               "rnastructure_mfe_reference_f1": ref[name], "methods": {}}
        for b in backends:
            try:
                t0 = time.time()
                P = bpp_matrix(seq, backend=b)
                dt = time.time() - t0
                for dec, fn in (("thresh0.5", lambda M: decode_threshold(M, 0.5)),
                                ("mea_g1", lambda M: decode_mea(M, 1.0))):
                    row["methods"]["%s/%s" % (b, dec)] = dict(prf(fn(P), gold), bpp_secs=round(dt, 3))
            except Exception as e:
                row["methods"][b] = {"error": "%s: %s" % (type(e).__name__, e)}
        res[name] = row
        print("[validate] %-12s L=%-5d %s" % (name, len(seq),
              " ".join("%s=%.3f" % (k, v.get("f1", float("nan"))) for k, v in row["methods"].items())), flush=True)
        if out:
            json.dump(res, open(out, "w"), indent=2)
    # means
    keys = sorted({k for r in res.values() for k in r["methods"] if "f1" in r["methods"][k]})
    means = {k: round(float(np.mean([res[n]["methods"][k]["f1"] for n in res if k in res[n]["methods"]])), 4)
             for k in keys}
    res["_mean_f1"] = means
    res["_reference_mean"] = 0.769
    print("\nMEAN F1: %s   (RNAstructure MFE seq-only reference mean = 0.769)" %
          json.dumps(means, indent=2))
    if out:
        json.dump(res, open(out, "w"), indent=2)
        print("[saved] %s" % out)
    return res


def timing(backends=("vienna", "rnastructure", "eternafold"), reps=3):
    targets = []
    for name in ["HCV_domain2", "GLYCFN"]:
        g = json.load(open(os.path.join(SHAPE_DATA, name, "gold.json")))
        targets.append((name, g["sequence"]))
    g16 = os.path.join(SHAPE_DATA, "16S", "gold.json")
    if os.path.exists(g16):
        targets.append(("16S", json.load(open(g16))["sequence"]))
    out = {}
    for name, seq in targets:
        out[name] = {"L": len(seq)}
        for b in backends:
            ts = []
            for _ in range(reps if len(seq) < 500 else 1):
                t0 = time.time()
                try:
                    bpp_matrix(seq, backend=b)
                    ts.append(time.time() - t0)
                except Exception as e:
                    ts = None
                    out[name][b] = "ERROR %s: %s" % (type(e).__name__, str(e)[:200])
                    break
            if ts:
                out[name][b] = round(float(np.median(ts)), 4)
        print("[timing] %s L=%d  %s" % (name, len(seq),
              {k: v for k, v in out[name].items() if k != "L"}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq")
    ap.add_argument("--backend", default="vienna", choices=sorted(_BACKENDS))
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--backends", default="vienna,rnastructure,eternafold")
    ap.add_argument("--out", default=os.path.join(HERE, "results_physics_features.json"))
    a = ap.parse_args()
    bl = tuple(a.backends.split(","))
    if a.validate:
        validate(bl, out=a.out)
    if a.timing:
        t = timing(bl)
        print(json.dumps(t, indent=2))
    if a.seq:
        P = bpp_matrix(a.seq, backend=a.backend)
        print("shape=%s dtype=%s sum=%.4f max=%.4f" % (P.shape, P.dtype, P.sum() / 2, P.max()))
        print("pairs@0.5:", sorted(decode_threshold(P, 0.5)))
    if not (a.validate or a.timing or a.seq):
        ap.print_help()


if __name__ == "__main__":
    main()
