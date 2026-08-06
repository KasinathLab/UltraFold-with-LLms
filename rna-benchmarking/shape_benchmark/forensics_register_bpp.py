#!/usr/bin/env python3
"""(a) register/partner-error analysis on high-confidence FPs
   (b) correlation of our contact map with RNAstructure McCaskill BPP."""
import json, os, subprocess, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "_forensics")
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
ENV = dict(os.environ, PATH=RS_BIN + ":" + os.environ.get("PATH", ""), DATAPATH=DATAPATH)
RNAS = ["ADDRSW", "CIDGMP", "GLYCFN", "HCV_domain2", "ASH1-E1", "ASH1-E2A", "RPS28B"]
CANON = {"AU", "UA", "GC", "CG", "GU", "UG"}


def bpp_matrix(name, seq):
    d = os.path.join(OUT, "bpp"); os.makedirs(d, exist_ok=True)
    fa = os.path.join(d, name + ".fa"); pfs = os.path.join(d, name + ".pfs"); txt = os.path.join(d, name + ".bpp.txt")
    open(fa, "w").write(">%s\n%s\n" % (name, seq))
    subprocess.run([os.path.join(RS_BIN, "partition"), fa, pfs], env=ENV, check=True, capture_output=True)
    subprocess.run([os.path.join(RS_BIN, "ProbabilityPlot"), pfs, txt, "-t"], env=ENV, check=True, capture_output=True)
    L = len(seq); M = np.zeros((L, L), np.float64)
    for ln in open(txt):
        p = ln.split()
        if len(p) == 3:
            try:
                i, j, v = int(p[0]), int(p[1]), float(p[2])
            except ValueError:
                continue
            M[i - 1, j - 1] = M[j - 1, i - 1] = 10 ** (-v)   # file stores -log10(prob)
    return M


def main():
    reg_rows = []
    print("=== (5) CORRELATION WITH RNAstructure McCaskill BPP (upper tri, |i-j|>=4) ===")
    print("%-12s %8s %8s %8s %8s %8s" % ("rna", "pearson", "spearman", "AUC_ours", "AUC_bpp", "top-n_overlap"))
    for n in RNAS:
        g = json.load(open(os.path.join(DATA, n, "gold.json")))
        seq = g["sequence"].upper().replace("T", "U"); L = len(seq)
        gold = {(int(i), int(j)) for i, j in g["pairs"] if int(j) - int(i) >= B.MIN_SEP}
        hn = "orig" if L <= 150 else "partD"
        cm = np.load(os.path.join(OUT, "%s__%s.npy" % (n, hn))).astype(np.float64)
        bp = bpp_matrix(n, seq)
        np.save(os.path.join(OUT, "%s__bpp.npy" % n), bp.astype(np.float32))
        iu = np.triu_indices(L, k=B.MIN_SEP)
        a, b = cm[iu], bp[iu]
        pear = np.corrcoef(a, b)[0, 1]
        from scipy.stats import spearmanr
        sp = spearmanr(a, b).statistic
        y = np.zeros(a.size, bool)
        key = {(int(x), int(yy)): t for t, (x, yy) in enumerate(zip(iu[0], iu[1]))}
        for p_ in gold:
            if p_ in key: y[key[p_]] = True
        def auc(sc):
            o = np.argsort(-sc); yy = y[o]
            npos, nneg = yy.sum(), (~yy).sum()
            return float((np.cumsum(~yy)[yy].sum()) / (npos * nneg))
        k = len(gold)
        ta = set(map(tuple, np.array(iu).T[np.argsort(-a)[:k]]))
        tb = set(map(tuple, np.array(iu).T[np.argsort(-b)[:k]]))
        print("%-12s %8.4f %8.4f %8.4f %8.4f %8d/%d" % (n, pear, sp, auc(a), auc(b), len(ta & tb), k))

    print()
    print("=== (a) REGISTER ANALYSIS: high-confidence FPs (p>=0.5, deployed head) ===")
    print("%-12s %5s %5s %5s %6s %6s  %s" % ("rna", "nHC", "TP", "FP", "1end", "offs", "median|shift|"))
    for n in RNAS:
        g = json.load(open(os.path.join(DATA, n, "gold.json")))
        seq = g["sequence"].upper().replace("T", "U"); L = len(seq)
        gold = {(int(i), int(j)) for i, j in g["pairs"] if int(j) - int(i) >= B.MIN_SEP}
        gi = {}; gj = {}
        for i, j in gold: gi.setdefault(i, []).append(j); gj.setdefault(j, []).append(i)
        goldbases = set([i for i, j in gold]) | set([j for i, j in gold])
        hn = "orig" if L <= 150 else "partD"
        cm = np.load(os.path.join(OUT, "%s__%s.npy" % (n, hn)))
        hc = [(i, j) for i in range(L) for j in range(i + B.MIN_SEP, L) if cm[i, j] >= 0.5]
        tp = [p for p in hc if p in gold]; fp = [p for p in hc if p not in gold]
        one = [p for p in fp if p[0] in gi or p[1] in gj]
        # both endpoints are paired in gold but to other partners
        bothpaired = [p for p in fp if p[0] in goldbases and p[1] in goldbases]
        shifts = []
        for i, j in fp:
            cands = [abs(i - i2) for i2 in gj.get(j, [])] + [abs(j - j2) for j2 in gi.get(i, [])]
            if cands: shifts.append(min(cands))
        print("%-12s %5d %5d %5d %6d %6d  %s (bothPairedInGold=%d)" % (
            n, len(hc), len(tp), len(fp), len(one), len(bothpaired),
            ("%.0f" % np.median(shifts)) if shifts else "-", len(bothpaired)))
        reg_rows.append((n, len(hc), len(tp), len(fp), len(one), len(bothpaired)))
    T = np.array([[r[1], r[2], r[3], r[4], r[5]] for r in reg_rows]).sum(0)
    print("POOLED  nHC=%d TP=%d FP=%d  FP-with-1-correct-endpoint=%d (%.1f%% of FP)  FP-both-endpoints-paired-in-gold=%d (%.1f%%)" % (
        T[0], T[1], T[2], T[3], 100 * T[3] / T[2], T[4], 100 * T[4] / T[2]))


if __name__ == "__main__":
    main()
