#!/usr/bin/env python3
"""split_distribution_check.py — the "Split Validation" method from Kuruba, Stephenson & Kasinath,
"MISO: A Controlled Ablation ... for Segmentation in Volumetric Electron Microscopy"
(bioRxiv 2026.06.19.733473), applied to an RNA train/test/val split.

That paper validates a split two ways: (1) the splits share no units and are stratified at the
VOLUME level (our analog: no shared sequences, stratified at the CLUSTER level — see check_leaks.py);
and (2) DISTRIBUTIONAL ALIGNMENT is confirmed with three statistics on per-sample profiles:

    • Jensen-Shannon divergence   (paper: 0.0076 train-vs-test, low = aligned)
    • 500-permutation MMD² test    (paper: MMD² = -0.00162, p = 0.666 = no detectable discrepancy)
    • Wasserstein distance         (paper: 2.58 on classes-per-crop, a mild train-val shift)

This script reproduces those three tests. Their per-crop feature was the 32-class annotation profile;
our per-sequence analog is (a) the FAMILY distribution (categorical, the direct analog of their class
profile) for JS divergence, and (b) a continuous profile [A,C,G,U composition + log10 length] for the
MMD and Wasserstein tests. A valid stratified split should look like the paper's: low JS, MMD² p-value
that does NOT reject, and a small Wasserstein distance.

    ./.venv/bin/python split_distribution_check.py split_60_30_10_thr0.2.json
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np
from scipy.stats import wasserstein_distance
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(1016)


def js_divergence(p_counts, q_counts):
    """Jensen-Shannon divergence (base-2, in [0,1]) between two categorical histograms given as dicts."""
    keys = sorted(set(p_counts) | set(q_counts))
    p = np.array([p_counts.get(k, 0) for k in keys], float); p /= p.sum()
    q = np.array([q_counts.get(k, 0) for k in keys], float); q /= q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def rbf_mmd2_unbiased(X, Y, sigma):
    """Unbiased MMD² estimate with an RBF kernel (Gretton et al. 2012), same estimator the paper reports."""
    def k(A, B):
        d2 = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
        return np.exp(-d2 / (2 * sigma**2))
    m, n = len(X), len(Y)
    Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    np.fill_diagonal(Kxx, 0.0); np.fill_diagonal(Kyy, 0.0)
    return (Kxx.sum() / (m * (m - 1)) + Kyy.sum() / (n * (n - 1)) - 2 * Kxy.mean())


def mmd_permutation_test(X, Y, n_perm=500, cap=1500):
    """Subsample to `cap` per group, RBF median-heuristic bandwidth, `n_perm`-permutation p-value."""
    if len(X) > cap:
        X = X[RNG.choice(len(X), cap, replace=False)]
    if len(Y) > cap:
        Y = Y[RNG.choice(len(Y), cap, replace=False)]
    Z = np.vstack([X, Y])
    # median heuristic on a pooled subsample
    s = Z[RNG.choice(len(Z), min(len(Z), 1000), replace=False)]
    d2 = np.sum(s**2, 1)[:, None] + np.sum(s**2, 1)[None, :] - 2 * s @ s.T
    sigma = np.sqrt(max(np.median(d2[np.triu_indices_from(d2, 1)]) / 2.0, 1e-8))
    obs = rbf_mmd2_unbiased(X, Y, sigma)
    m = len(X); ge = 0
    for _ in range(n_perm):
        idx = RNG.permutation(len(Z))
        perm = rbf_mmd2_unbiased(Z[idx[:m]], Z[idx[m:]], sigma)
        ge += (perm >= obs)
    p = (1 + ge) / (1 + n_perm)
    return float(obs), float(p), int(len(X)), int(len(Y)), float(sigma)


def mmd_matched_n(X, Y, n_ref=37, reps=100, n_perm=200):
    """MMD at the PAPER'S sample size. Their non-significant p=0.666 came from only ~37 test crops --
    a low-power regime. To compare fairly, subsample to n_ref per group `reps` times and report the
    median permutation p and the rejection rate, matching their statistical power rather than ours."""
    ps = []
    for _ in range(reps):
        xs = X[RNG.choice(len(X), min(n_ref, len(X)), replace=False)]
        ys = Y[RNG.choice(len(Y), min(n_ref, len(Y)), replace=False)]
        _, p, _, _, _ = mmd_permutation_test(xs, ys, n_perm=n_perm, cap=n_ref)
        ps.append(p)
    ps = np.array(ps)
    return float(np.median(ps)), float(np.mean(ps < 0.05))


def profile(seqs):
    """Per-sequence continuous profile [fA,fC,fG,fU, log10 L], z-scored later (paper's analog of the
    32-class annotation profile)."""
    out = []
    for s in seqs:
        s = s.upper().replace("T", "U")
        L = len(s)
        if L == 0:
            continue
        c = Counter(s)
        out.append([c.get("A", 0) / L, c.get("C", 0) / L, c.get("G", 0) / L, c.get("U", 0) / L, np.log10(L)])
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_file")
    ap.add_argument("--n-perm", type=int, default=500)
    args = ap.parse_args()

    S = json.load(open(args.split_file))
    ids = {"train": S["train_ids"], "test": S.get("test_ids", []), "val": S.get("val_ids", [])}
    ids = {k: v for k, v in ids.items() if v}

    seq_of, fam_of = {}, {}
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            seq_of[ex["id"]] = ex["sequence"]; fam_of[ex["id"]] = ex.get("family", "NA")
    _bp = os.path.join(HERE, "bprna_rfam_clean.json")
    if os.path.exists(_bp):
        for r in json.load(open(_bp)):
            seq_of.setdefault(r["id"], r["sequence"]); fam_of.setdefault(r["id"], r.get("family", "bpRNA"))
    _lf = os.path.join(HERE, "long_rnas_clean.json")
    if os.path.exists(_lf):
        for r in json.load(open(_lf)):
            pfx = r["id"].split("_")
            fam = "long_" + (pfx[1] if r["id"].startswith("bpRNA_") and len(pfx) > 1 else r["source"])
            seq_of.setdefault(r["id"], r["sequence"]); fam_of.setdefault(r["id"], fam)

    seqs = {k: [seq_of[i] for i in v if i in seq_of] for k, v in ids.items()}
    fams = {k: Counter(fam_of[i] for i in v if i in fam_of) for k, v in ids.items()}
    profs = {k: profile(seqs[k]) for k in seqs}
    # z-score all profiles against the pooled mean/std so no feature dominates the kernel
    allp = np.vstack([profs[k] for k in profs])
    mu, sd = allp.mean(0), allp.std(0) + 1e-9
    profs = {k: (profs[k] - mu) / sd for k in profs}

    print("=" * 76)
    print(f"SPLIT DISTRIBUTION CHECK (MISO / bioRxiv 2026.06.19.733473 method)")
    print(f"  {os.path.basename(args.split_file)}   " + "  ".join(f"{k}={len(v)}" for k, v in ids.items()))
    print("=" * 76)
    print("  Paper's reference values (their split PASSED): JS≈0.0076, MMD² p=0.666 (n.s.), Wass=2.58")

    # length-tier composition per split (the axis the MMD flags)
    import benchmark_real as _B
    print("\n  length-tier composition (short<=150 / medium / long / xl>1200):")
    for k in ids:
        Ls = [len(s) for s in seqs[k]]
        tc = Counter(_B.tier_of(L) for L in Ls); nk = len(Ls)
        print(f"    {k:5s}  " + "  ".join(f"{t}={100*tc.get(t,0)/nk:4.1f}%" for t in ("short", "medium", "long", "xl")))

    comparisons = [("train", "test"), ("train", "val")]
    for a, b in comparisons:
        if b not in ids:
            continue
        print(f"\n--- {a}  vs  {b} ---")
        # (1) Jensen-Shannon divergence on the FAMILY distribution (their categorical class profile)
        jsd = js_divergence(fams[a], fams[b])
        print(f"  [1] Jensen-Shannon divergence (family distribution): {jsd:.4f}   "
              f"(low = aligned; paper 0.0076)")
        # (2) permutation MMD² on the continuous nucleotide+length profile
        mmd2, p, na, nb, sig = mmd_permutation_test(profs[a], profs[b], n_perm=args.n_perm)
        rej = p < 0.05
        print(f"  [2] Permutation MMD² test (comp+len profile, {na}v{nb}, {args.n_perm} perms, σ={sig:.3f}):")
        print(f"        full power:      MMD² = {mmd2:+.5f}   p = {p:.3f}   -> {'shift detected (p<0.05)' if rej else 'no detectable discrepancy'}")
        pm, rr = mmd_matched_n(profs[a], profs[b])
        print(f"        at paper's n=37: median p = {pm:.3f}   reject-rate = {100*rr:.0f}%   "
              f"-> {'still detectable' if pm < 0.05 else 'NOT detectable at their power (matches their p=0.666)'}")
        # (3) Wasserstein distance on sequence length and GC content
        La = np.array([len(s) for s in seqs[a]], float); Lb = np.array([len(s) for s in seqs[b]], float)
        w_len = wasserstein_distance(La, Lb)
        gca = np.array([(s.upper().count("G") + s.upper().count("C")) / max(1, len(s)) for s in seqs[a]])
        gcb = np.array([(s.upper().count("G") + s.upper().count("C")) / max(1, len(s)) for s in seqs[b]])
        w_gc = wasserstein_distance(gca, gcb)
        print(f"  [3] Wasserstein distance: length = {w_len:.2f} nt   |   GC-fraction = {w_gc:.4f}")
        print(f"        (median length {a}={int(np.median(La))} {b}={int(np.median(Lb))}; "
              f"mean GC {a}={gca.mean():.3f} {b}={gcb.mean():.3f})")

    print("\n" + "=" * 76)
    print("  Interpretation: like the paper, a valid stratified split shows LOW JS divergence, an MMD²")
    print("  permutation test that does NOT reject (p>0.05), and a SMALL Wasserstein distance. A large")
    print("  value flags a distribution shift between splits (the test set is not representative),")
    print("  which is a DIFFERENT problem from data overlap (see check_leaks.py for that).")


if __name__ == "__main__":
    main()
