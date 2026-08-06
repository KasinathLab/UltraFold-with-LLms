#!/usr/bin/env python3
"""audit_canonical.py -- does our model respect basic RNA chemistry?

For (a) the 7 leakage-free RME molecules and (b) ~50 sequences sampled from the
cluster-disjoint TEST split, this measures:
  1. raw probability map from the DEPLOYED routing (short -> probe_dgrna.pt instance head,
     longer -> probe_dgrna_tiled_partD.pt channel head), decoder = pairs_deployed(tau=0.1).
  2. fraction of PREDICTED pairs that are canonical WC (AU/UA/GC/CG) or wobble (GU/UG);
     same fraction for GOLD pairs.
  3. effect of a canonical MASK: logits -> -inf for every non-canonical (i,j), re-decode, re-score.
  4. effect of a minimum-helix-length filter (drop isolated pairs with no (i-1,j+1)/(i+1,j-1) neighbour),
     alone and stacked on top of the mask.
  5. is nucleotide identity linearly recoverable from the frozen DGRNA embeddings?
     (multinomial logistic regression emb -> {A,C,G,U}, train/test on disjoint sequences)

READ-ONLY: touches no checkpoint and no training code. Writes results_canonical_audit.json.
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import benchmark_real as B
import compare_backbones as C

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
ULTRAFOLD = os.path.join(REPO, "src/ultrafold/Ultrafold.py")
ORIG = os.path.abspath(os.path.join(HERE, "..", "probe_dgrna.pt"))
PARTD = os.path.abspath(os.path.join(HERE, "..", "probe_dgrna_tiled_partD.pt"))
SPLIT = os.path.abspath(os.path.join(HERE, "..", "split_clusterdisjoint_thr0.2.json"))
OUT = os.path.join(HERE, "results_canonical_audit.json")
MIN_SEP = B.MIN_SEP
TAU = 0.1

WC = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")}
WOBBLE = {("G", "U"), ("U", "G")}
CANON = WC | WOBBLE


def norm_seq(s):
    return s.replace("T", "U").replace("t", "u").upper()


def pair_kind(seq, i, j):
    a, b = seq[i], seq[j]
    if (a, b) in WC:
        return "WC"
    if (a, b) in WOBBLE:
        return "wobble"
    return "noncanonical"


def canon_mask(seq):
    """(L,L) bool: True where (i,j) is a canonical WC or wobble pair."""
    L = len(seq)
    arr = np.frombuffer(seq.encode(), dtype="S1")
    idx = {c: (arr == c.encode()) for c in "ACGU"}
    other = ~(idx["A"] | idx["C"] | idx["G"] | idx["U"])
    m = np.zeros((L, L), dtype=bool)
    for a, b in CANON:
        m |= np.outer(idx[a], idx[b])
    # a base that is not A/C/G/U (N, R, ...) is left UNMASKED (permissive) so the mask
    # can never remove a gold pair on an ambiguous letter.
    m |= np.outer(other, np.ones(L, dtype=bool))
    m |= np.outer(np.ones(L, dtype=bool), other)
    return m


def helix_filter(pairs, min_helix=2):
    """Drop pairs not stacked with a neighbouring pair (isolated pairs). min_helix=2 ==
    every kept pair must have (i-1,j+1) or (i+1,j-1) also predicted."""
    if min_helix <= 1:
        return set(pairs)
    P = set(pairs)
    return {(i, j) for (i, j) in P if (i - 1, j + 1) in P or (i + 1, j - 1) in P}


def prf(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn, "n_pred": len(pred)}


def composition(seq, pairs):
    c = {"WC": 0, "wobble": 0, "noncanonical": 0}
    for (i, j) in pairs:
        c[pair_kind(seq, i, j)] += 1
    n = max(1, len(pairs))
    return {**c, "n": len(pairs),
            "frac_canonical": round((c["WC"] + c["wobble"]) / n, 4),
            "frac_WC": round(c["WC"] / n, 4),
            "frac_wobble": round(c["wobble"] / n, 4),
            "frac_noncanonical": round(c["noncanonical"] / n, 4)}


def analyse(name, seq, gold, cm, extra=None):
    L = len(seq)
    m = canon_mask(seq)
    cm_masked = np.where(m, cm, 0.0)     # 0.0 < tau -> equivalent to logit = -inf for the decoder

    base = B.pairs_deployed(cm, TAU)
    masked = B.pairs_deployed(cm_masked, TAU)
    base_h = helix_filter(base)
    masked_h = helix_filter(masked)

    # how much probability mass sits on chemically impossible cells?
    iu = np.triu_indices(L, k=MIN_SEP)
    tri = cm[iu]; trim = m[iu]
    rec = {
        "name": name, "length": L, "n_gold": len(gold),
        "gold_composition": composition(seq, gold),
        "pred_composition": composition(seq, base),
        "pred_masked_composition": composition(seq, masked),
        "cand_frac_canonical": round(float(trim.mean()), 4),
        "prob_mass_frac_on_noncanonical": round(float(tri[~trim].sum() / max(1e-9, tri.sum())), 4),
        "mean_prob_canonical_cells": round(float(tri[trim].mean()), 5),
        "mean_prob_noncanonical_cells": round(float(tri[~trim].mean()), 5),
        "gold_pairs_removed_by_mask": int(sum(1 for (i, j) in gold if not m[i, j])),
        "scores": {
            "baseline": prf(base, gold),
            "canon_mask": prf(masked, gold),
            "helix_filter": prf(base_h, gold),
            "canon_mask+helix": prf(masked_h, gold),
        },
    }
    rec["delta_f1"] = {
        "canon_mask": round(rec["scores"]["canon_mask"]["f1"] - rec["scores"]["baseline"]["f1"], 4),
        "helix_filter": round(rec["scores"]["helix_filter"]["f1"] - rec["scores"]["baseline"]["f1"], 4),
        "canon_mask+helix": round(rec["scores"]["canon_mask+helix"]["f1"] - rec["scores"]["baseline"]["f1"], 4),
    }
    if extra:
        rec.update(extra)
    return rec


def aggregate(recs):
    if not recs:
        return {}
    def mean(f):
        return round(float(np.mean([f(r) for r in recs])), 4)
    agg = {"n_molecules": len(recs)}
    for k in ["baseline", "canon_mask", "helix_filter", "canon_mask+helix"]:
        tp = sum(r["scores"][k]["tp"] for r in recs)
        fp = sum(r["scores"][k]["fp"] for r in recs)
        fn = sum(r["scores"][k]["fn"] for r in recs)
        micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        agg[k] = {"mean_f1": mean(lambda r: r["scores"][k]["f1"]),
                  "mean_precision": mean(lambda r: r["scores"][k]["precision"]),
                  "mean_recall": mean(lambda r: r["scores"][k]["recall"]),
                  "micro_f1": round(micro, 4), "tp": tp, "fp": fp, "fn": fn}
    agg["delta_mean_f1_vs_baseline"] = {
        k: round(agg[k]["mean_f1"] - agg["baseline"]["mean_f1"], 4)
        for k in ["canon_mask", "helix_filter", "canon_mask+helix"]}
    agg["delta_micro_f1_vs_baseline"] = {
        k: round(agg[k]["micro_f1"] - agg["baseline"]["micro_f1"], 4)
        for k in ["canon_mask", "helix_filter", "canon_mask+helix"]}
    # pooled pair-composition (pair-weighted, not per-molecule mean)
    for tag, key in [("gold", "gold_composition"), ("pred", "pred_composition"),
                     ("pred_masked", "pred_masked_composition")]:
        tot = {c: sum(r[key][c] for r in recs) for c in ["WC", "wobble", "noncanonical"]}
        n = max(1, sum(tot.values()))
        agg[tag + "_composition_pooled"] = {
            **tot, "n": sum(tot.values()),
            "frac_canonical": round((tot["WC"] + tot["wobble"]) / n, 4),
            "frac_noncanonical": round(tot["noncanonical"] / n, 4)}
    agg["mean_frac_pred_canonical"] = mean(lambda r: r["pred_composition"]["frac_canonical"])
    agg["mean_frac_gold_canonical"] = mean(lambda r: r["gold_composition"]["frac_canonical"])
    agg["gold_pairs_removed_by_mask_total"] = sum(r["gold_pairs_removed_by_mask"] for r in recs)
    agg["mean_prob_mass_frac_on_noncanonical"] = mean(lambda r: r["prob_mass_frac_on_noncanonical"])
    agg["mean_cand_frac_canonical"] = mean(lambda r: r["cand_frac_canonical"])
    return agg


def nt_identity_probe(embed, rows, n_train_seqs=60, n_test_seqs=30, max_pos_per_seq=40, seed=0):
    """Can a linear model read the nucleotide off the frozen DGRNA embedding?
    Sequence-DISJOINT train/test so we measure identity readout, not memorisation."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    ALPH = "ACGU"
    def collect(rs):
        X, y = [], []
        for r in rs:
            s = norm_seq(r["sequence"])[:400]
            e = embed(s).detach().float().cpu().numpy()
            n = min(len(s), e.shape[0])
            idx = rng.choice(n, size=min(max_pos_per_seq, n), replace=False)
            for p in idx:
                if s[p] in ALPH:
                    X.append(e[p]); y.append(ALPH.index(s[p]))
        return np.asarray(X, np.float32), np.asarray(y)
    tr = rows[:n_train_seqs]; te = rows[n_train_seqs:n_train_seqs + n_test_seqs]
    Xtr, ytr = collect(tr); Xte, yte = collect(te)
    clf = LogisticRegression(max_iter=2000, n_jobs=-1)   # multinomial is the default/only mode now
    clf.fit(Xtr, ytr)
    acc = float(clf.score(Xte, yte))
    maj = float(np.bincount(yte, minlength=4).max() / len(yte))
    per = {}
    pr = clf.predict(Xte)
    for k, c in enumerate(ALPH):
        msk = yte == k
        per[c] = round(float((pr[msk] == k).mean()), 4) if msk.sum() else None
    cmx = np.zeros((4, 4), int)
    for t, p in zip(yte, pr):
        cmx[t, p] += 1
    return {"n_train_positions": int(len(ytr)), "n_test_positions": int(len(yte)),
            "n_train_seqs": len(tr), "n_test_seqs": len(te),
            "test_accuracy": round(acc, 4), "majority_baseline": round(maj, 4),
            "chance": 0.25, "per_nt_recall": per,
            "confusion_rows_true_ACGU_cols_pred": cmx.tolist(),
            "train_accuracy": round(float(clf.score(Xtr, ytr)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    res = {"meta": {"tau": TAU, "min_sep": MIN_SEP, "decoder": "pairs_deployed (nested DP<=600, greedy above)",
                    "heads": {"short(L<=150)": ORIG, "longer": PARTD},
                    "mask": "canonical = AU/UA/GC/CG/GU/UG; non-ACGU letters left unmasked",
                    "helix_filter": "drop pairs with no (i-1,j+1) or (i+1,j-1) partner (min_helix=2)",
                    "date": time.strftime("%Y-%m-%d %H:%M:%S")}}

    uf = B.load_engine(os.path.abspath(ULTRAFOLD))
    provs = {"orig": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=ORIG, tiled=False, norm="instance"),
             "partD": C.ProbeProvider("dgrna", uf, args.device, head_ckpt=PARTD, tiled=True, norm="channel")}

    def contactmap(seq):
        L = len(seq); tier = B.tier_of(L)
        prov = provs["orig"] if tier == "short" else provs["partD"]
        return prov.contactmap(seq, L, tier), tier

    def save():
        json.dump(res, open(args.out, "w"), indent=2)

    # ---------- A. the 7 leakage-free RME molecules ----------
    rme = []
    for name in sorted(n for n in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, n))):
        g = json.load(open(os.path.join(DATA, name, "gold.json")))
        seq = norm_seq(g["sequence"])
        gold = {(int(i), int(j)) for i, j in map(tuple, g["pairs"]) if abs(int(j) - int(i)) >= MIN_SEP}
        cm, tier = contactmap(seq)
        r = analyse(name, seq, gold, cm, extra={"tier": tier, "set": "RME", "kind": g.get("reactivity_kind"),
                                                "leakage_free": bool(g.get("leakage_free"))})
        print("[RME] %-10s L=%4d gold=%3d  pred_canon=%.3f gold_canon=%.3f  F1 %.4f -> mask %.4f  helix %.4f  both %.4f"
              % (name, len(seq), len(gold), r["pred_composition"]["frac_canonical"],
                 r["gold_composition"]["frac_canonical"], r["scores"]["baseline"]["f1"],
                 r["scores"]["canon_mask"]["f1"], r["scores"]["helix_filter"]["f1"],
                 r["scores"]["canon_mask+helix"]["f1"]), flush=True)
        rme.append(r)
        res["rme_per_molecule"] = rme
        res["rme_aggregate"] = aggregate(rme)
        # the headline set is the 7 leakage-free molecules; the 16S dir is the LFO extra
        res["rme7_leakagefree_aggregate"] = aggregate([x for x in rme if x.get("leakage_free")])
        save()

    # ---------- B. ~50 from the cluster-disjoint TEST split ----------
    from datasets import load_dataset
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    split = json.load(open(SPLIT))
    te = set(split["test_ids"])
    test_rows = [r for r in rows if r["id"] in te and len(r["sequence"]) <= args.max_len]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(test_rows)
    picked = test_rows[:args.n_test]
    print("[split] test pool (L<=%d) = %d ; sampled %d" % (args.max_len, len(test_rows), len(picked)), flush=True)

    ts = []
    for k, r in enumerate(picked):
        seq = norm_seq(r["sequence"])
        gold = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= MIN_SEP}
        if not gold:
            continue
        cm, tier = contactmap(seq)
        rec = analyse(r["id"], seq, gold, cm,
                      extra={"tier": tier, "set": "test_split", "family": r["family"], "dataset": r["dataset"]})
        ts.append(rec)
        print("[TEST %2d/%d] %-28s L=%4d fam=%-14s pred_canon=%.3f  F1 %.4f -> mask %.4f  helix %.4f  both %.4f"
              % (k + 1, len(picked), r["id"][:28], len(seq), str(r["family"])[:14],
                 rec["pred_composition"]["frac_canonical"], rec["scores"]["baseline"]["f1"],
                 rec["scores"]["canon_mask"]["f1"], rec["scores"]["helix_filter"]["f1"],
                 rec["scores"]["canon_mask+helix"]["f1"]), flush=True)
        res["test_split_per_molecule"] = ts
        res["test_split_aggregate"] = aggregate(ts)
        res["test_split_family_counts"] = {f: sum(1 for x in ts if x.get("family") == f)
                                           for f in sorted({x.get("family") for x in ts})}
        save()

    # ---------- C. nucleotide identity readout from frozen embeddings ----------
    probe_rows = [r for r in test_rows if 60 <= len(r["sequence"]) <= 400][:120]
    try:
        res["nt_identity_probe"] = nt_identity_probe(provs["orig"].embed, probe_rows)
        print("[nt-probe] test acc = %.4f (majority %.4f, chance 0.25)"
              % (res["nt_identity_probe"]["test_accuracy"],
                 res["nt_identity_probe"]["majority_baseline"]), flush=True)
    except Exception as e:
        res["nt_identity_probe"] = {"error": "%s: %s" % (type(e).__name__, e)}
        print("[nt-probe] FAILED:", e, flush=True)
    save()
    print("\n[saved] %s" % args.out)


if __name__ == "__main__":
    main()
