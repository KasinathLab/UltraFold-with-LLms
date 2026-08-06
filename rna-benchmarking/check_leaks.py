#!/usr/bin/env python3
"""check_leaks.py — a dedicated leakage auditor for a train/test/val split.

Answers one question rigorously: is there ANY overlap between the splits? It measures overlap at four
increasingly strict levels, for every pair of splits:

  L1  exact ID overlap        — the same record id in two splits
  L2  exact SEQUENCE overlap  — the same nucleotide string in two splits (even under different ids)
  L3  twin-group straddle      — a homolog cluster (cluster_ids.py) split across two piles
  L4  near-duplicate homology  — for EVERY held-out sequence, how much of it appears in TRAIN
                                 (15-mer containment vs the whole train set). This is the strong test:
                                 it re-derives homology from scratch instead of trusting the clustering.

L1/L2/L3 must be 0. L4 is a distribution; "little to no overlap" means it sits low (well under 0.8).
Any held-out sequence whose union-containment >= 0.8 is drilled down to its single nearest train
neighbor so you can see whether it is a real near-duplicate or just scattered short matches.

    ./.venv/bin/python check_leaks.py split_60_30_10_thr0.2.json
    ./.venv/bin/python check_leaks.py split_clusterdisjoint_thr0.2.json   # works on the 80/20 split too
"""
import argparse, json, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
K = 15


def norm(s):
    return s.upper().replace("T", "U").replace(" ", "").strip()


def kmers(s, k=K):
    s = norm(s)
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def pct(x, n):
    return f"{100*x/n:.2f}%" if n else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_file")
    ap.add_argument("--thr", type=float, default=None, help="cluster file threshold (default: from split meta)")
    ap.add_argument("--drill-thresh", type=float, default=0.8,
                    help="union-containment above which we find the exact nearest train neighbor")
    args = ap.parse_args()

    S = json.load(open(args.split_file))
    splits = {"train": set(S["train_ids"]), "test": set(S.get("test_ids", [])),
              "val": set(S.get("val_ids", []))}
    splits = {k: v for k, v in splits.items() if v}
    thr = args.thr if args.thr is not None else S.get("meta", {}).get("thr", 0.2)

    # load sequences for every id in the split
    seq_of = {}
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            seq_of[ex["id"]] = ex["sequence"]
    # bpRNA breadth corpus, if any of the ids come from it
    for extra in ("bprna_rfam_clean.json", "long_rnas_clean.json"):
        _p = os.path.join(HERE, extra)
        if os.path.exists(_p):
            for r in json.load(open(_p)):
                seq_of.setdefault(r["id"], r["sequence"])

    missing = {k: [i for i in v if i not in seq_of] for k, v in splits.items()}
    for k, m in missing.items():
        if m:
            print(f"[warn] {len(m)} ids in '{k}' have no sequence on disk (e.g. {m[:2]}) — excluded from L2/L4", flush=True)

    print("=" * 76)
    print(f"LEAK AUDIT  {os.path.basename(args.split_file)}")
    print("  " + "  ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print("=" * 76)
    names = list(splits)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    verdict = []

    # ---- L1: exact ID overlap ----
    print("\n[L1] EXACT ID OVERLAP  (same record id in two splits — want 0)")
    l1_ok = True
    for a, b in pairs:
        n = len(splits[a] & splits[b])
        print(f"     {a:5s} ∩ {b:5s} = {n}")
        l1_ok &= (n == 0)
    verdict.append(("L1 exact id overlap", l1_ok))

    # ---- L2: exact SEQUENCE overlap ----
    print("\n[L2] EXACT SEQUENCE OVERLAP  (identical nucleotide string across splits — want 0)")
    seqset = {k: defaultdict(list) for k in splits}
    for k, ids in splits.items():
        for i in ids:
            if i in seq_of:
                seqset[k][norm(seq_of[i])].append(i)
    l2_ok = True
    for a, b in pairs:
        shared = set(seqset[a]) & set(seqset[b])
        n = len(shared)
        ex = ""
        if shared:
            s0 = next(iter(shared))
            ex = f"  e.g. {seqset[a][s0][0]} == {seqset[b][s0][0]}"
        print(f"     {a:5s} ∩ {b:5s} = {n} identical sequences{ex}")
        l2_ok &= (n == 0)
    verdict.append(("L2 exact sequence overlap", l2_ok))

    # ---- L3: twin-group (cluster) straddle ----
    clpath = os.path.join(HERE, f"clusters_thr{thr}.json")
    if os.path.exists(clpath):
        cl = json.load(open(clpath))
        print(f"\n[L3] TWIN-GROUP STRADDLE  (a homolog cluster split across piles — want 0)  [clusters_thr{thr}.json]")
        clset = {k: {cl[i] for i in ids if i in cl} for k, ids in splits.items()}
        covered = {k: sum(1 for i in ids if i in cl) for k, ids in splits.items()}
        l3_ok = True
        for a, b in pairs:
            n = len(clset[a] & clset[b])
            print(f"     {a:5s} ∩ {b:5s} = {n} shared clusters")
            l3_ok &= (n == 0)
        uncov = {k: len(splits[k]) - covered[k] for k in splits}
        if any(uncov.values()):
            print(f"     note: ids with no cluster label (excluded from L3): {uncov}  (bpRNA is not in this cluster file)")
        verdict.append(("L3 cluster straddle", l3_ok))
    else:
        print(f"\n[L3] SKIPPED — {os.path.basename(clpath)} not found")

    # ---- L4: near-duplicate homology of held-out vs TRAIN ----
    print(f"\n[L4] NEAR-DUPLICATE HOMOLOGY  (each held-out seq's 15-mer containment in the WHOLE train set)")
    print(f"     building train 15-mer universe ...", flush=True)
    train_univ = set()
    for i in splits["train"]:
        if i in seq_of:
            train_univ |= kmers(seq_of[i])
    print(f"     train universe: {len(train_univ):,} distinct 15-mers", flush=True)

    # inverted index (kmer -> train ids) only for the drill-down of high-containment cases
    def build_index():
        idx = defaultdict(list)
        for i in splits["train"]:
            if i in seq_of:
                for km in kmers(seq_of[i]):
                    idx[km].append(i)
        return idx
    inv = None

    l4_ok = True
    for held in [k for k in ("test", "val") if k in splits]:
        conts = []
        high = []
        for i in splits[held]:
            if i not in seq_of:
                continue
            ks = kmers(seq_of[i])
            if not ks:
                continue
            c = len(ks & train_univ) / len(ks)
            conts.append((c, i))
        conts.sort(reverse=True)
        cs = [c for c, _ in conts]
        n = len(cs)
        buckets = {t: sum(1 for c in cs if c >= t) for t in (0.5, 0.8, 0.9, 1.0)}
        mx = cs[0] if cs else 0.0
        mean = sum(cs) / n if n else 0.0
        p50 = cs[n // 2] if n else 0.0
        p90 = cs[int(n * 0.1)] if n else 0.0   # 90th percentile (list is descending)
        print(f"     {held:5s} vs train (n={n}): max={mx:.3f} p90={p90:.3f} median={p50:.3f} mean={mean:.3f}")
        print(f"           containment >=0.5: {buckets[0.5]} ({pct(buckets[0.5],n)})   "
              f">=0.8: {buckets[0.8]} ({pct(buckets[0.8],n)})   "
              f">=0.9: {buckets[0.9]}   ==1.0: {buckets[1.0]}")
        # drill down: for held-out seqs above the union threshold, find the true nearest train neighbor
        high = [i for c, i in conts if c >= args.drill_thresh]
        if high:
            if inv is None:
                print(f"           [{len(high)} seq >= {args.drill_thresh} union — finding exact nearest train neighbor]", flush=True)
                inv = build_index()
            worst = []
            for i in high:
                ks = kmers(seq_of[i])
                cand = defaultdict(int)
                for km in ks:
                    for tid in inv.get(km, ()):
                        cand[tid] += 1
                best_tid, best_shared = max(cand.items(), key=lambda kv: kv[1]) if cand else (None, 0)
                nn = best_shared / len(ks) if ks else 0.0
                worst.append((nn, i, best_tid))
            worst.sort(reverse=True)
            for nn, i, tid in worst[:5]:
                tag = "NEAR-DUPLICATE" if nn >= args.drill_thresh else "scattered (not a single near-dup)"
                print(f"           {i[:36]:36s} nearest train = {nn:.3f} vs {str(tid)[:24]:24s} -> {tag}")
            # a real leak only if a single train neighbor is >= threshold
            if any(nn >= args.drill_thresh for nn, _, _ in worst):
                l4_ok = False
        else:
            print(f"           no held-out sequence reaches {args.drill_thresh} union containment -> no near-duplicates")
    verdict.append((f"L4 no near-duplicate (>= {args.drill_thresh}) in train", l4_ok))

    # ---- verdict ----
    print("\n" + "=" * 76)
    for name, ok in verdict:
        print(f"     [{'PASS' if ok else 'FAIL'}] {name}")
    hard = [n for n, ok in verdict if not ok]
    if hard:
        print(f"\n  ❌ LEAKAGE DETECTED: {hard}")
        sys.exit(1)
    print(f"\n  ✅ NO LEAKAGE — splits are disjoint at id, sequence, twin-group, and near-duplicate level.")


if __name__ == "__main__":
    main()
