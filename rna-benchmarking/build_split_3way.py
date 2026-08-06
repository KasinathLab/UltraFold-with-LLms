#!/usr/bin/env python3
"""60 / 30 / 10  train / test / validation split — done the LEAK-FREE way.

Your professor's instruction is about PROPORTIONS (60/30/10). This project's hard-won lesson is
about ASSIGNMENT: if you split RANDOMLY, homologous sequences (>90% identical rRNAs, tRNAs, ...)
land in different splits, the model recognizes the family instead of folding, and your validation
number is inflated. That is exactly how our old 0.898 happened.

So this script keeps the 60/30/10 proportions but assigns WHOLE CLUSTERS (groups of near-identical
sequences, from cluster_ids.py) to a single split. No sequence in TEST or VAL has a homolog in TRAIN.
Within that constraint it stratifies by family, so every family is ~60/30/10 (generalization to NEW
MEMBERS of known families). Run verify_split.py afterwards to check it yourself.

Emits split_60_30_10_thr<T>.json = {train_ids, test_ids, val_ids, meta}.
"""
import argparse, json, os, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_real as B
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
K = 15


def _kmers(s, k=K):
    s = s.upper().replace("T", "U").replace(" ", "").strip()
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def repair_containment(tr, te, va, seq_of, cl, members, thresh=0.8):
    """Jaccard clustering misses ASYMMETRIC homology: a short domain is a substring of its full-length
    parent (containment 1.0) but has low Jaccard, so they land in different clusters. Move any held-out
    cluster that contains a sequence >= `thresh` contained in a train sequence (either direction) into
    train, until no held-out sequence is a near-duplicate of a train sequence. Returns (tr,te,va,moved)."""
    km = {i: _kmers(seq_of[i]) for i in list(tr | te | va) if i in seq_of}
    moved_total = 0
    for _pass in range(6):
        # train 15-mer inverted index
        inv = defaultdict(list)
        for i in tr:
            for x in km.get(i, ()):
                inv[x].append(i)
        train_univ = set(inv)
        move_clusters = set()
        for i in (te | va):
            ks = km.get(i)
            if not ks:
                continue
            if len(ks & train_univ) / len(ks) < thresh:      # cheap prefilter (union bound)
                continue
            # count shared kmers per candidate train id
            shared = defaultdict(int)
            for x in ks:
                for tid in inv.get(x, ()):
                    shared[tid] += 1
            if not shared:
                continue
            best_tid, best_shared = max(shared.items(), key=lambda kv: kv[1])
            kb = km.get(best_tid, set())
            # min-containment = homology in EITHER direction (shorter inside longer)
            mc = best_shared / min(len(ks), len(kb)) if kb else 0.0
            if mc >= thresh:
                move_clusters.add(cl[i])
        if not move_clusters:
            break
        moved = [i for c in move_clusters for i in members[c] if i in (te | va)]
        for i in moved:
            te.discard(i); va.discard(i); tr.add(i)
        moved_total += len(moved)
        print(f"     [repair pass {_pass}] moved {len(moved)} held-out seqs "
              f"({len(move_clusters)} clusters) to train (containment >= {thresh})", flush=True)
    return tr, te, va, moved_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.2, help="clustering threshold (clusters_thr<T>.json)")
    ap.add_argument("--train-frac", type=float, default=0.60)
    ap.add_argument("--test-frac", type=float, default=0.30)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-repair-containment", action="store_true",
                    help="skip the containment repair (which moves domain/substring near-duplicates that "
                         "Jaccard clustering misses into train). ON by default.")
    ap.add_argument("--contain-thresh", type=float, default=0.8)
    ap.add_argument("--extra-long-file", default="long_rnas_clean.json",
                    help="decontaminated long RNAs to fold into the split (from the long-RNA agent). "
                         "Nested + non-flagged only; each is its own cluster (internally non-redundant "
                         "at Jaccard>=0.2). Pass '' to skip.")
    args = ap.parse_args()
    assert abs(args.train_frac + args.test_frac + args.val_frac - 1.0) < 1e-6, "fractions must sum to 1"

    # 1. load the labeled pool (these are the sequences that have clusters)
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"],
                         "family": ex.get("family", "NA"), "sequence": ex["sequence"]})
    cl = json.load(open(os.path.join(HERE, f"clusters_thr{args.thr}.json")))

    # fold in decontaminated LONG RNAs (already leakage-free vs the whole pool and internally
    # non-redundant at Jaccard>=0.2), each as its own fresh cluster so the cluster-disjoint machinery
    # treats them as singletons. Family = id-prefix (CRW/RFAM/tmRNA/rivas/casp) so they stratify too.
    _lf = os.path.join(HERE, args.extra_long_file) if args.extra_long_file else ""
    if _lf and os.path.exists(_lf):
        rep = json.load(open(os.path.join(HERE, "long_rnas_report.json"))) if os.path.exists(
            os.path.join(HERE, "long_rnas_report.json")) else {}
        flagged = set(rep.get("structure_quality", {}).get("low_bp_flagged_ids", []))
        nextc = max(cl.values()) + 1
        n_long = 0
        for r in json.load(open(_lf)):
            if r.get("pseudoknot") or r["id"] in flagged:      # nested + quality-passed only
                continue
            pfx = r["id"].split("_")
            fam = "long_" + (pfx[1] if r["id"].startswith("bpRNA_") and len(pfx) > 1 else r["source"])
            rows.append({"dataset": "long", "id": r["id"], "family": fam, "sequence": r["sequence"]})
            cl[r["id"]] = nextc; nextc += 1; n_long += 1
        print(f"[long] folded in {n_long} nested leakage-free long RNAs from {os.path.basename(_lf)}", flush=True)

    by_id = {r["id"]: r for r in rows}
    print(f"[pool] {len(rows)} sequences, {len(set(cl.values()))} clusters", flush=True)

    # 2. cluster -> members, cluster -> (dominant family, dominant length-tier)
    members = defaultdict(list)
    for r in rows:
        members[cl[r["id"]]].append(r["id"])
    dom_family = {c: Counter(by_id[i]["family"] for i in m).most_common(1)[0][0]
                  for c, m in members.items()}

    def dom_tier(m):
        Ls = sorted(len(by_id[i]["sequence"]) for i in m)
        return B.tier_of(Ls[len(Ls) // 2])          # tier of the cluster's median length

    # 3. Stratify by (family, length-tier), not family alone. A count-only split lets indivisible
    #    giant same-length clusters (16S ~1500nt, 23S ~2900nt) pile into one split and skew the LENGTH
    #    distribution (caught by the MISO distributional check: test was 28.8% xl vs train 18.5%).
    #    Splitting each (family, tier) group 60/30/10 keeps the length distribution aligned across splits.
    groups = defaultdict(list)
    for c, m in members.items():
        groups[(dom_family[c], dom_tier(m))].append((len(m), c))

    train_ids, test_ids, val_ids = [], [], []
    dest = {"train": train_ids, "test": test_ids, "val": val_ids}
    for key, lst in groups.items():
        n = sum(sz for sz, _ in lst)                # sequences in this (family, tier) group
        cap = {"train": args.train_frac * n, "test": args.test_frac * n, "val": args.val_frac * n}
        have = {"train": 0, "test": 0, "val": 0}
        # LARGEST cluster first, each into the split with the most REMAINING room (target - filled).
        # This spreads a family's big indivisible clusters across splits instead of dumping the first
        # giant into train, so the global proportions track 60/30/10 as closely as whole clusters allow.
        # Tie-break train>test>val for determinism.
        order = {"train": 0, "test": 1, "val": 2}
        for size, c in sorted(lst, reverse=True):
            s = max(("train", "test", "val"), key=lambda k: (cap[k] - have[k], -order[k]))
            dest[s].extend(members[c]); have[s] += size

    tr, te, va = set(train_ids), set(test_ids), set(val_ids)

    # 3b. containment repair: move domain/substring near-duplicates (missed by symmetric Jaccard) to train
    moved = 0
    if not args.no_repair_containment:
        seq_of = {r["id"]: r["sequence"] for r in rows}
        print(f"[repair] scanning held-out for containment >= {args.contain_thresh} in train ...", flush=True)
        tr, te, va, moved = repair_containment(tr, te, va, seq_of, cl, members, args.contain_thresh)
        print(f"[repair] total moved to train: {moved}", flush=True)

    # 4. HARD ASSERTS — the split is invalid if either fails
    assert not (tr & te) and not (tr & va) and not (te & va), "id overlap between splits"
    tr_cl, te_cl, va_cl = {cl[i] for i in tr}, {cl[i] for i in te}, {cl[i] for i in va}
    straddle = (tr_cl & te_cl) | (tr_cl & va_cl) | (te_cl & va_cl)
    assert not straddle, f"cluster straddle across splits: {len(straddle)} clusters (LEAKAGE)"

    tot = len(tr) + len(te) + len(va)
    print(f"[split] train={len(tr)} ({100*len(tr)/tot:.1f}%)  test={len(te)} ({100*len(te)/tot:.1f}%)  "
          f"val={len(va)} ({100*len(va)/tot:.1f}%)   0 straddling clusters, 0 id overlap", flush=True)

    out = args.out or os.path.join(HERE, f"split_60_30_10_thr{args.thr}.json")
    json.dump({"train_ids": sorted(tr), "test_ids": sorted(te), "val_ids": sorted(va),
               "meta": {"thr": args.thr, "fracs": [args.train_frac, args.test_frac, args.val_frac],
                        "seed": args.seed, "n_train": len(tr), "n_test": len(te), "n_val": len(va),
                        "cluster_file": f"clusters_thr{args.thr}.json",
                        "containment_repaired": (not args.no_repair_containment),
                        "contain_thresh": args.contain_thresh, "n_moved_by_repair": moved,
                        "method": "cluster-disjoint, family-stratified, containment-repaired"}},
              open(out, "w"))
    print(f"[saved] {os.path.basename(out)}  —  now run:  ./.venv/bin/python verify_split.py {os.path.basename(out)}")


if __name__ == "__main__":
    main()
