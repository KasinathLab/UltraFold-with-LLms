#!/usr/bin/env python3
"""Step-2c: build a CLUSTER-DISJOINT, family-stratified train/test split.

The old split was stratified by FAMILY only, so homologs (often >90% identical) sat on both sides --
the mechanism behind the inflated 0.898. Here entire CLUSTERS (from cluster_ids.py) are assigned to one
side, so no sequence in TEST has a homolog in TRAIN, while family stratification keeps every family
represented on both sides (generalization to NEW MEMBERS of known families; leave-family-out remains the
separate, harder probe for NEW families).

Emits split_clusterdisjoint_thr<T>.json {train_ids, test_ids, meta} and asserts cluster disjointness.
"""
import argparse, json, os, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_real as B
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    args = ap.parse_args()

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"]})
    cl = json.load(open(os.path.join(HERE, f"clusters_thr{args.thr}.json")))
    by_id = {r["id"]: r for r in rows}

    # cluster -> members ; cluster -> dominant family
    members = defaultdict(list)
    for r in rows:
        members[cl[r["id"]]].append(r["id"])
    dom_family = {c: Counter(by_id[i]["family"] for i in m).most_common(1)[0][0] for c, m in members.items()}

    # per family: assign whole clusters to TEST until ~test_frac of that family's sequences are covered
    fam_total = Counter(r["family"] for r in rows)
    fam_test_target = {f: args.test_frac * n for f, n in fam_total.items()}
    fam_test_have = defaultdict(int)
    # deterministic: within a family, take clusters smallest-first so we can hit the target precisely
    clusters_by_fam = defaultdict(list)
    for c, m in members.items():
        clusters_by_fam[dom_family[c]].append((len(m), c))
    train_ids, test_ids = [], []
    for f, lst in clusters_by_fam.items():
        for size, c in sorted(lst):
            if fam_test_have[f] + size <= fam_test_target[f]:
                test_ids.extend(members[c]); fam_test_have[f] += size
            else:
                train_ids.extend(members[c])

    tr_set, te_set = set(train_ids), set(test_ids)
    # HARD ASSERT: no cluster may straddle
    tr_cl = {cl[i] for i in tr_set}; te_cl = {cl[i] for i in te_set}
    straddle = tr_cl & te_cl
    assert not straddle, f"cluster disjointness VIOLATED for {len(straddle)} clusters"
    assert not (tr_set & te_set), "id overlap between train and test"
    print(f"[split thr={args.thr}] train={len(tr_set)}  test={len(te_set)}  (clusters: {len(tr_cl)} train / {len(te_cl)} test, 0 straddling)")

    print(f"\n{'family':18s}{'train':>8s}{'test':>8s}{'test%':>8s}")
    for f, n in fam_total.most_common():
        t = sum(1 for i in tr_set if by_id[i]["family"] == f); e = sum(1 for i in te_set if by_id[i]["family"] == f)
        print(f"{f:18s}{t:8d}{e:8d}{(100*e/max(1,t+e)):7.1f}%")
    tiers_tr = Counter(B.tier_of(len(by_id[i]["sequence"])) for i in tr_set)
    tiers_te = Counter(B.tier_of(len(by_id[i]["sequence"])) for i in te_set)
    print(f"\ntrain tiers: {dict(tiers_tr)}\ntest  tiers: {dict(tiers_te)}")

    out = os.path.join(HERE, f"split_clusterdisjoint_thr{args.thr}.json")
    json.dump({"train_ids": sorted(tr_set), "test_ids": sorted(te_set),
               "meta": {"thr": args.thr, "test_frac": args.test_frac, "seed": args.seed,
                        "n_train": len(tr_set), "n_test": len(te_set),
                        "n_clusters_train": len(tr_cl), "n_clusters_test": len(te_cl),
                        "cluster_file": f"clusters_thr{args.thr}.json"}}, open(out, "w"))
    print(f"\n[saved] {os.path.basename(out)}")


if __name__ == "__main__":
    main()
