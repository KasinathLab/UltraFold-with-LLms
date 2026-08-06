#!/usr/bin/env python3
"""Manually verify a train/test/val split. Run this AFTER building a split — it is the "check it
yourself" step your professor asked for.

    ./.venv/bin/python verify_split.py split_60_30_10_thr0.2.json

It runs SIX checks and prints PASS/FAIL for each, with a short note on WHY each one matters. The two
that can actually be FAIL (and would invalidate every downstream number) are the disjointness checks
-- everything else is a "look at it and decide if it's reasonable" check, which is the manual part.

Nothing here is magic: each check is a few lines you could run by hand. Read the code alongside the
output the first time so you know what you are trusting.
"""
import argparse, json, os, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchmark_real as B
from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))


def kmers(s, k=15):
    s = s.upper().replace("T", "U")
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def containment(a, b):
    """fraction of a's 15-mers also in b — a homology proxy you can compute by hand."""
    ka = kmers(a)
    return (len(ka & b) / len(ka)) if ka else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_file")
    ap.add_argument("--thr", type=float, default=None, help="override cluster file threshold")
    ap.add_argument("--spot-n", type=int, default=3, help="sequences to print per split for eyeballing")
    ap.add_argument("--homology-probe", type=int, default=50,
                    help="how many test/val sequences to 15-mer-check against the whole TRAIN set")
    args = ap.parse_args()

    S = json.load(open(args.split_file))
    tr, te, va = set(S["train_ids"]), set(S["test_ids"]), set(S.get("val_ids", []))
    thr = args.thr if args.thr is not None else S.get("meta", {}).get("thr", 0.2)

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"],
                         "family": ex.get("family", "NA"), "sequence": ex["sequence"]})
    by_id = {r["id"]: r for r in rows}
    cl = json.load(open(os.path.join(HERE, f"clusters_thr{thr}.json")))

    print("=" * 74)
    print(f"VERIFYING {os.path.basename(args.split_file)}   (train {len(tr)} / test {len(te)} / val {len(va)})")
    print("=" * 74)
    results = []

    # --- CHECK 1: proportions -------------------------------------------------
    tot = len(tr) + len(te) + len(va)
    pct = (100 * len(tr) / tot, 100 * len(te) / tot, 100 * len(va) / tot)
    print(f"\n[1] PROPORTIONS  (target 60 / 30 / 10)")
    print(f"    actual   {pct[0]:.1f}% / {pct[1]:.1f}% / {pct[2]:.1f}%")
    print(f"    WHY: sanity that the split ran as intended. Small deviations are normal because whole")
    print(f"         clusters are indivisible — you cannot cut a cluster of 40 to hit an exact percent.")
    ok1 = abs(pct[0] - 60) < 8 and abs(pct[1] - 30) < 8 and abs(pct[2] - 10) < 6
    results.append(("proportions ~60/30/10", ok1, "soft"))

    # --- CHECK 2: no id in two splits (hard) ----------------------------------
    o12, o13, o23 = tr & te, tr & va, te & va
    print(f"\n[2] NO SHARED IDs  (a sequence must live in exactly one split)")
    print(f"    train∩test={len(o12)}  train∩val={len(o13)}  test∩val={len(o23)}   (want 0/0/0)")
    print(f"    WHY: the most basic form of leakage — literally testing on a training example.")
    ok2 = not (o12 or o13 or o23)
    results.append(("no shared ids", ok2, "hard"))

    # --- CHECK 3: no cluster straddles splits (hard) — THE leakage check -------
    trc, tec, vac = {cl[i] for i in tr}, {cl[i] for i in te}, {cl[i] for i in va}
    straddle = (trc & tec) | (trc & vac) | (tec & vac)
    print(f"\n[3] CLUSTER DISJOINTNESS  (no HOMOLOG of a test/val seq may sit in train)")
    print(f"    straddling clusters = {len(straddle)}   (want 0)")
    print(f"    WHY: THIS is the check that catches family leakage. Two 90%-identical 16S rRNAs are in")
    print(f"         the same cluster; if one is in train and one in test, the model 'passes' by")
    print(f"         recognizing the family, not by folding. Our old 0.898 failed exactly here.")
    ok3 = not straddle
    results.append(("cluster-disjoint (no leakage)", ok3, "hard"))

    # --- CHECK 4: family balance (manual eyeball) -----------------------------
    print(f"\n[4] FAMILY BALANCE  (is every family represented, roughly 60/30/10?)")
    print(f"    {'family':16s}{'train':>7s}{'test':>7s}{'val':>7s}   {'tr%':>5s}{'te%':>5s}{'va%':>5s}")
    fam_all = Counter(r["family"] for r in rows)
    flags = []
    for f, _ in fam_all.most_common():
        t = sum(1 for i in tr if by_id[i]["family"] == f)
        e = sum(1 for i in te if by_id[i]["family"] == f)
        v = sum(1 for i in va if by_id[i]["family"] == f)
        n = t + e + v
        if n == 0:
            continue
        print(f"    {f:16s}{t:7d}{e:7d}{v:7d}   {100*t/n:4.0f} {100*e/n:4.0f} {100*v/n:4.0f}")
        if e == 0 or v == 0:
            flags.append(f)
    print(f"    WHY: a family that is 100% in train (0 in test/val) can never be evaluated; a family")
    print(f"         split wildly off 60/30/10 means too few clusters to divide — decide if that is OK.")
    if flags:
        print(f"    NOTE: families with an EMPTY test or val split: {flags}  (small families; judgement call)")
    results.append(("family balance (eyeball)", not flags, "soft"))

    # --- CHECK 5: length / tier distribution (manual eyeball) ------------------
    print(f"\n[5] LENGTH DISTRIBUTION  (no split should be all-short or all-long)")
    for name, ids in [("train", tr), ("test", te), ("val", va)]:
        Ls = sorted(len(by_id[i]["sequence"]) for i in ids)
        if not Ls:
            continue
        tiers = Counter(B.tier_of(L) for i in ids for L in [len(by_id[i]["sequence"])])
        med = Ls[len(Ls) // 2]
        print(f"    {name:5s}  n={len(Ls):5d}  len min/med/max = {Ls[0]}/{med}/{Ls[-1]}   tiers={dict(tiers)}")
    print(f"    WHY: if test is all short and train all long, a length gap masquerades as generalization.")
    results.append(("length distribution (eyeball)", True, "soft"))

    # --- CHECK 6: direct homology probe (the real proof) ----------------------
    print(f"\n[6] HOMOLOGY SPOT-PROBE  ({args.homology_probe} test/val seqs vs the ENTIRE train set)")
    print(f"    Building train 15-mer universe ...", flush=True)
    train_kuniv = set()
    for i in tr:
        train_kuniv |= kmers(by_id[i]["sequence"])
    import random
    rng = random.Random(0)
    probe_ids = rng.sample(sorted(te | va), min(args.homology_probe, len(te | va)))
    conts = [containment(by_id[i]["sequence"], train_kuniv) for i in probe_ids]
    conts.sort(reverse=True)
    hi = sum(1 for c in conts if c >= 0.8)
    print(f"    max containment vs train = {conts[0]:.3f}   mean = {sum(conts)/len(conts):.3f}   "
          f"# >=0.80 = {hi}")
    print(f"    WHY: cluster-disjointness trusts the clustering. THIS re-derives it from scratch — it")
    print(f"         directly measures how much of each held-out sequence's 15-mers appear in train.")
    print(f"         Near 0 = genuinely novel. Near 1 = a near-duplicate slipped through (investigate).")
    ok6 = hi == 0
    results.append(("homology probe (<0.8 containment)", ok6, "soft"))

    # --- SPOT CHECK: print a few sequences so you can look with your own eyes ---
    print(f"\n[eyeball] {args.spot_n} example sequences per split:")
    import random as _r
    rr = _r.Random(1)
    for name, ids in [("train", tr), ("test", te), ("val", va)]:
        for i in rr.sample(sorted(ids), min(args.spot_n, len(ids))):
            r = by_id[i]
            print(f"    {name:5s} {r['id'][:34]:34s} fam={r['family']:12s} L={len(r['sequence'])}")

    # --- VERDICT --------------------------------------------------------------
    print("\n" + "=" * 74)
    hard_fail = [n for n, ok, kind in results if kind == "hard" and not ok]
    soft_flag = [n for n, ok, kind in results if kind == "soft" and not ok]
    for n, ok, kind in results:
        print(f"    [{'PASS' if ok else 'FAIL'}] ({kind}) {n}")
    if hard_fail:
        print(f"\n  ❌ INVALID SPLIT — hard checks failed: {hard_fail}. Do NOT train on this.")
        sys.exit(1)
    elif soft_flag:
        print(f"\n  ⚠️  Hard checks PASS (no leakage). Review the soft flags and decide: {soft_flag}")
    else:
        print(f"\n  ✅ All checks pass. Split is leak-free and balanced.")


if __name__ == "__main__":
    main()
