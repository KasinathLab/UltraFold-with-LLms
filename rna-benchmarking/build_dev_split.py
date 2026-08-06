#!/usr/bin/env python3
"""Stage-0e: build a FAMILY/CLAN-DISJOINT development (VAL) set for honest checkpoint selection.

Why this exists — the second leakage channel. Both trainers picked VAL as a random slice of TRAIN
(`val_rows = shuffle(train_pool)[:val_n]`), so every validation family was also a training family
and "best val F1" selected the checkpoint that memorized families best. Fixing the train/test split
alone does NOT close this: selection itself leaks. This script carves VAL out of whole Rfam CLANS
(a clan groups homologous families, so it is a stricter unit than family) that are held ENTIRELY out
of TRAIN, so checkpoint selection rewards cross-family generalization.

Source of DEV: the bpRNA_RFAM breadth corpus (`bprna_rfam_clean.json`, 1,332 Rfam families) — the only
part of the pool with the family diversity to spare a held-out slice. Held-out clans are chosen so they
are DISJOINT from the clans present in the ArchiveII/RNAStrAlign TRAIN half (otherwise a "held-out"
clan would still be represented in training via ArchiveII).

Requires `_audit_rfam_perseq_train.json` from `_audit_rfam_families.py` (per-sequence family+clan map).
Emits `dev_clanheldout.json` = {val_ids, dev_groups, meta}. The trainer consumes it via
`train_probe.py --dev-ids-file dev_clanheldout.json --select-metric macro`, which removes val_ids from
TRAIN and asserts train_families ∩ val_families == {}.
"""
import argparse, json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def group_key(pairs):
    """A holdout unit per sequence: the clan if the sequence has one, else fam:<family>.
    `pairs` is a list of [family, clan] from the labeler; skip Rfam placeholder rows."""
    keys = set()
    for fam, clan in pairs:
        if clan and clan not in ("", "No such clan", None):
            keys.add(clan)
        elif fam and fam not in ("", "No such family", None):
            keys.add("fam:" + fam)
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=400, help="approx number of VAL sequences to gather")
    ap.add_argument("--min-group", type=int, default=3, help="skip tiny clans (unstable F1 estimate)")
    ap.add_argument("--max-group", type=int, default=60, help="skip huge clans (would swamp VAL)")
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--out", default=os.path.join(HERE, "dev_clanheldout.json"))
    args = ap.parse_args()

    perseq_path = os.path.join(HERE, "_audit_rfam_perseq_train.json")
    if not os.path.exists(perseq_path):
        sys.exit(f"missing {perseq_path} — run _audit_rfam_families.py first (Stage 0d)")
    P = json.load(open(perseq_path))
    seq2fam_train = P["seq2fam_train"]          # bpRNA id -> [[family, clan], ...]
    seq2fam_arch = P.get("seq2fam_arch", {})    # ArchiveII id -> [[family, clan], ...]

    # clans (and fam:units) present in the ArchiveII/RNAStrAlign TRAIN half — forbidden as DEV units,
    # because holding them out of bpRNA would not hold them out of ArchiveII.
    arch_groups = set()
    for _id, pairs in seq2fam_arch.items():
        arch_groups |= group_key(pairs)

    # map each candidate DEV group -> the bpRNA ids in it (a seq can carry >1 label; assign it to the
    # first eligible group deterministically so no id lands in two DEV groups).
    group_members = defaultdict(list)
    id_groups = {}
    for _id, pairs in seq2fam_train.items():
        gks = group_key(pairs) - arch_groups
        id_groups[_id] = gks
    # deterministic group order; assign each id to its lexicographically-first eligible group
    for _id in sorted(id_groups):
        gks = sorted(id_groups[_id])
        if not gks:
            continue
        group_members[gks[0]].append(_id)

    # eligible groups: size within [min_group, max_group], not in ArchiveII
    eligible = {g: sorted(m) for g, m in group_members.items()
                if args.min_group <= len(m) <= args.max_group}
    # pick groups deterministically (sorted by name) until we reach the target VAL size
    chosen, val_ids = [], []
    for g in sorted(eligible):
        if len(val_ids) >= args.target:
            break
        chosen.append(g); val_ids.extend(eligible[g])

    val_ids = sorted(set(val_ids))
    chosen_set = set(chosen)

    # canonical clan-group label per LABELED bpRNA id (= its first eligible group). The trainer
    # attaches this as the row's `family`, so its train∩val disjointness assert is exact at the
    # CLAN level: val ids carry a chosen clan, non-val labeled ids carry a non-chosen clan, and
    # every member of a chosen clan is in val by construction -> the two sets cannot intersect.
    id2group = {}
    for _id, gks in id_groups.items():
        g = sorted(gks)
        id2group[_id] = g[0] if g else "bpRNA_unlabeled"
    json.dump(id2group, open(os.path.join(HERE, "bprna_id2group.json"), "w"))

    # verify no chosen clan leaks into the non-val labeled remainder
    remainder_groups = {id2group[i] for i in id2group if i not in set(val_ids)}
    straddle = chosen_set & remainder_groups
    assert not straddle, f"clan straddle: {sorted(straddle)} appear in both VAL and TRAIN remainder"

    val_fams = set()
    for _id in val_ids:
        for fam, clan in seq2fam_train[_id]:
            if fam and fam != "No such family":
                val_fams.add(fam)

    meta = {"n_val": len(val_ids), "n_groups": len(chosen),
            "target": args.target, "min_group": args.min_group, "max_group": args.max_group,
            "n_eligible_groups": len(eligible), "n_arch_forbidden_groups": len(arch_groups),
            "note": "VAL = whole Rfam clans held ENTIRELY out of TRAIN (clan-disjoint checkpoint "
                    "selection). dev_groups are clan ids (or fam:<family> where no clan exists)."}
    json.dump({"val_ids": val_ids, "dev_groups": chosen, "val_families": sorted(val_fams),
               "meta": meta}, open(args.out, "w"), indent=1)
    print(f"[dev-split] {len(val_ids)} VAL seqs across {len(chosen)} clan-groups "
          f"(eligible {len(eligible)}, forbidden-by-ArchiveII {len(arch_groups)})")
    print(f"[dev-split] example groups: {chosen[:8]}")
    print(f"[dev-split] {len(val_fams)} distinct families in VAL")
    print(f"[saved] {os.path.basename(args.out)}")


if __name__ == "__main__":
    main()
