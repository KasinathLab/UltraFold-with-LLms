#!/usr/bin/env python3
"""Fold 5 short real RNAs with the DEPLOYED model and dump sequence / pairs / dot-bracket / L×L matrix."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_quick_benchmark as R
from datasets import load_dataset


def pairs_to_dotbracket(pairs, L):
    db = ["."] * L
    placed = []
    for a, b in sorted((min(i, j), max(i, j)) for i, j in pairs):
        if all(not (a < pa < b < pb or pa < a < pb < b) for pa, pb in placed):
            db[a] = "("; db[b] = ")"; placed.append((a, b))
    return "".join(db)


def main():
    device = R.get_device()
    print(f"[device] {device}", flush=True)
    ds = load_dataset("multimolecule/archiveii")
    sp = "test" if "test" in ds else list(ds.keys())[0]
    rows = [(ex["id"], ex.get("family", "NA"), ex["sequence"], ex["secondary_structure"]) for ex in ds[sp]]
    rows = [r for r in rows if "(" in r[3] and len(r[2]) <= 130]     # short -> small matrices, fit free GPU
    by_fam = {}
    for r in rows:
        by_fam.setdefault(r[1], []).append(r)
    for f in by_fam:
        by_fam[f].sort(key=lambda r: len(r[2]))
    # structurally varied: 1 SRP hairpin, 2 different tRNAs (cloverleaf), 2 different 5S (Y-shape)
    want = [("SRP", 1), ("tRNA", 2), ("5S_rRNA", 2)]
    picks, seen = [], set()
    for fam, n in want:
        for r in by_fam.get(fam, [])[: n + 3]:
            if r[2] in seen:
                continue
            picks.append(r); seen.add(r[2])
            if sum(1 for p in picks if p[1] == fam) >= n:
                break
    picks = picks[:5]

    out = []
    for sid, fam, seq, gt in picks:
        seq_u = seq.upper().replace("T", "U")
        L = len(seq_u)
        mat = R.run_dgrna_deployed(seq_u, device, threshold=0.1)          # symmetric L×L 0/1 (int)
        pairs = sorted((i, j) for i in range(L) for j in range(i + 1, L) if mat[i, j] == 1)
        db = pairs_to_dotbracket(pairs, L)
        rec = {"id": sid, "family": fam, "length": L, "sequence": seq_u,
               "dot_bracket": db, "pairs": pairs, "matrix": mat.astype(int).tolist()}
        out.append(rec)
        print("\n" + "=" * 70)
        print(f"[{fam}]  id={sid}  L={L}")
        print("SEQUENCE   :", seq_u)
        print("DOT-BRACKET:", db)
        print("PAIRS      :", pairs)
        print("MATRIX (%d rows of 0/1):" % L)
        for r in mat.astype(int):
            print("".join(map(str, r)))

    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fold_demo_outputs.json")
    json.dump(out, open(dest, "w"))
    print("\n[saved]", dest)


if __name__ == "__main__":
    main()
