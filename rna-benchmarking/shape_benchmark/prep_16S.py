#!/usr/bin/env python3
"""Stage-0 data prep: build all input files for the ONE fully-matched SHAPE RNA we have on disk,
E. coli 16S rRNA (1542 nt).

GOLD (sequence + comparative structure): multimolecule/archiveii `16S_rRNA-E.coli` (1542 nt).
SHAPE reactivities:  tools/physics/BPPalign/RNAstructure/examples/16S.shape  (1542 positions).
Verified upstream: the archiveii gold sequence is byte-for-byte identical to the molecule the
16S.shape reactivities were measured on (examples/ec16s.seq) -> reactivities align to gold positions.

Emits into shape_benchmark/data/16S/:
  16S.fasta  (sequence; our model + RNAstructure Fold)
  16S.seq    (RNAstructure .seq)
  16S.shape  (Fold -sh restraint: pos<TAB>reactivity, -999 = no-data)
  16S.map    (UltraFold input: pos reactivity stderr nt, negative = no-data)
  gold.json  ({length, sequence, pairs:[[i,j]...] 0-indexed i<j, span_hist, n_shape_data})
"""
import json
import os

from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
SHAPE_SRC = os.path.join(REPO, "tools/physics/BPPalign/RNAstructure/examples/16S.shape")
OUT = os.path.join(HERE, "data", "16S")
os.makedirs(OUT, exist_ok=True)

OPEN = {"(": ")", "[": "]", "{": "}", "<": ">"}
CLOSE = {v: k for k, v in OPEN.items()}


def db_to_pairs(db):
    """Dot-bracket (incl. pseudoknot brackets []{}<>) -> set of 0-indexed pairs i<j."""
    stacks = {k: [] for k in OPEN}
    pairs = set()
    for i, c in enumerate(db):
        if c in OPEN:
            stacks[c].append(i)
        elif c in CLOSE:
            o = CLOSE[c]
            if stacks[o]:
                j = stacks[o].pop()
                pairs.add((j, i))
    return pairs


def read_shape(path):
    react = {}
    with open(path) as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 2:
                react[int(p[0])] = float(p[1])
    n = max(react)
    return [react.get(i + 1, -999.0) for i in range(n)]


def span_hist(pairs):
    h = {"<200": 0, "200-1000": 0, ">1000": 0}
    for i, j in pairs:
        d = j - i
        h["<200" if d < 200 else ("200-1000" if d <= 1000 else ">1000")] += 1
    return h


def main():
    ds = load_dataset("multimolecule/archiveii")
    sp = "test" if "test" in ds else list(ds.keys())[0]
    ex = next(e for e in ds[sp] if e["id"] == "16S_rRNA-E.coli")
    seq = ex["sequence"].upper().replace("T", "U")
    pairs_all = db_to_pairs(ex["secondary_structure"])
    react = read_shape(SHAPE_SRC)
    L = len(seq)

    print(f"[16S] sequence length = {L}")
    print(f"[16S] shape length    = {len(react)}  (real data at {sum(1 for r in react if r != -999)} positions)")
    assert L == len(react), f"length mismatch seq {L} vs shape {len(react)}"
    n_pk = sum(1 for c in ex["secondary_structure"] if c in "[]{}<>")
    print(f"[16S] gold pairs (all) = {len(pairs_all)}   (pseudoknot bracket chars in gold: {n_pk})")

    pairs = {(i, j) for (i, j) in pairs_all if j - i >= 4}   # MIN_SEP=4 (matches our decoder)
    print(f"[16S] gold pairs (min_sep>=4) = {len(pairs)}")
    print(f"[16S] span histogram = {span_hist(pairs)}")

    with open(os.path.join(OUT, "16S.fasta"), "w") as w:
        w.write(f">16S_ecoli\n{seq}\n")
    with open(os.path.join(OUT, "16S.seq"), "w") as w:
        w.write(";\n16S_ecoli\n" + seq + "1\n")
    with open(os.path.join(OUT, "16S.shape"), "w") as w:
        for i, r in enumerate(react):
            w.write(f"{i+1}\t{r}\n")
    with open(os.path.join(OUT, "16S.map"), "w") as w:
        for i, r in enumerate(react):
            w.write(f"{i+1}\t{r:.6f}\t0.000000\t{seq[i]}\n")
    json.dump({"id": "16S_rRNA-E.coli", "length": L, "sequence": seq,
               "pairs": sorted([list(p) for p in pairs]), "span_hist": span_hist(pairs),
               "n_gold_pairs": len(pairs), "n_shape_data": sum(1 for r in react if r != -999)},
              open(os.path.join(OUT, "gold.json"), "w"))
    print(f"[16S] wrote inputs to {OUT}")
    for f in ["16S.fasta", "16S.seq", "16S.shape", "16S.map", "gold.json"]:
        print("   ", f, os.path.getsize(os.path.join(OUT, f)), "bytes")


if __name__ == "__main__":
    main()
