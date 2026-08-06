#!/usr/bin/env python
"""
decontamination.py — quantify train/test contamination of the RiNALMo SS checkpoint on
our ArchiveII+RNAStralign benchmark, and run the difficulty-controlled decontamination test.

The `rinalmo-giga-ss` SS head was fine-tuned on bpRNA-1m, which draws from the same source
DBs (CRW, tRNAdb, SRP/RNaseP DBs, Rfam, PDB) as ArchiveII/RNAStralign with NO dedup. We
screen every sequence in our seed-1016 20% sample against bpRNA-1m and ask whether RiNALMo's
lead survives once we restrict to provably-unseen sequences.

Screen (per benchmark sequence):
  * exact     : normalised sequence is byte-identical to some bpRNA-1m sequence
  * near      : exact OR >=80% of its 15-mers occur somewhere in the bpRNA-1m 15-mer universe
                (2-bit encoded; windows spanning non-ACGU are skipped)

Three reports (consolidates the original scratchpad decontam.py + decontam2.py, one screen):
  1. per-family contamination rates (exact% / near%)
  2. micro-F1 on ALL / exact-clean / near-clean subsets, per engine
  3. per-family micro-F1 on the NEAR-CLEAN (provably-unseen) members only  <-- the real control

The naive subset re-score (report 2) is CONFOUNDED with difficulty (the ~100%-contaminated
families are the hard long ones); report 3 is the honest test. Saves results_decontamination.json.

Run from rna-benchmarking/ with the project venv:
  ./.venv/bin/python decontamination.py
"""
from __future__ import annotations
import os, sys, json
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)  # engine perseq files are referenced by basename
import benchmark_real as B
from datasets import load_dataset

K = 15
M2 = {"A": 0, "C": 1, "G": 2, "U": 3}
KMER_THRESH = 0.80
FRAC, SEED = 0.20, 1016

# engine perseq files + which decoder column to score
ENG = [
    ("RiNALMo-tuned",   "results_rinalmo_tuned.perseq.jsonl", "greedy"),
    ("EternaFold-g2",   "results_eternafold_g2.perseq.jsonl", "valid"),
    ("RNAstructure",    "results_rnastructure.perseq.jsonl",  "valid"),
    ("RiNALMo-shipped", "results_product.perseq.jsonl",       "greedy"),
]


def norm(s):
    return s.replace("T", "U").replace("t", "u").upper().replace("-", "").replace(" ", "")


def kmers(s):
    """2-bit encoded K-mers; windows containing non-ACGU reset the rolling code."""
    out = []; v = 0; valid = 0
    for ch in s:
        b = M2.get(ch, -1)
        if b < 0:
            valid = 0; v = 0; continue
        v = ((v << 2) | b) & ((1 << (2 * K)) - 1); valid += 1
        if valid >= K:
            out.append(v)
    return out


def micro_f1(triples):
    tp = sum(t[0] for t in triples); fp = sum(t[1] for t in triples); fn = sum(t[2] for t in triples)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def load_eng(fn, dec, flag):
    d = {}
    for ln in open(fn):
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("id") in flag and r.get("ok", True):
            m = r.get(dec)
            if m:
                d[r["id"]] = (m["tp"], m["fp"], m["fn"])
    return d


def main():
    out = {"config": {"k": K, "kmer_thresh": KMER_THRESH, "frac": FRAC, "seed": SEED,
                      "bprna": "multimolecule/bprna:train", "engines": {n: [fn, dec] for n, fn, dec in ENG}}}

    print("[load] bpRNA-1m (RiNALMo SS fine-tuning set)...", flush=True)
    bp = load_dataset("multimolecule/bprna")["train"]
    exact = set(); kuniv = set()
    for ex in bp:
        s = norm(ex["sequence"]); exact.add(s)
        for km in kmers(s):
            kuniv.add(km)
    print(f"[bpRNA] {len(bp)} seqs | {len(exact)} unique norm seqs | {len(kuniv)} unique {K}-mers", flush=True)
    out["config"]["bprna_n_seqs"] = len(bp)
    out["config"]["bprna_unique_seqs"] = len(exact)
    out["config"]["bprna_unique_kmers"] = len(kuniv)

    # rebuild the exact seed-1016 stratified sample (same strat key as the benchmark)
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    sample = B.stratified_sample(rows, FRAC, SEED, strat_key=lambda r: (r["dataset"], r["family"]))

    flag = {}
    for r in sample:
        s = norm(r["sequence"]); ks = kmers(s)
        ex_hit = s in exact
        cont = (sum(1 for km in ks if km in kuniv) / len(ks)) if ks else 0.0
        flag[r["id"]] = {"exact": ex_hit, "near": ex_hit or cont >= KMER_THRESH,
                         "cont": cont, "family": r["family"], "tier": B.tier_of(len(r["sequence"]))}

    # --- Report 1: per-family contamination rates ---
    fam = defaultdict(lambda: [0, 0, 0])  # n, exact, near
    for v in flag.values():
        f = fam[v["family"]]; f[0] += 1; f[1] += v["exact"]; f[2] += v["near"]
    print("\n=== contamination by family ===")
    print(f"{'family':15s} {'n':>5s} {'exact%':>7s} {'near%':>7s}")
    fam_rows = []
    for f in sorted(fam, key=lambda x: -fam[x][0]):
        n, e, nr = fam[f]
        print(f"{f:15s} {n:5d} {100*e/n:7.1f} {100*nr/n:7.1f}")
        fam_rows.append({"family": f, "n": n, "exact_pct": round(100*e/n, 1), "near_pct": round(100*nr/n, 1)})
    tot = [sum(x) for x in zip(*fam.values())]
    print(f"{'OVERALL':15s} {tot[0]:5d} {100*tot[1]/tot[0]:7.1f} {100*tot[2]/tot[0]:7.1f}")
    out["contamination_by_family"] = fam_rows
    out["contamination_overall"] = {"n": tot[0], "exact_pct": round(100*tot[1]/tot[0], 1),
                                    "near_pct": round(100*tot[2]/tot[0], 1)}

    # --- Report 2: micro-F1 on ALL / exact-clean / near-clean (NOTE: confounded with difficulty) ---
    subsets = {"ALL": lambda v: True, "exact-clean": lambda v: not v["exact"],
               "near-clean": lambda v: not v["near"]}
    counts = {k: sum(1 for v in flag.values() if fn(v)) for k, fn in subsets.items()}
    eng_data = {name: load_eng(fn, dec, flag) for name, fn, dec in ENG}
    print("\n=== micro-F1 on ALL / exact-clean / near-clean (subset re-score is difficulty-confounded) ===")
    print(f"{'engine':16s} " + "".join(f"{k:>13s}" for k in subsets))
    print(f"{'(n seqs)':16s} " + "".join(f"{counts[k]:13d}" for k in subsets))
    subset_rows = {}
    for name, fn, dec in ENG:
        d = eng_data[name]; cells = {}
        for k, sel in subsets.items():
            cells[k] = round(micro_f1([d[i] for i in d if sel(flag[i])]), 3)
        print(f"{name:16s} " + "".join(f"{cells[k]:13.3f}" for k in subsets))
        subset_rows[name] = cells
    out["subset_counts"] = counts
    out["micro_f1_by_subset"] = subset_rows

    # --- Report 3: per-family micro-F1 on NEAR-CLEAN (provably-unseen) members ONLY (the control) ---
    byfam = defaultdict(list)
    for i, v in flag.items():
        byfam[v["family"]].append(i)
    print("\n=== PER-FAMILY micro-F1 on NEAR-CLEAN (provably-unseen) members only ===")
    print(f"{'family':15s} {'n_clean':>7s} {'RiNALMo':>8s} {'Eterna':>7s} {'RNAstr':>7s}  winner")
    control = []
    Er, Ee, Es = eng_data["RiNALMo-tuned"], eng_data["EternaFold-g2"], eng_data["RNAstructure"]
    for f in sorted(byfam, key=lambda x: -len(byfam[x])):
        clean = [i for i in byfam[f] if not flag[i]["near"]]
        if len(clean) < 5:
            print(f"{f:15s} {len(clean):7d}   -- too few clean seqs to assess --")
            control.append({"family": f, "n_clean": len(clean), "assessed": False})
            continue
        r = micro_f1([Er[i] for i in clean if i in Er])
        e = micro_f1([Ee[i] for i in clean if i in Ee])
        s = micro_f1([Es[i] for i in clean if i in Es])
        w = max([("RiNALMo", r), ("EternaFold", e), ("RNAstruct", s)], key=lambda x: x[1])[0]
        print(f"{f:15s} {len(clean):7d} {r:8.3f} {e:7.3f} {s:7.3f}  {w}")
        control.append({"family": f, "n_clean": len(clean), "assessed": True,
                        "rinalmo": round(r, 3), "eternafold": round(e, 3), "rnastructure": round(s, 3),
                        "winner": w})
    out["per_family_near_clean"] = control

    with open(os.path.join(HERE, "results_decontamination.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n[saved] results_decontamination.json")

    # Per-id contamination flags, so downstream harnesses (e.g. the window sweep) can
    # filter to provably-unseen members without re-running the 102k-seq bpRNA-1m screen.
    flags = {i: {"near": bool(v["near"]), "exact": bool(v["exact"]),
                 "family": v["family"], "tier": v["tier"]} for i, v in flag.items()}
    with open(os.path.join(HERE, "results_decontamination_flags.json"), "w") as fh:
        json.dump(flags, fh)
    print("[saved] results_decontamination_flags.json ({0} ids)".format(len(flags)))


if __name__ == "__main__":
    main()
