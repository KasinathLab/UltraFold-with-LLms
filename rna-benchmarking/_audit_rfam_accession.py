#!/usr/bin/env python3
"""Boost bpRNA-new family coverage via ACCESSION-prefix matching against multimolecule/rfam,
and produce the real-label family-share table for the 52,596-sequence training pool."""
import json, os, sys, time, re
from collections import Counter, defaultdict
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import compare_backbones as C
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
t0 = time.time()
NSF = "No such family"

ds = load_dataset("multimolecule/bprna-new")["test"]
new = [{"id": e["id"], "seq": C._norm(e["sequence"])} for e in ds]
# bpRNA-new id = "<ACCESSION>_<idx>"  -> accession is everything before the last underscore
acc_of = {}
for r in new:
    acc_of[r["id"]] = r["id"].rsplit("_", 1)[0]
want_acc = set(acc_of.values())
print(f"[acc] bpRNA-new: {len(new)} seqs, {len(want_acc)} distinct accessions", flush=True)

p = hf_hub_download("multimolecule/rfam", "data.parquet", repo_type="dataset")
pf = pq.ParquetFile(p)
acc2 = defaultdict(set)   # accession -> {(family, clan, start, end, seq)}
regions = defaultdict(list)
for gi in range(pf.metadata.num_row_groups):
    tb = pf.read_row_group(gi, columns=["id", "sequence", "family", "clan"])
    ids = tb.column("id").to_pylist(); seqs = tb.column("sequence").to_pylist()
    fams = tb.column("family").to_pylist(); clans = tb.column("clan").to_pylist()
    for i, s, f, cl in zip(ids, seqs, fams, clans):
        if f == NSF: continue
        a = i.split("/", 1)[0]
        if a in want_acc:
            acc2[a].add((f, cl))
            regions[a].append((i, s.upper().replace("T", "U"), f, cl))
    print(f"  rg {gi+1}/{pf.metadata.num_row_groups} matched_acc={len(acc2)} ({(time.time()-t0)/60:.1f}m)", flush=True)

lab = {}
for r in new:
    a = acc_of[r["id"]]
    if a not in regions: continue
    # prefer a region that contains (or is contained by) this sequence
    best = None
    for rid, s, f, cl in regions[a]:
        if r["seq"] in s or s in r["seq"]:
            best = (f, cl); break
    if best is None and len(acc2[a]) == 1:
        best = list(acc2[a])[0]
    if best: lab[r["id"]] = best
print(f"[acc] labeled {len(lab)}/{len(new)} bpRNA-new sequences")
fam_new = Counter(f for f, _ in lab.values()); clan_new = Counter(c for _, c in lab.values() if c)

# --------------------------------------------------------- training-pool real-label table
prev = json.load(open(os.path.join(HERE, "_audit_rfam_families.json")))
fam_train = {f for f in prev["fam_train"] if f != NSF}
print(f"[train] real Rfam families in training pool: {len(fam_train)}")
inter = sorted(fam_train & set(fam_new))
print(f"[overlap] bpRNA-new families that ALSO appear in training: {len(inter)} / {len(fam_new)}")
print("  ", inter[:40])

out = {"bprna_new_labeled": len(lab), "bprna_new_total": len(new),
       "bprna_new_families": len(fam_new), "bprna_new_clans": len(clan_new),
       "bprna_new_top_families": fam_new.most_common(25),
       "train_real_families": len(fam_train),
       "family_overlap": inter, "n_family_overlap": len(inter),
       "n_seqs_in_overlapping_family": sum(fam_new[f] for f in inter),
       "labels": {k: list(v) for k, v in lab.items()}}
json.dump(out, open(os.path.join(HERE, "_audit_rfam_accession.json"), "w"), indent=2)
print(f"[done] {(time.time()-t0)/60:.1f}m")
