#!/usr/bin/env python3
"""Recover REAL Rfam family + clan labels for (a) our bpRNA_RFAM training corpus and
(b) the bpRNA-new candidate OOD test set, by matching against multimolecule/rfam (20M rows,
which carries family AND clan). Then measure family/clan overlap = true cross-family novelty."""
import json, os, sys, time
from collections import Counter, defaultdict
import pyarrow.parquet as pq
import pyarrow.compute as pc
from huggingface_hub import hf_hub_download
sys.path.insert(0, "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking")
import compare_backbones as C
from datasets import load_dataset

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
t0 = time.time()

bprna = json.load(open(os.path.join(HERE, "bprna_rfam_clean.json")))
train_q = {}          # normalized seq -> list of our ids
for b in bprna:
    train_q.setdefault(C._norm(b["sequence"]), []).append(("TRAIN", b["id"]))

ds = load_dataset("multimolecule/bprna-new")["test"]
new_recs = [{"id": e["id"], "seq": C._norm(e["sequence"])} for e in ds]
for r in new_recs:
    train_q.setdefault(r["seq"], []).append(("NEW", r["id"]))
# also the ArchiveII/RNAStrAlign train pool, so we can check clan overlap for the whole thing
arch = {}
for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
    d = load_dataset(dn); sp = "test" if "test" in d else list(d.keys())[0]
    for e in d[sp]: arch[e["id"]] = C._norm(e["sequence"])
split = json.load(open(os.path.join(HERE, "split_clusterdisjoint_thr0.2.json")))
for i in split["train_ids"]:
    s = arch.get(i)
    if s: train_q.setdefault(s, []).append(("ARCH", i))

# prefix index too: many bpRNA seqs are sub/superstrings of the Rfam region
print(f"[q] {len(train_q)} distinct query sequences ({time.time()-t0:.0f}s)", flush=True)

p = hf_hub_download("multimolecule/rfam", "data.parquet", repo_type="dataset")
pf = pq.ParquetFile(p)
hits = defaultdict(list)     # our (tag,id) -> set of (family, clan)
nrows = 0
for gi in range(pf.metadata.num_row_groups):
    tb = pf.read_row_group(gi, columns=["sequence", "family", "clan"])
    seqs = pc.replace_substring(pc.utf8_upper(tb.column("sequence")), "T", "U").to_pylist()
    fams = tb.column("family").to_pylist(); clans = tb.column("clan").to_pylist()
    for s, f, cl in zip(seqs, fams, clans):
        v = train_q.get(s)
        if v:
            for tag_id in v: hits[tag_id].append((f, cl))
    nrows += len(seqs)
    print(f"  rg {gi+1}/{pf.metadata.num_row_groups} rows={nrows} hits={len(hits)} ({(time.time()-t0)/60:.1f}m)", flush=True)

res = {}
for tag in ("TRAIN", "NEW", "ARCH"):
    sub = {k[1]: v for k, v in hits.items() if k[0] == tag}
    fams = Counter(f for v in sub.values() for f, _ in set(v))
    clans = Counter(cl for v in sub.values() for _, cl in set(v) if cl)
    res[tag] = {"n_labeled": len(sub), "n_families": len(fams), "n_clans": len(clans),
                "top_families": fams.most_common(20)}
    print(f"[{tag}] labeled {len(sub)}  families {len(fams)}  clans {len(clans)}")

fam_train = {f for k, v in hits.items() if k[0] in ("TRAIN", "ARCH") for f, _ in v}
clan_train = {cl for k, v in hits.items() if k[0] in ("TRAIN", "ARCH") for _, cl in v if cl}
fam_new = {f for k, v in hits.items() if k[0] == "NEW" for f, _ in v}
clan_new = {cl for k, v in hits.items() if k[0] == "NEW" for _, cl in v if cl}
res["overlap"] = {
    "train_families": len(fam_train), "new_families": len(fam_new),
    "family_intersection": sorted(fam_train & fam_new),
    "n_family_intersection": len(fam_train & fam_new),
    "train_clans": len(clan_train), "new_clans": len(clan_new),
    "clan_intersection": sorted(clan_train & clan_new),
    "n_clan_intersection": len(clan_train & clan_new),
}
print(json.dumps(res["overlap"], indent=2)[:3000])
json.dump({"res": res,
           "seq2fam_new": {k[1]: sorted(set(v)) for k, v in hits.items() if k[0] == "NEW"},
           "fam_train": sorted(fam_train), "fam_new": sorted(fam_new)},
          open(os.path.join(HERE, "_audit_rfam_families.json"), "w"), indent=2)

# Stage-0d: persist the PER-SEQUENCE family+clan map for the TRAIN corpora (bpRNA + ArchiveII),
# which the previous run dropped on the floor. build_dev_split.py needs this to carve a
# family/clan-disjoint DEV set for honest checkpoint selection.
seq2fam_train = {k[1]: sorted(set(v)) for k, v in hits.items() if k[0] == "TRAIN"}
seq2fam_arch = {k[1]: sorted(set(v)) for k, v in hits.items() if k[0] == "ARCH"}
json.dump({"seq2fam_train": seq2fam_train, "seq2fam_arch": seq2fam_arch,
           "n_train_labeled": len(seq2fam_train), "n_arch_labeled": len(seq2fam_arch),
           "clan_train_all": sorted(clan_train), "fam_train_all": sorted(fam_train)},
          open(os.path.join(HERE, "_audit_rfam_perseq_train.json"), "w"))
print(f"[persist] seq2fam_train={len(seq2fam_train)} seq2fam_arch={len(seq2fam_arch)} "
      f"-> _audit_rfam_perseq_train.json")
print(f"[done] {(time.time()-t0)/60:.1f}m")
