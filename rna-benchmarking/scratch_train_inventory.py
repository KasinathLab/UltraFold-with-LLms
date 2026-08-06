#!/usr/bin/env python
"""Reconstruct the decontaminated TRAIN pool exactly as train_probe_tiled.py / train_probe.py
do, and inventory per-family training signal. CPU-only, no model loads."""
import os, sys, json
from collections import defaultdict, Counter
import numpy as np

HERE = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

FRAC, SEED = 0.20, 1016

def split_train_test(rows, frac, seed, strat_key):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    for r in rows:
        buckets[strat_key(r)].append(r)
    test, train = [], []
    for key in sorted(buckets):
        grp = buckets[key]; idx = np.arange(len(grp)); rng.shuffle(idx)
        n = max(1, int(round(len(grp) * frac)))
        test.extend(grp[i] for i in idx[:n])
        train.extend(grp[i] for i in idx[n:])
    return test, train

# ---- load data exactly as the trainers do ----
rows = []
for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
    ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
    short = dn.split("/")[-1]
    for ex in ds[sp]:
        rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                     "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
print(f"[data] total rows={len(rows)}", flush=True)

test, train_pool_all = split_train_test(rows, FRAC, SEED, lambda r: (r["dataset"], r["family"]))
test_ids = {r["id"] for r in test}
print(f"[split] test={len(test)} train_pool_all={len(train_pool_all)}", flush=True)

# test kmer universe for decontam
kuniv = set()
for r in test:
    for km in C._kmers(C._norm(r["sequence"])):
        kuniv.add(km)
print(f"[decontam] test kuniv size={len(kuniv)}", flush=True)

def decontam(pool):
    kept = []
    for r in pool:
        ks = C._kmers(C._norm(r["sequence"]))
        cont = (sum(1 for km in ks if km in kuniv) / len(ks)) if ks else 0.0
        if cont < 0.8:
            kept.append(r)
    return kept

def fam(r): return r["family"]
def tier(r): return B.tier_of(len(r["sequence"]))

# per-family / per-tier helpers on any row list
def by_family(pool):
    c = Counter(fam(r) for r in pool)
    return c

def npairs_stats(r):
    """min_sep-filtered pair count, candidate cells, positive density, pseudoknot pairs."""
    seq = r["sequence"].replace("T","U").replace("t","u").upper()
    L = len(seq)
    all_pairs = B.db_to_pairs(r["ss"])
    pairs = {(i,j) for (i,j) in all_pairs if abs(i-j) >= B.MIN_SEP}
    # pseudoknot: pairs contributed by non-() brackets
    pk = 0
    ss = r["ss"]
    for i,ch in enumerate(ss):
        if ch in "[]{}<>":
            pk += 1
    pk_pairs = pk // 2
    cand = max(1, L*(L-1)//2 - sum(min(B.MIN_SEP-1, L-1-d) for d in range(L)))  # approx; use exact below
    # exact candidate cells with sep>=4 in upper triangle
    cand = 0
    for d in range(B.MIN_SEP, L):
        cand += (L - d)
    dens = len(pairs)/cand if cand>0 else 0.0
    # far pairs (>200)
    far = sum(1 for (i,j) in pairs if abs(i-j) > 200)
    return dict(L=L, npairs=len(pairs), cand=cand, density=dens, far=far, pk_pairs=pk_pairs)

# ============ TILED head (Part D): tiers medium,long,xl; val_n=60 train_n=2860; max_embed=2048 ============
TILED_TIERS = {"medium","long","xl"}
tp = [r for r in train_pool_all if r["id"] not in test_ids and tier(r) in TILED_TIERS]
tp_dec = decontam(tp)
print(f"\n[TILED pool] pre-decontam={len(tp)} post-decontam={len(tp_dec)}", flush=True)
rng = np.random.default_rng(SEED); rng.shuffle(tp_dec)
VAL_N_T, TRAIN_N_T = 60, 2860
val_t = tp_dec[:VAL_N_T]
seen_t = tp_dec[VAL_N_T:VAL_N_T+TRAIN_N_T]
print(f"[TILED] decontam_pool={len(tp_dec)} val={len(val_t)} seen(train slice)={len(seen_t)}", flush=True)

# ============ SHORT head (orig band): tiers short,medium,long,xl; val_n=300 train_n=~3000; max_len=320 ====
SHORT_TIERS = {"short","medium","long","xl"}
sp = [r for r in train_pool_all if r["id"] not in test_ids and tier(r) in SHORT_TIERS]
sp_dec = decontam(sp)
print(f"\n[SHORT pool] pre-decontam={len(sp)} post-decontam={len(sp_dec)}", flush=True)
rngs = np.random.default_rng(SEED); rngs.shuffle(sp_dec)
VAL_N_S, TRAIN_N_S = 300, 3000
val_s = sp_dec[:VAL_N_S]
seen_s = sp_dec[VAL_N_S:VAL_N_S+TRAIN_N_S]
print(f"[SHORT] decontam_pool={len(sp_dec)} val={len(val_s)} seen(train slice, train_n=3000)={len(seen_s)}", flush=True)

HARD = ["group_I_intron","16S_rRNA","tmRNA","SRP","RNaseP"]

def fam_table(title, seen, pool, test_ref_tiers):
    """test_ref_tiers: set of tiers to restrict the test-share denominator to."""
    test_ref = [r for r in test if tier(r) in test_ref_tiers]
    tc = by_family(test_ref)
    sc = by_family(seen)
    pc = by_family(pool)
    print(f"\n===== {title} =====")
    print(f"{'family':<22}{'test':>6}{'test%':>7}{'seen':>7}{'seen%':>7}{'pool':>7}{'pool%':>7}{'flag':>8}")
    tot_test = sum(tc.values()); tot_seen = sum(sc.values()); tot_pool = sum(pc.values())
    allfam = sorted(set(list(tc)+list(sc)+list(pc)), key=lambda f:-tc.get(f,0))
    out = {}
    for f in allfam:
        tsh = tc.get(f,0)/tot_test*100 if tot_test else 0
        ssh = sc.get(f,0)/tot_seen*100 if tot_seen else 0
        psh = pc.get(f,0)/tot_pool*100 if tot_pool else 0
        # under-rep flag: seen share materially below test share
        flag = ""
        if tsh >= 3.0:  # only families that matter in test
            if ssh < 0.6*tsh: flag = "UNDER"
            elif ssh > 1.5*tsh: flag = "over"
        out[f] = dict(test=tc.get(f,0), test_pct=round(tsh,1), seen=sc.get(f,0),
                      seen_pct=round(ssh,1), pool=pc.get(f,0), pool_pct=round(psh,1), flag=flag)
        if tc.get(f,0)>0 or sc.get(f,0)>50:
            print(f"{f:<22}{tc.get(f,0):>6}{tsh:>6.1f}%{sc.get(f,0):>7}{ssh:>6.1f}%{pc.get(f,0):>7}{psh:>6.1f}%{flag:>8}")
    print(f"{'TOTAL':<22}{tot_test:>6}{'':>7}{tot_seen:>7}{'':>7}{tot_pool:>7}")
    return out

tiled_out = fam_table("TILED head (Part D) train signal vs test (medium+long+xl denominators)",
                      seen_t, tp_dec, TILED_TIERS)
short_out = fam_table("SHORT head (orig band) train signal vs test (ALL tiers denominators)",
                      seen_s, sp_dec, SHORT_TIERS)

# ---- MEDIUM-tier-only view (the weak tier) for the tiled head ----
med_test = [r for r in test if tier(r)=="medium"]
med_seen_t = [r for r in seen_t if tier(r)=="medium"]
med_pool_t = [r for r in tp_dec if tier(r)=="medium"]
print("\n===== MEDIUM TIER ONLY (tiled head) =====")
mtc = by_family(med_test); msc = by_family(med_seen_t); mpc = by_family(med_pool_t)
tot=sum(mtc.values()); tots=sum(msc.values()); totp=sum(mpc.values())
print(f"{'family':<22}{'test':>6}{'test%':>7}{'seen':>7}{'seen%':>7}{'pool':>7}")
for f in sorted(mtc, key=lambda x:-mtc[x]):
    print(f"{f:<22}{mtc[f]:>6}{mtc[f]/tot*100:>6.1f}%{msc.get(f,0):>7}{(msc.get(f,0)/tots*100 if tots else 0):>6.1f}%{mpc.get(f,0):>7}")
print(f"{'TOTAL':<22}{tot:>6}{'':>7}{tots:>7}{'':>7}{totp:>7}")

# ---- class balance / positive density + pseudoknot per family (over the TILED seen set) ----
print("\n===== POSITIVE-PAIR DENSITY + STRUCTURE (tiled seen set, per family) =====")
fam_rows = defaultdict(list)
for r in seen_t:
    fam_rows[fam(r)].append(r)
print(f"{'family':<22}{'n':>5}{'meanL':>7}{'meanPairs':>10}{'density':>10}{'far>200/seq':>12}{'pk_pairs/seq':>13}")
dens_summary = {}
for f in sorted(fam_rows, key=lambda x:-len(fam_rows[x])):
    st = [npairs_stats(r) for r in fam_rows[f]]
    n=len(st)
    mL=np.mean([s["L"] for s in st]); mp=np.mean([s["npairs"] for s in st])
    md=np.mean([s["density"] for s in st]); mfar=np.mean([s["far"] for s in st])
    mpk=np.mean([s["pk_pairs"] for s in st])
    dens_summary[f]=dict(n=n, meanL=round(mL,0), meanPairs=round(mp,1),
                         density=round(md,5), far_per_seq=round(mfar,1), pk_per_seq=round(mpk,1))
    if n>=3 or f in HARD:
        print(f"{f:<22}{n:>5}{mL:>7.0f}{mp:>10.1f}{md:>10.5f}{mfar:>12.1f}{mpk:>13.1f}")

# ---- tile-sampler coverage math: fraction of a seq's far positives a tile epoch can touch ----
print("\n===== TILE SAMPLER far-pair coverage (tile=320, halo=8, tiles_per_seq=8, diag_frac=0.35) =====")
TILE=320; TPS=8; DIAG=0.35
# off-diagonal tiles per epoch = TPS*(1-diag_frac); each covers a 320x320 off-diag block.
# For a seq of length L (<=2048), number of distinct 320-blocks along one axis ~ ceil((L-320)/320)+1 interior starts.
for f in HARD:
    if f not in fam_rows:
        print(f"{f:<22} (not in tiled seen set)"); continue
    Ls=[len(r['sequence']) for r in fam_rows[f]]
    mL=np.mean(Ls)
    eff = min(mL, 2048.0)
    offtiles = TPS*(1-DIAG)
    # rough: number of off-diagonal 320-blocks needed to tile upper triangle of an eff x eff map
    nblk = max(1, int(np.ceil(eff/TILE)))
    total_offblocks = nblk*(nblk-1)/2
    cover = offtiles/total_offblocks if total_offblocks>0 else 1.0
    print(f"{f:<22} meanL={mL:6.0f} eff={eff:6.0f} offdiag_blocks~={total_offblocks:5.1f} "
          f"offtiles/epoch={offtiles:.1f} -> ~{min(1.0,cover)*100:4.1f}% far-block coverage/epoch")

# save machine-readable
json.dump(dict(tiled=tiled_out, short=short_out, density=dens_summary,
               tiled_pool_total=len(tp_dec), tiled_seen_total=len(seen_t),
               short_pool_total=len(sp_dec), short_seen_total=len(seen_s),
               test_total=len(test)),
          open(os.path.join(HERE,"scratch_train_inventory.json"),"w"), indent=2)
print("\n[done] wrote scratch_train_inventory.json")
