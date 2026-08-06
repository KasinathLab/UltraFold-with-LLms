#!/usr/bin/env python3
"""Step-1 honest leave-family-out eval: on the held-out family's TEST set, compare
  DEPLOYED head (family IN training)  vs  LFO head (family OUT of training)  vs  PHYSICS floor (RNAstructure Fold seqonly),
all on the SAME sampled sequences, with BOTH micro-F1 (pair-weighted) AND macro-F1 (mean per-sequence, so long seqs don't dominate).
The DEPLOYED-minus-LFO gap = the memorization premium. Everything beside the physics floor = the honest yardstick.
"""
import argparse, glob, json, os, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark_real as B
import compare_backbones as C
from train_probe import split_train_test

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"; DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
FOLD = os.path.join(RS_BIN, "Fold"); TOOL_ENV = dict(os.environ, PATH=RS_BIN + ":" + os.environ.get("PATH", ""), DATAPATH=DATAPATH)


def f1_of(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0, tp, fp, fn


def ct_pairs(path):
    pairs = set()
    for ln in open(path):
        p = ln.split()
        if len(p) >= 6 and p[0].isdigit():
            try: i, j = int(p[0]), int(p[4])
            except ValueError: continue
            if j > i: pairs.add((i - 1, j - 1))
    return {(i, j) for (i, j) in pairs if j - i >= B.MIN_SEP}


def physics(seq):
    with tempfile.TemporaryDirectory() as d:
        fa = os.path.join(d, "s.fa"); ct = os.path.join(d, "s.ct")
        open(fa, "w").write(">s\n" + seq + "\n")
        subprocess.run([FOLD, fa, ct, "-m", "1"], env=TOOL_ENV, capture_output=True, text=True, timeout=1800)
        return ct_pairs(ct) if os.path.exists(ct) and os.path.getsize(ct) else set()


def build_testset(frac, seed):
    from datasets import load_dataset
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[sp]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    test, _ = split_train_test(rows, frac, seed, lambda r: (r["dataset"], r["family"]))
    return test


def agg(pairsets, golds):
    micro = [0, 0, 0]; perseq = []
    for pred, gold in zip(pairsets, golds):
        f, tp, fp, fn = f1_of(pred, gold); micro[0] += tp; micro[1] += fp; micro[2] += fn; perseq.append(f)
    tp, fp, fn = micro
    mf = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"micro_f1": round(mf, 4), "macro_f1": round(sum(perseq) / len(perseq), 4) if perseq else 0.0, "n": len(perseq)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="16S_rRNA")
    ap.add_argument("--lfo-ckpt", default=os.path.join(ROOT, "probe_lfo_16S.pt"))
    ap.add_argument("--deployed-ckpt", default=os.path.join(ROOT, "probe_dgrna_tiled_partD.pt"))
    ap.add_argument("--sample-n", type=int, default=80)
    ap.add_argument("--physics-n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1016); ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    test = build_testset(args.frac, args.seed)
    fam = [r for r in test if r["family"] == args.family]
    fam.sort(key=lambda r: r["id"])                      # deterministic
    step = max(1, len(fam) // args.sample_n)
    sample = fam[::step][:args.sample_n]
    print(f"[lfo-honest] family={args.family}: {len(fam)} in test split -> sampling {len(sample)}", flush=True)

    uf = B.load_engine(os.path.abspath(os.path.join(ROOT, "..", "src", "ultrafold", "Ultrafold.py")))
    lfo = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.abspath(args.lfo_ckpt), tiled=True, norm="channel")
    dep = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=os.path.abspath(args.deployed_ckpt), tiled=True, norm="channel")

    golds, dep_p, lfo_p, seqs = [], [], [], []
    t0 = time.time()
    for k, r in enumerate(sample):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper(); L = len(seq)
        gold = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
        if not gold: continue
        emb = lfo.embed(seq)
        cmd = dep._map_tiled(seq, emb=emb) if L > C.ProbeProvider.TILED_MINLEN else dep._map(seq, emb=emb)
        cml = lfo._map_tiled(seq, emb=emb) if L > C.ProbeProvider.TILED_MINLEN else lfo._map(seq, emb=emb)
        golds.append(gold); seqs.append(seq)
        dep_p.append(B.pairs_deployed(cmd, 0.1)); lfo_p.append(B.pairs_deployed(cml, 0.1))
        if (k + 1) % 20 == 0: print(f"  heads {k+1}/{len(sample)} ({(time.time()-t0)/60:.1f}m)", flush=True)
    dep_s = agg(dep_p, golds); lfo_s = agg(lfo_p, golds)
    print("\n=== HEADS (16S test set) ===")
    print(f"  DEPLOYED (16S IN train):  micro={dep_s['micro_f1']:.4f}  macro={dep_s['macro_f1']:.4f}  (n={dep_s['n']})")
    print(f"  LFO      (16S OUT train): micro={lfo_s['micro_f1']:.4f}  macro={lfo_s['macro_f1']:.4f}  (n={lfo_s['n']})")
    print(f"  MEMORIZATION PREMIUM (deployed - LFO): micro Δ={dep_s['micro_f1']-lfo_s['micro_f1']:+.4f}  macro Δ={dep_s['macro_f1']-lfo_s['macro_f1']:+.4f}", flush=True)

    # physics floor on a subset of the SAME sequences
    idx = list(range(0, len(seqs), max(1, len(seqs) // args.physics_n)))[:args.physics_n]
    print(f"\n[physics] RNAstructure Fold seqonly on {len(idx)} of the same seqs (slow)...", flush=True)
    phys_p = []; phys_g = []; dep_sub = []; lfo_sub = []
    t1 = time.time()
    for c, i in enumerate(idx):
        phys_p.append(physics(seqs[i])); phys_g.append(golds[i]); dep_sub.append(dep_p[i]); lfo_sub.append(lfo_p[i])
        if (c + 1) % 10 == 0: print(f"  physics {c+1}/{len(idx)} ({(time.time()-t1)/60:.1f}m)", flush=True)
    ph = agg(phys_p, phys_g); dsub = agg(dep_sub, phys_g); lsub = agg(lfo_sub, phys_g)
    print("\n=== 3-WAY on the SAME physics subset (n=%d) ===" % ph["n"])
    print(f"  DEPLOYED head:   micro={dsub['micro_f1']:.4f}  macro={dsub['macro_f1']:.4f}")
    print(f"  LFO head:        micro={lsub['micro_f1']:.4f}  macro={lsub['macro_f1']:.4f}")
    print(f"  PHYSICS floor:   micro={ph['micro_f1']:.4f}  macro={ph['macro_f1']:.4f}")
    out = {"family": args.family, "heads": {"deployed": dep_s, "lfo": lfo_s},
           "physics_subset": {"deployed": dsub, "lfo": lsub, "physics": ph}}
    json.dump(out, open(os.path.join(HERE, "results_lfo_honest_%s.json" % args.family), "w"), indent=2)
    print("\n[saved] results_lfo_honest_%s.json" % args.family)


if __name__ == "__main__":
    main()
