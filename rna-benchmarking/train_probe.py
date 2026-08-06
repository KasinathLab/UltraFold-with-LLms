#!/usr/bin/env python
"""
train_probe.py — train a ProbeHead on top of a FROZEN backbone embedder, so different
backbones (RiNALMo-base today; EVA / a long-context substitute next) can be compared
fairly for secondary structure (compare_backbones.py evaluates the resulting checkpoint).

WHY: EVA/LoRNASH-class models have no trained SS head; a random projection is noise
(~0.002 F1, demonstrated). The only valid backbone comparison gives EVERY backbone the
SAME small trained head. This script is that training step, validated first on
`rinalmo-base` (no risky installs) before any new backbone is wired.

DISCIPLINE (honest split):
  * TEST  = the seed-1016 20% stratified sample (what compare_backbones evaluates).
  * TRAIN = the 80% COMPLEMENT of that sample (sequence-disjoint from TEST by
    construction), minus any train sequence whose 15-mer containment vs the TEST set
    is >= 0.8 (--decontam-train, on by default) so near-duplicates can't leak.
  * VAL   = a held-out slice of TRAIN for checkpoint selection.

Frozen backbone => embeddings are precomputed ONCE (cached in RAM, fp16) and the head
trains over them for many cheap epochs. Long sequences are random-cropped to --max-len
to keep the L x L head memory tractable (the head learns per-pair structure on windows;
eval still runs full/windowed). Loss = BCEWithLogits over the candidate upper triangle
(|i-j| >= min_sep), with pos_weight for the heavy negative imbalance. Best-val-F1 head
is saved to --out (load via `compare_backbones.py --providers probe:<emb> --probe-ckpt`).
"""
from __future__ import annotations
import os, sys, json, time, argparse, random, hashlib
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# deterministic cuBLAS workspace so torch.use_deterministic_algorithms doesn't error on GEMMs
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np


def seed_everything(seed, torch):
    """Seed python/numpy/torch(+cuda) and request deterministic kernels. Stage-0 fix:
    the trainers previously seeded NOTHING at the torch level, so head init and any cuda
    nondeterminism were uncontrolled and run-to-run variance was unmeasurable."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def sha8(obj):
    """Short stable content hash for provenance stamping (sorted-id list -> 8 hex)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset


def split_train_test(rows, frac, seed, strat_key):
    """Reproduce stratified_sample's TEST pick exactly, and return its COMPLEMENT as the
    train pool. Same rng/shuffle as benchmark_real.stratified_sample, so TEST is identical
    to the benchmark sample and TRAIN is the disjoint remainder."""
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


def target_matrix(pairs, L, min_sep):
    t = np.zeros((L, L), dtype=np.float32)
    for (i, j) in pairs:
        if 0 <= i < L and 0 <= j < L and abs(i - j) >= min_sep:
            t[i, j] = t[j, i] = 1.0
    return t


def prep_examples(rows, embed, max_len, seed, min_sep, label):
    """Frozen-backbone precompute: (emb fp16 cpu tensor, target fp32, L) per usable seq.
    Sequences longer than max_len are deterministically random-cropped to a window."""
    import torch
    out = []
    t0 = time.time()
    for k, r in enumerate(rows):
        seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
        pairs = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= min_sep}
        L = len(seq)
        if L > max_len:
            s = int(np.random.default_rng(seed + k).integers(0, L - max_len + 1))
            seq = seq[s:s + max_len]
            pairs = {(i - s, j - s) for (i, j) in pairs if s <= i and j < s + max_len}
            L = max_len
        if not pairs:
            continue
        emb = embed(seq).detach().to(torch.float16).cpu()        # (L, D)
        out.append((emb, target_matrix(pairs, L, min_sep), L))
        if (k + 1) % 200 == 0:
            print(f"  [{label}] embedded {k+1}/{len(rows)} ({len(out)} usable) "
                  f"{(time.time()-t0)/60:.1f}m", flush=True)
    print(f"  [{label}] {len(out)} usable examples", flush=True)
    return out


def val_scores(head, examples, device, tau, min_sep):
    """Return the aggregate 'overall' dict (micro_f1 AND macro_f1) for the val set, decoded with the
    SHIPPED decoder (pairs_deployed), so checkpoint selection matches deployment. examples entries may
    be (emb, tgt, L) or (emb, tgt, L, family)."""
    import torch
    rows = []
    head.eval()
    with torch.no_grad():
        for ex in examples:
            emb, tgt, L = ex[0], ex[1], ex[2]
            fam = ex[3] if len(ex) > 3 else "v"
            logits = head(emb.float().to(device).unsqueeze(0))[0]
            cm = torch.sigmoid(logits).float().cpu().numpy()
            cm = (cm + cm.T) / 2.0
            gt = {(int(i), int(j)) for i, j in zip(*np.where(np.triu(tgt, min_sep) > 0.5))}
            pred = B.pairs_deployed(cm, tau, min_sep=min_sep)
            rows.append({"dataset": "v", "tier": "v", "family": fam, "greedy": B.metrics(pred, gt, L)})
    if not rows:
        return {"micro_f1": 0.0, "macro_f1": 0.0, "n": 0}
    return B.aggregate(rows, "greedy")["overall"]


def main():
    import torch
    from torch import nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-ids-file", default="",
                    help="json (list, or {val_ids:[...]}) of FAMILY/CLAN-DISJOINT ids to use as VAL for "
                         "checkpoint selection (build_dev_split.py). Fixes the second leak: selecting the "
                         "checkpoint on an in-family val slice rewarded homolog memorization.")
    ap.add_argument("--select-metric", default="micro", choices=["micro", "macro"],
                    help="val metric for best-checkpoint selection; use 'macro' with a family-disjoint DEV")
    ap.add_argument("--dry-run", action="store_true",
                    help="build + validate the split (incl. dev-disjointness assert) and print composition, "
                         "then STOP before any embedding or training. Stage-0 verification.")
    ap.add_argument("--embedder", default="rinalmo-base", choices=list(C.EMBEDDERS))
    ap.add_argument("--tiers", default="short,medium", help="train/val length tiers")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--train-n", type=int, default=1200)
    ap.add_argument("--val-n", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=30.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-decontam-train", action="store_true")
    ap.add_argument("--holdout-family", default="",
                    help="comma-separated families to EXCLUDE from TRAIN (leave-family-out gate)")
    ap.add_argument("--holdout-ids-file", default="",
                    help="json (list, or dict with 'val_ids') of sequence ids to EXCLUDE from TRAIN (leave-cluster-out)")
    ap.add_argument("--split-file", default="",
                    help="json {train_ids,test_ids} from build_split.py — use an explicit CLUSTER-DISJOINT split "
                         "instead of the (leaky) family-stratified one")
    ap.add_argument("--extra-train-file", default="",
                    help="json list of extra TRAIN rows {id,sequence,secondary_structure} from prep_bprna.py "
                         "(family-breadth corpus, already decontaminated vs TEST+RME)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    seed_everything(args.seed, torch)
    out = args.out or os.path.join(HERE, f"probe_{args.embedder}.pt")
    tiers = set(args.tiers.split(","))

    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    # fold in decontaminated LONG RNAs so split-file long-RNA ids resolve. They are long/xl tier
    # (they train the TILED head); for this band head's short/medium tiers they are filtered out
    # below by the tier gate. Nested + quality-passed only; family = "long_"+id-prefix (matches
    # build_split_3way.py) so macro-F1 stratification and the dev-disjointness assert stay meaningful.
    _lf = os.path.join(HERE, "long_rnas_clean.json")
    if os.path.exists(_lf):
        _rp = os.path.join(HERE, "long_rnas_report.json")
        _flag = set(json.load(open(_rp)).get("structure_quality", {}).get("low_bp_flagged_ids", [])) \
            if os.path.exists(_rp) else set()
        _nl = 0
        for r in json.load(open(_lf)):
            if r.get("pseudoknot") or r["id"] in _flag:
                continue
            _pfx = r["id"].split("_")
            _fam = "long_" + (_pfx[1] if r["id"].startswith("bpRNA_") and len(_pfx) > 1 else r["source"])
            rows.append({"dataset": "long", "id": r["id"], "family": _fam,
                         "sequence": r["sequence"], "ss": r["secondary_structure"]})
            _nl += 1
        print(f"[long] +{_nl} nested leakage-free long RNAs from long_rnas_clean.json", flush=True)
    # de-duplicate by id: 37 telomerase records are shared verbatim between archiveii and rnastralign.
    # A shared id always lands on the SAME split side (no leak), but two rows would double-weight it —
    # keep the first occurrence so training and corpus_sha are exact.
    _seen = set(); rows = [r for r in rows if not (r["id"] in _seen or _seen.add(r["id"]))]
    if args.split_file:
        # explicit CLUSTER-DISJOINT split (build_split.py): no homolog of a TEST seq remains in TRAIN.
        import json as _json
        _sp = _json.load(open(args.split_file))
        _tr, _te = set(_sp["train_ids"]), set(_sp["test_ids"])
        test = [r for r in rows if r["id"] in _te]
        train_pool = [r for r in rows if r["id"] in _tr]
        print(f"[split-file] {os.path.basename(args.split_file)}: train={len(train_pool)} test={len(test)}", flush=True)
    else:
        test, train_pool = split_train_test(rows, args.frac, args.seed, lambda r: (r["dataset"], r["family"]))
    test_ids = {r["id"] for r in test}
    train_pool = [r for r in train_pool if r["id"] not in test_ids and B.tier_of(len(r["sequence"])) in tiers]

    holdout = {f for f in args.holdout_family.split(",") if f}
    if holdout:
        _n0 = len(train_pool)
        train_pool = [r for r in train_pool if r["family"] not in holdout]
        print(f"[LFO] holding out {sorted(holdout)}: train_pool {_n0} -> {len(train_pool)}", flush=True)
    if args.holdout_ids_file:
        import json as _json
        _h = _json.load(open(args.holdout_ids_file))
        hid = set(_h.get("val_ids", []) if isinstance(_h, dict) else _h)
        _n0 = len(train_pool)
        train_pool = [r for r in train_pool if r["id"] not in hid]
        print(f"[LCO] holdout-ids ({len(hid)}): train_pool {_n0} -> {len(train_pool)}", flush=True)
    if args.extra_train_file:
        # family-BREADTH corpus (prep_bprna.py): already decontaminated vs TEST+RME by cluster criterion.
        import json as _json
        _ex = _json.load(open(args.extra_train_file))
        # attach the real Rfam clan-group label (build_dev_split.py) so the family field is meaningful
        # for macro-F1 and the dev-disjointness assert; falls back to the placeholder if unavailable.
        _id2g = {}
        _g2path = os.path.join(HERE, "bprna_id2group.json")
        if os.path.exists(_g2path):
            _id2g = _json.load(open(_g2path))
        _add = [{"dataset": "bprna", "id": r["id"],
                 "family": _id2g.get(r["id"], r.get("family", "bpRNA_RFAM")),
                 "sequence": r["sequence"], "ss": r["secondary_structure"]}
                for r in _ex if B.tier_of(len(r["sequence"])) in tiers]
        train_pool = train_pool + _add
        print(f"[extra] +{len(_add)} from {os.path.basename(args.extra_train_file)} "
              f"(clan-labeled: {sum(1 for r in _add if r['family'] not in ('bpRNA_RFAM','bpRNA_unlabeled'))}) "
              f"-> train_pool {len(train_pool)}", flush=True)

    # decontaminate TRAIN vs TEST: drop train seqs that are 15-mer near-duplicates of any test seq
    if not args.no_decontam_train:
        kuniv = set()
        for r in test:
            for km in C._kmers(C._norm(r["sequence"])):
                kuniv.add(km)
        kept = []
        for r in train_pool:
            ks = C._kmers(C._norm(r["sequence"]))
            cont = (sum(1 for km in ks if km in kuniv) / len(ks)) if ks else 0.0
            if cont < 0.8:
                kept.append(r)
        print(f"[decontam-train] {len(train_pool)} -> {len(kept)} after dropping near-duplicates of TEST", flush=True)
        train_pool = kept

    rng = np.random.default_rng(args.seed)
    if args.dev_ids_file:
        # SECOND-LEAK FIX: VAL is an explicit FAMILY/CLAN-DISJOINT set (build_dev_split.py), and those
        # ids are REMOVED from TRAIN. Checkpoint selection therefore rewards cross-family generalization,
        # not homolog recall. (The old path drew VAL as a random slice of TRAIN -> val families subset of
        # train families -> selecting best-val-F1 selected the best memorizer.)
        _dv = json.load(open(args.dev_ids_file))
        dev_ids = set(_dv["val_ids"] if isinstance(_dv, dict) else _dv)
        val_rows = [r for r in train_pool if r["id"] in dev_ids]
        rest = [r for r in train_pool if r["id"] not in dev_ids]
        rng.shuffle(rest)
        train_rows = rest if args.train_n <= 0 else rest[:args.train_n]
        train_fams = {r["family"] for r in train_rows}
        val_fams = {r["family"] for r in val_rows}
        leaked = train_fams & val_fams
        print(f"[dev-split] {os.path.basename(args.dev_ids_file)}: VAL={len(val_rows)} (family-disjoint) "
              f"removed from TRAIN; train_fams∩val_fams={sorted(leaked) or 'NONE'}", flush=True)
        assert not val_rows or not leaked, (
            f"DEV LEAK: {len(leaked)} families appear in BOTH train and the family-disjoint dev set: {sorted(leaked)}")
    else:
        rng.shuffle(train_pool)
        val_rows = train_pool[:args.val_n]
        train_rows = train_pool[args.val_n:args.val_n + args.train_n]
        print("[split] WARNING: in-pool VAL slice (val families subset train families) -- the second "
              "leakage channel. Pass --dev-ids-file for honest checkpoint selection.", flush=True)
    print(f"[split] train={len(train_rows)} val={len(val_rows)} (tiers={sorted(tiers)} max_len={args.max_len}); "
          f"TEST={len(test)} held out for compare_backbones", flush=True)

    if args.dry_run:
        from collections import Counter as _Counter
        tr_ds = _Counter(r["dataset"] for r in train_rows)
        va_ds = _Counter(r["dataset"] for r in val_rows)
        tr_tier = _Counter(B.tier_of(len(r["sequence"])) for r in train_rows)
        print(f"[dry-run] TRAIN datasets={dict(tr_ds)} tiers={dict(tr_tier)}", flush=True)
        print(f"[dry-run] VAL datasets={dict(va_ds)}  VAL groups(sample)={sorted({r['family'] for r in val_rows})[:14]}", flush=True)
        print(f"[dry-run] corpus_sha(train ids)={sha8(sorted(r['id'] for r in train_rows))}", flush=True)
        print(f"[dry-run] TEST ids overlap TRAIN? {len(set(r['id'] for r in train_rows) & test_ids)} (want 0)", flush=True)
        print("[dry-run] OK — split built, dev-disjointness asserted, no training performed.", flush=True)
        return

    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    embed, dim = C.EMBEDDERS[args.embedder](uf, args.device)
    print(f"[embed] backbone={args.embedder} dim={dim}; precomputing frozen embeddings ...", flush=True)
    train_ex = prep_examples(train_rows, embed, args.max_len, args.seed, B.MIN_SEP, "train")
    val_ex = prep_examples(val_rows, embed, args.max_len, args.seed + 7, B.MIN_SEP, "val")

    head = C.build_probe_head(dim, hidden=args.hidden, n_blocks=args.blocks).to(args.device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    pos_w = torch.tensor(args.pos_weight, device=args.device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    sel_key = "macro_f1" if args.select_metric == "macro" else "micro_f1"
    best_sel, best_state, best_epoch, log = -1.0, None, -1, []

    def _save_meta(path, bsel, bep, logv):
        meta = {"embedder": args.embedder, "dim": dim, "hidden": args.hidden, "blocks": args.blocks,
                # provenance / anti-silent-misload stamp (Stage-0): norm is NOT recoverable from the
                # state_dict (instance & channel heads have byte-identical keys) -> record it here and
                # assert on load in compare_backbones.ProbeProvider.
                "norm": "instance", "arch": "outerconcat-cnn", "decoder": "pairs_deployed",
                "seed": args.seed, "select_metric": args.select_metric,
                "best_val_selF1": round(bsel, 4), "best_epoch": bep,
                "best_val_microF1": round(logv[bep]["val_microF1"], 4),
                "best_val_macroF1": round(logv[bep]["val_macroF1"], 4),
                "max_len": args.max_len, "tiers": sorted(tiers),
                "split_file": os.path.basename(args.split_file) if args.split_file else "",
                "dev_ids_file": os.path.basename(args.dev_ids_file) if args.dev_ids_file else "",
                "extra_train_file": os.path.basename(args.extra_train_file) if args.extra_train_file else "",
                "corpus_sha": sha8(sorted(r["id"] for r in train_rows)),
                "n_train": len(train_ex), "n_val": len(val_ex), "pos_weight": args.pos_weight,
                "epochs": args.epochs, "epochs_done": bep + 1, "lr": args.lr, "log": logv}
        json.dump(meta, open(path + ".json", "w"), indent=2)

    for ep in range(args.epochs):
        head.train()
        order = np.arange(len(train_ex)); rng.shuffle(order)
        tot = 0.0; t0 = time.time()
        for t in order:
            emb, tgt, L = train_ex[t][0], train_ex[t][1], train_ex[t][2]
            iu = torch.triu_indices(L, L, offset=B.MIN_SEP, device=args.device)
            logits = head(emb.float().to(args.device).unsqueeze(0))[0]
            target = torch.from_numpy(tgt).to(args.device)
            loss = bce(logits[iu[0], iu[1]], target[iu[0], iu[1]])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        vs = val_scores(head, val_ex, args.device, args.tau, B.MIN_SEP)
        log.append({"epoch": ep, "train_loss": round(tot / max(1, len(train_ex)), 4),
                    "val_microF1": round(vs["micro_f1"], 4), "val_macroF1": round(vs["macro_f1"], 4)})
        print(f"[epoch {ep:2d}] train_loss={tot/max(1,len(train_ex)):.4f} "
              f"val_microF1={vs['micro_f1']:.4f} val_macroF1={vs['macro_f1']:.4f} "
              f"(select={args.select_metric}, {(time.time()-t0):.1f}s)", flush=True)
        if vs[sel_key] > best_sel:
            best_sel = vs[sel_key]; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            # INCREMENTAL save: persist best-so-far every improvement so a session/process teardown
            # mid-run never loses the run (seed-0 previously died at epoch 4 with nothing on disk).
            torch.save(best_state, out); _save_meta(out, best_sel, best_epoch, log)
            print(f"  [ckpt] best-so-far -> {os.path.basename(out)} "
                  f"(val {args.select_metric} {best_sel:.4f} @ep {ep})", flush=True)

    if best_state is None:                       # no epoch improved over init -> still emit something
        best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        best_epoch = len(log) - 1
        torch.save(best_state, out); _save_meta(out, best_sel, best_epoch, log)
    print(f"\n[saved] {out} (best val {args.select_metric}-F1 {best_sel:.4f} @epoch {best_epoch})")
    print(f"[validate] ./.venv/bin/python compare_backbones.py --providers probe:{args.embedder} "
          f"--probe-ckpt {out} --tier short --limit 50")


if __name__ == "__main__":
    main()
