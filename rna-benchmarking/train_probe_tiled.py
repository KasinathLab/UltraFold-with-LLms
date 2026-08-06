#!/usr/bin/env python
"""
train_probe_tiled.py -- Part B: retrain the DGRNA probe head to be TILE-NATIVE.

Two changes vs train_probe.py (which produced the InstanceNorm band-mode heads):
  1) norm="channel" (per-cell ChannelNorm) so the block-tiled forward equals the full forward
     EXACTLY (removes the -4.6pt near-recall cost from InstanceNorm's global spatial coupling).
  2) TILED training: instead of cropping each sequence to one contiguous <=max_len window (which
     only ever shows the head near-diagonal |i-j|<=~316 pairs), we embed the whole (capped) seq
     ONCE and train on (row-block, col-block) tiles -- INCLUDING off-diagonal tiles that carry real
     long-range positives. Tiles are computed with the same halo as eval, and the loss is taken on
     the inner (halo-cropped) upper-triangle candidate cells, so training input == eval input.

Result head is saved for `tiled_experiment.py --norm channel` / `compare_backbones.py --tiled --norm channel`.
Same honest split as train_probe.py: TEST = seed-1016 20% sample; TRAIN = decontaminated complement.
"""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_real as B
import compare_backbones as C
from train_probe import split_train_test
from datasets import load_dataset

FAR = 200


def tile_logits_batched(head, er, ec):
    """Batched RAW pair logits. er,ec: (Bk,T,D) haloed row/col embeddings -> (Bk,T,T) logits.
    Same proj/blocks/out as compare_backbones.tile_logits; batches Bk fixed-size tiles in one pass."""
    import torch
    Bk, T, D = er.shape
    left = er[:, :, None, :].expand(Bk, T, T, D)
    right = ec[:, None, :, :].expand(Bk, T, T, D)
    x = head.proj(torch.cat([left, right], -1)).permute(0, 3, 1, 2)   # (Bk,hidden,T,T)
    for blk in head.blocks:
        x = blk(x)
    return head.out(x)[:, 0]                                          # (Bk,T,T)


def tile_target(pairs, ra, cb, tile):
    """(tile,tile) binary target for global rows[ra:ra+tile] x cols[cb:cb+tile] from a pair set."""
    t = np.zeros((tile, tile), np.float32)
    for (i, j) in pairs:
        if ra <= i < ra + tile and cb <= j < cb + tile:
            t[i - ra, j - cb] = 1.0
        if ra <= j < ra + tile and cb <= i < cb + tile:   # symmetric partner (matters on diagonal tiles)
            t[j - ra, i - cb] = 1.0
    return t


def val_tiled_f1(prov, val_rows, tau, min_sep, far=FAR):
    """End-to-end tiled greedy micro-F1 on held-out long seqs. Returns (pooled_f1, far_f1):
      * pooled_f1 = near+far micro-F1 -> the CHECKPOINT-SELECTION metric (kept identical to Part B/C).
      * far_f1    = |i-j|>far-only micro-F1 -> OBSERVABILITY ONLY (the pooled metric is near-dominated
                    and can plateau on near while far still moves; this exposes that). Selection does
                    NOT use it, so the shipped checkpoint stays comparable across parts."""
    rows = []
    ftp = ffp = ffn = 0
    prov.head.eval()
    import torch
    with torch.no_grad():
        for r in val_rows:
            seq = r["seq"]; L = len(seq)
            gt = {(i, j) for (i, j) in r["pairs"] if j - i >= min_sep}
            if not gt:
                continue
            cm = prov._map_tiled(seq, emb=r["emb"].float())
            pred = B.pairs_greedy(cm, tau, min_sep)
            rows.append({"dataset": "v", "tier": "v", "family": "v", "greedy": B.metrics(pred, gt, L)})
            fgt = {(i, j) for (i, j) in gt if j - i > far}
            fpr = {(i, j) for (i, j) in pred if j - i > far}
            ftp += len(fpr & fgt); ffp += len(fpr - fgt); ffn += len(fgt - fpr)
    pooled = B.aggregate(rows, "greedy")["overall"]["micro_f1"] if rows else 0.0
    far_f1 = (2 * ftp / (2 * ftp + ffp + ffn)) if (2 * ftp + ffp + ffn) > 0 else 0.0
    return pooled, far_f1


def main():
    import torch
    from torch import nn
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="dgrna")
    ap.add_argument("--tiers", default="medium,long,xl")
    ap.add_argument("--tile", type=int, default=320)
    ap.add_argument("--halo", type=int, default=8)
    ap.add_argument("--max-embed", type=int, default=1000, help="cap embed length (crop longer, keeps far pairs)")
    ap.add_argument("--train-n", type=int, default=2500)
    ap.add_argument("--val-n", type=int, default=60)
    ap.add_argument("--tiles-per-seq", type=int, default=6)
    ap.add_argument("--diag-frac", type=float, default=0.35, help="fraction of tiles forced on-diagonal (near pairs)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=50.0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=1016)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(HERE, "probe_dgrna_tiled.pt"))
    ap.add_argument("--holdout-family", default="",
                    help="comma-separated families to EXCLUDE from TRAIN (leave-family-out gate)")
    ap.add_argument("--holdout-ids-file", default="",
                    help="json (list, or dict with 'val_ids') of sequence ids to EXCLUDE from TRAIN (leave-cluster-out)")
    ap.add_argument("--split-file", default="",
                    help="json {train_ids,test_ids,val_ids} from build_split_3way.py — CLUSTER-DISJOINT split. "
                         "TRAIN comes from train_ids; checkpoint selection uses the split's cluster-disjoint "
                         "VAL (val_ids) instead of the old leaky in-pool slice.")
    ap.add_argument("--extra-train-file", default="",
                    help="json list of extra TRAIN rows {id,sequence,secondary_structure} (bpRNA breadth). "
                         "Tier-filtered to --tiers, so for medium/long/xl most short bpRNA is dropped.")
    ap.add_argument("--dev-ids-file", default="",
                    help="OPTIONAL family/clan-disjoint dev ids for checkpoint selection. NOTE: the long tiers "
                         "have too few families (~70%% 16S) for a meaningful family-disjoint dev, so if this "
                         "resolves to 0 rows in --tiers the trainer falls back to the split's cluster-disjoint VAL.")
    ap.add_argument("--select-metric", default="tiled", choices=["tiled", "far"],
                    help="checkpoint-selection metric: pooled tiled micro-F1 (default) or far-only micro-F1")
    ap.add_argument("--dry-run", action="store_true",
                    help="build + validate the split (composition + disjointness), then STOP before embedding.")
    args = ap.parse_args()
    from train_probe import seed_everything
    seed_everything(args.seed, torch)
    tile, halo = args.tile, args.halo
    tiers = set(args.tiers.split(","))
    rng = np.random.default_rng(args.seed)

    # ---- data: same construction + split + decontam as train_probe.py ----
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); sp = "test" if "test" in ds else list(ds.keys())[0]
        short = dn.split("/")[-1]
        for ex in ds[sp]:
            rows.append({"dataset": short, "id": ex["id"], "family": ex.get("family", "NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    # fold in decontaminated LONG RNAs (long/xl tier) — this is where the 429 new long RNAs enter the
    # tiled head. Nested + quality-passed only; family = "long_"+id-prefix (matches build_split_3way.py).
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

    split_val_raw = []
    if args.split_file:
        # CLUSTER-DISJOINT split (build_split_3way.py): TRAIN/TEST/VAL share no homolog cluster.
        _sp = json.load(open(args.split_file))
        _tr, _te, _va = set(_sp["train_ids"]), set(_sp["test_ids"]), set(_sp.get("val_ids", []))
        test = [r for r in rows if r["id"] in _te]
        train_pool = [r for r in rows if r["id"] in _tr]
        split_val_raw = [r for r in rows if r["id"] in _va]
        print(f"[split-file] {os.path.basename(args.split_file)}: train={len(train_pool)} "
              f"test={len(test)} val={len(split_val_raw)}", flush=True)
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

    # extra breadth corpus (bpRNA) — tier-filtered; for medium/long/xl most short bpRNA is dropped
    if args.extra_train_file:
        _id2g = {}
        _g2 = os.path.join(HERE, "bprna_id2group.json")
        if os.path.exists(_g2):
            _id2g = json.load(open(_g2))
        _add = [{"dataset": "bprna", "id": r["id"], "family": _id2g.get(r["id"], r.get("family", "bpRNA_RFAM")),
                 "sequence": r["sequence"], "ss": r["secondary_structure"]}
                for r in json.load(open(args.extra_train_file)) if B.tier_of(len(r["sequence"])) in tiers]
        train_pool = train_pool + _add
        print(f"[extra] +{len(_add)} from {os.path.basename(args.extra_train_file)} -> train_pool {len(train_pool)}", flush=True)

    # decontaminate TRAIN vs TEST (belt-and-suspenders; the cluster-disjoint split is already clean)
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

    # ---- checkpoint-selection VAL ----
    # priority: (1) family/clan-disjoint dev if it resolves to rows in these tiers (gold standard, but the
    # long tiers are ~70%% 16S so usually none); (2) the split's CLUSTER-DISJOINT val (within-family, no
    # homolog straddle); (3) legacy in-pool slice (leaky) with a warning.
    rng.shuffle(train_pool)
    dev_rows = []
    if args.dev_ids_file:
        _dv = json.load(open(args.dev_ids_file))
        dev_ids = set(_dv["val_ids"] if isinstance(_dv, dict) else _dv)
        dev_rows = [r for r in train_pool if r["id"] in dev_ids]
        train_pool = [r for r in train_pool if r["id"] not in dev_ids]
    if dev_rows:
        val_rows_raw = dev_rows[:args.val_n] if args.val_n > 0 else dev_rows
        train_rows_raw = train_pool if args.train_n <= 0 else train_pool[:args.train_n]
        _tf = {r["family"] for r in train_rows_raw}; _vf = {r["family"] for r in val_rows_raw}
        print(f"[dev-split] family-disjoint dev={len(val_rows_raw)}; train∩val fams={sorted(_tf & _vf) or 'NONE'}", flush=True)
        assert not (_tf & _vf), f"DEV LEAK: shared families {sorted(_tf & _vf)}"
    elif split_val_raw:
        vv = [r for r in split_val_raw if B.tier_of(len(r["sequence"])) in tiers]
        rng.shuffle(vv)
        val_rows_raw = vv[:args.val_n] if args.val_n > 0 else vv
        train_rows_raw = train_pool if args.train_n <= 0 else train_pool[:args.train_n]
        print(f"[split-val] checkpoint selection on {len(val_rows_raw)} cluster-disjoint VAL seqs "
              f"(within-family; the long tiers lack families for a family-disjoint dev)", flush=True)
    else:
        val_rows_raw = train_pool[:args.val_n]
        train_rows_raw = train_pool[args.val_n:args.val_n + args.train_n]
        print("[split] WARNING: legacy in-pool VAL slice (val families subset train families) — pass "
              "--split-file for cluster-disjoint selection.", flush=True)
    print(f"[split] train={len(train_rows_raw)} val={len(val_rows_raw)} tiers={sorted(tiers)} "
          f"tile={tile} halo={halo} max_embed={args.max_embed}", flush=True)
    _corpus_sha = __import__("train_probe").sha8(sorted(r["id"] for r in train_rows_raw))

    if args.dry_run:
        from collections import Counter as _Counter
        tr_tier = _Counter(B.tier_of(len(r["sequence"])) for r in train_rows_raw)
        va_tier = _Counter(B.tier_of(len(r["sequence"])) for r in val_rows_raw)
        tr_fam = _Counter(r["family"] for r in train_rows_raw)
        print(f"[dry-run] TRAIN tiers={dict(tr_tier)} families(top)={tr_fam.most_common(8)}", flush=True)
        print(f"[dry-run] VAL   tiers={dict(va_tier)}", flush=True)
        _tid = {r['id'] for r in train_rows_raw}; _vid = {r['id'] for r in val_rows_raw}
        print(f"[dry-run] TRAIN∩VAL ids={len(_tid & _vid)} (want 0); TRAIN∩TEST ids={len(_tid & test_ids)} (want 0)", flush=True)
        print(f"[dry-run] corpus_sha(train ids)={_corpus_sha}", flush=True)
        print("[dry-run] OK — split built, no training performed.", flush=True)
        return

    # ---- provider (channel-norm head) + frozen embeddings precompute ----
    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    prov = C.ProbeProvider(args.embedder, uf, args.device, head_ckpt=None,
                           hidden=args.hidden, n_blocks=args.blocks,
                           tiled=True, tile=tile, halo=halo, norm="channel")
    embed, dim = prov.embed, prov.dim
    print(f"[embed] backbone={args.embedder} dim={dim} norm=channel; precomputing frozen embeddings ...", flush=True)

    def prep(rows_raw, label, seedoff):
        out = []; t0 = time.time()
        for k, r in enumerate(rows_raw):
            seq = r["sequence"].replace("T", "U").replace("t", "u").upper()
            pairs = {(i, j) for (i, j) in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
            L = len(seq)
            if L > args.max_embed:                          # crop a random window (keeps far pairs)
                s = int(np.random.default_rng(args.seed + seedoff + k).integers(0, L - args.max_embed + 1))
                seq = seq[s:s + args.max_embed]
                pairs = {(i - s, j - s) for (i, j) in pairs if s <= i and j < s + args.max_embed}
                L = args.max_embed
            if not pairs:
                continue
            emb = embed(seq).detach().to(torch.float16).cpu()
            out.append({"seq": seq, "pairs": pairs, "L": L, "emb": emb})
            if (k + 1) % 300 == 0:
                print(f"  [{label}] {k+1}/{len(rows_raw)} ({len(out)} usable) {(time.time()-t0)/60:.1f}m", flush=True)
        print(f"  [{label}] {len(out)} usable", flush=True)
        return out
    train_ex = prep(train_rows_raw, "train", 0)
    val_ex = prep(val_rows_raw, "val", 7)

    head = prov.head
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=args.device))
    min_sep = B.MIN_SEP
    ar = np.arange(tile)
    gi_off = ar[:, None]; gj_off = ar[None, :]                # tile-local offsets

    best_f1, best_state, log = -1.0, None, []
    for ep in range(args.epochs):
        head.train()
        order = np.arange(len(train_ex)); rng.shuffle(order)
        tot = 0.0; nstep = 0; t0 = time.time()
        for t in order:
            ex = train_ex[t]; L = ex["L"]; pairs = ex["pairs"]
            emb_g = ex["emb"].float().to(args.device)
            if L <= tile + 2 * halo:                          # small seq -> full forward (== eval <=700 path)
                logits = head(emb_g.unsqueeze(0))[0]
                iu = torch.triu_indices(L, L, offset=min_sep, device=args.device)
                tgt = torch.zeros((L, L), device=args.device)
                for (i, j) in pairs:
                    tgt[i, j] = tgt[j, i] = 1.0
                loss = bce(logits[iu[0], iu[1]], tgt[iu[0], iu[1]])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); nstep += 1
                continue
            hi = L - tile - halo                              # max interior start
            ers, ecs, tgts, cands = [], [], [], []            # batch this seq's tiles into one pass
            for _ in range(args.tiles_per_seq):
                ra = int(rng.integers(halo, hi + 1))
                cb = ra if rng.random() < args.diag_frac else int(rng.integers(ra, hi + 1))
                gi = ra + gi_off; gj = cb + gj_off
                cand = (gi < gj) & ((gj - gi) >= min_sep)
                if not cand.any():
                    continue
                ers.append(emb_g[ra - halo:ra + tile + halo])
                ecs.append(emb_g[cb - halo:cb + tile + halo])
                tgts.append(tile_target(pairs, ra, cb, tile))
                cands.append(cand)
            if not ers:
                continue
            out = tile_logits_batched(head, torch.stack(ers), torch.stack(ecs))  # (k,T+2h,T+2h)
            inner = out[:, halo:halo + tile, halo:halo + tile]                    # (k,tile,tile)
            tgt = torch.from_numpy(np.stack(tgts)).to(args.device)
            cm = torch.from_numpy(np.stack(cands)).to(args.device)
            loss = bce(inner[cm], tgt[cm])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); nstep += 1
        vf1, vfar = val_tiled_f1(prov, val_ex, args.tau, min_sep)
        sel = vfar if args.select_metric == "far" else vf1     # checkpoint-selection metric
        log.append({"epoch": ep, "train_loss": round(tot / max(1, nstep), 4),
                    "val_tiled_microF1": round(vf1, 4), "val_far_microF1": round(vfar, 4)})
        print(f"[epoch {ep:2d}] loss={tot/max(1,nstep):.4f} val_tiled_microF1={vf1:.4f} "
              f"val_far_microF1={vfar:.4f} (select={args.select_metric}, {(time.time()-t0):.1f}s, {nstep} steps)", flush=True)
        def save(tag):
            meta = {"embedder": args.embedder, "dim": dim, "hidden": args.hidden, "blocks": args.blocks,
                    "norm": "channel", "tile": tile, "halo": halo, "max_embed": args.max_embed,
                    "best_val_tiled_microF1": round(best_f1, 4), "best_epoch": tag, "tiers": sorted(tiers),
                    "n_train": len(train_ex), "n_val": len(val_ex), "pos_weight": args.pos_weight,
                    "tiles_per_seq": args.tiles_per_seq, "diag_frac": args.diag_frac,
                    # provenance / anti-silent-misload stamp (Stage-0 parity with train_probe.py)
                    "decoder": "pairs_greedy", "seed": args.seed, "select_metric": args.select_metric,
                    "split_file": os.path.basename(args.split_file) if args.split_file else "",
                    "extra_train_file": os.path.basename(args.extra_train_file) if args.extra_train_file else "",
                    "dev_ids_file": os.path.basename(args.dev_ids_file) if args.dev_ids_file else "",
                    "corpus_sha": _corpus_sha,
                    "epochs_planned": args.epochs, "epochs_done": tag + 1, "lr": args.lr, "log": log}
            json.dump(meta, open(args.out + ".json", "w"), indent=2)
        if sel > best_f1:
            best_f1 = sel
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            torch.save(best_state, args.out)               # INCREMENTAL: persist best-so-far every improve
            save(ep)
            print(f"  [ckpt] saved best-so-far -> {os.path.basename(args.out)} (val {best_f1:.4f}, epoch {ep})", flush=True)

    print(f"\n[done] best val tiled micro-F1 {best_f1:.4f} -> {args.out}")
    print(f"[eval] ./.venv/bin/python tiled_experiment.py --ckpt {args.out} --norm channel "
          f"--tile {tile} --halo {halo}")


if __name__ == "__main__":
    main()
