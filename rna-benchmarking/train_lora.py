#!/usr/bin/env python
"""train_lora.py — partial-unfreeze (LoRA) of the DGRNA backbone for SRP, matched to the frozen
baseline (probe_lco_frozen.pt). Same data / config / fresh head; the ONLY difference is the LoRA
adapters are trainable, so LoRA_val - frozen_val isolates whether unfreezing raises the ceiling.

Live backbone forward WITH grad each step (the frozen trainer caches embeddings, which cannot work
once the backbone is trainable). Validated on the held-out LCO SRP clusters (target: beat 0.342)
+ tmRNA-29 canary. NEVER on seed-1016. LoRA + head checkpoints saved on best val."""
import os, sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
import benchmark_real as B, compare_backbones as C
import dgrna_backbone as DG
from lora_dgrna import inject_lora, lora_state_dict
from train_probe_tiled import tile_logits_batched, tile_target
from train_probe import split_train_test
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--tile", type=int, default=320); ap.add_argument("--halo", type=int, default=8)
    ap.add_argument("--max-embed", type=int, default=1000)
    ap.add_argument("--tiles-per-seq", type=int, default=4); ap.add_argument("--diag-frac", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--lora-lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=50.0)
    ap.add_argument("--rank", type=int, default=32); ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--clip", type=float, default=1.0, help="max grad-norm over head+LoRA params (<=0 disables)")
    ap.add_argument("--warmup-steps", type=int, default=300, help="linear LR warmup on both param groups")
    ap.add_argument("--seed", type=int, default=1016); ap.add_argument("--device", default="cuda")
    ap.add_argument("--holdout-ids-file", required=True)
    ap.add_argument("--lco-json", required=True, help="results_lco_srp.json for the SRP val eval")
    ap.add_argument("--limit", type=int, default=0, help="smoke: cap train seqs")
    ap.add_argument("--out", default=os.path.join(HERE, "lora_srp.pt"))
    args = ap.parse_args()
    tile, halo, min_sep = args.tile, args.halo, B.MIN_SEP
    rng = np.random.default_rng(args.seed)

    # ---- data: same split/decontam/holdout as the frozen baseline ----
    rows = []
    for dn in ["multimolecule/archiveii", "multimolecule/rnastralign"]:
        ds = load_dataset(dn); spn = "test" if "test" in ds else list(ds.keys())[0]
        for ex in ds[spn]:
            rows.append({"dataset": dn.split("/")[-1], "id": ex["id"], "family": ex.get("family","NA"),
                         "sequence": ex["sequence"], "ss": ex["secondary_structure"]})
    test, train_pool = split_train_test(rows, 0.20, args.seed, lambda r:(r["dataset"], r["family"]))
    test_ids = {r["id"] for r in test}
    tiers = {"medium","long","xl"}
    train_pool = [r for r in train_pool if r["id"] not in test_ids and B.tier_of(len(r["sequence"])) in tiers]
    hid = set(json.load(open(args.holdout_ids_file)).get("val_ids", []))
    train_pool = [r for r in train_pool if r["id"] not in hid]
    kuniv = set()
    for r in test:
        for km in C._kmers(C._norm(r["sequence"])): kuniv.add(km)
    kept = [r for r in train_pool if (lambda ks: (sum(1 for km in ks if km in kuniv)/len(ks) if ks else 0.0) < 0.8)(C._kmers(C._norm(r["sequence"])))]
    rng.shuffle(kept)
    train_rows = kept[:args.train_n]
    if args.limit: train_rows = train_rows[:args.limit]
    print(f"[data] train={len(train_rows)} (holdout {len(hid)} LCO val ids)", flush=True)
    # LCO SRP val eval set (the target)
    val_ids = set(json.load(open(args.lco_json))["val_ids"])
    srp_val = [r for r in rows if r["id"] in val_ids and r.get("family")=="SRP" and B.tier_of(len(r["sequence"]))=="medium"]
    print(f"[val] LCO SRP medium held-out = {len(srp_val)}  (frozen baseline = 0.342)", flush=True)

    # ---- backbone + LoRA + fresh head ----
    uf = B.load_engine(os.path.abspath(os.path.join(HERE, "..", "src", "ultrafold", "Ultrafold.py")))
    model, alphabet, dim = DG.load_dgrna(args.device); model.eval()
    bc = alphabet.get_batch_converter()
    lora_params = inject_lora(model, r=args.rank, alpha=args.alpha)
    prov = C.ProbeProvider("dgrna", uf, args.device, head_ckpt=None, tiled=True, tile=tile, halo=halo, norm="channel")
    head = prov.head; head.train()
    opt = torch.optim.Adam([{"params": head.parameters(), "lr": args.lr},
                            {"params": lora_params, "lr": args.lora_lr}])
    base_lrs = [g["lr"] for g in opt.param_groups]; gstep = 0
    clip_params = list(head.parameters()) + lora_params
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(args.pos_weight, device=args.device))
    ar = np.arange(tile); gi_off = ar[:, None]; gj_off = ar[None, :]

    def grad_embed(seq):
        _, _, toks = bc([("x", seq.upper().replace("T","U"))]); toks = toks.to(args.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(toks)                       # (1, L+2, 768), grad flows to LoRA
        return out[0][1:1+len(seq)].float()          # (L,768)

    def crop(seq, pairs):
        L = len(seq)
        if L <= args.max_embed: return seq, pairs, L
        s = int(rng.integers(0, L - args.max_embed + 1)); e = s + args.max_embed
        return seq[s:e], {(i-s, j-s) for (i,j) in pairs if s<=i and j<e}, args.max_embed

    @torch.no_grad()
    def eval_srp():
        head.eval()
        tp=fp=fn=0; f1s=[]
        for r in srp_val:
            seq = r["sequence"].replace("T","U").upper(); L=len(seq)
            gt = {(i,j) for (i,j) in B.db_to_pairs(r["ss"]) if j-i>=min_sep}
            if not gt: continue
            cm = prov.contactmap(seq, L, "medium")   # uses prov.embed (no_grad) on the LoRA'd model
            pred = B.pairs_deployed(cm, 0.1)
            a=len(pred&gt); b=len(pred-gt); c=len(gt-pred); tp+=a;fp+=b;fn+=c
            f1s.append(2*a/(2*a+b+c) if 2*a+b+c else 0)
        head.train()
        return (2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0), float(np.mean(f1s)) if f1s else 0.0

    best=-1; log=[]
    for ep in range(args.epochs):
        order = rng.permutation(len(train_rows)); tot=0.0; nstep=0; t0=time.time()
        for t in order:
            r = train_rows[t]
            seq = r["sequence"].replace("T","U").replace("t","u").upper()
            pairs = {(i,j) for (i,j) in B.db_to_pairs(r["ss"]) if j-i>=min_sep}
            seq, pairs, L = crop(seq, pairs)
            if not pairs or L < 12: continue
            emb = grad_embed(seq)                       # (L,768) WITH grad
            if L <= tile + 2*halo:
                logits = head(emb.unsqueeze(0))[0]
                iu = torch.triu_indices(L, L, offset=min_sep, device=args.device)
                tgt = torch.zeros((L,L), device=args.device)
                for (i,j) in pairs: tgt[i,j]=tgt[j,i]=1.0
                loss = bce(logits[iu[0],iu[1]], tgt[iu[0],iu[1]])
            else:
                hi = L - tile - halo; ers=[];ecs=[];tgts=[];cands=[]
                for _ in range(args.tiles_per_seq):
                    ra = int(rng.integers(halo, hi+1)); cb = ra if rng.random()<args.diag_frac else int(rng.integers(ra, hi+1))
                    gi = ra+gi_off; gj = cb+gj_off; cand = (gi<gj)&((gj-gi)>=min_sep)
                    if not cand.any(): continue
                    ers.append(emb[ra-halo:ra+tile+halo]); ecs.append(emb[cb-halo:cb+tile+halo])
                    tgts.append(tile_target(pairs, ra, cb, tile)); cands.append(cand)
                if not ers: continue
                out = tile_logits_batched(head, torch.stack(ers), torch.stack(ecs))
                inner = out[:, halo:halo+tile, halo:halo+tile]
                tgt = torch.from_numpy(np.stack(tgts)).to(args.device); cm = torch.from_numpy(np.stack(cands)).to(args.device)
                loss = bce(inner[cm], tgt[cm])
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True); loss.backward()
            if args.clip > 0:
                total_norm = torch.nn.utils.clip_grad_norm_(clip_params, max_norm=args.clip)
                if not torch.isfinite(total_norm):
                    opt.zero_grad(set_to_none=True); continue
            gstep += 1
            if args.warmup_steps > 0:
                scale = min(1.0, gstep / args.warmup_steps)
                for g, blr in zip(opt.param_groups, base_lrs): g["lr"] = blr * scale
            opt.step()
            tot+=float(loss); nstep+=1
        micro, mean = eval_srp()
        log.append({"epoch":ep,"loss":round(tot/max(1,nstep),4),"srp_val_micro":round(micro,4)})
        print(f"[epoch {ep:2d}] loss={tot/max(1,nstep):.4f} SRP-val micro-F1={micro:.4f} (base 0.342) ({time.time()-t0:.0f}s {nstep} steps)", flush=True)
        if micro > best:
            best = micro
            torch.save({"head": head.state_dict(), "lora": lora_state_dict(model),
                        "meta": {"rank":args.rank,"alpha":args.alpha,"best_srp_val":round(best,4),"epoch":ep,"log":log}}, args.out)
            print(f"  [ckpt] best SRP-val {best:.4f} -> {os.path.basename(args.out)}", flush=True)
    print(f"\n[done] best SRP-val micro-F1 = {best:.4f}  (frozen baseline 0.342, delta {best-0.342:+.4f})")
    print("LORA_DONE", flush=True)

if __name__ == "__main__":
    main()
