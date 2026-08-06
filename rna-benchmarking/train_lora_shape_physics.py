"""train_lora_shape_physics.py — Phase 3: LoRA DGRNA + EternaFold Physics + SHAPE Reactivity Fusion.

Fine-tunes LoRA DGRNA backbone and PhysicsSHAPEProbeHead fusing language embeddings,
EternaFold BPP matrices, and 2D SHAPE outer product reactivity matrices R(i, j) = r_i * r_j.
"""

import os
import re
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
import train_lora_physics_leakfree as tlp
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict
import prep_shape_features as psf
import threshknot_decoder as tkd

EF_DIR = os.path.join(HERE, "data_bpp_eternafold")


def load_ef_bpp(seq_id: str, L: int, device: torch.device, s: str = "") -> torch.Tensor:
    """Load pre-computed EternaFold BPP matrix for sequence ID with Vienna fallback."""
    ef_path = os.path.join(EF_DIR, f"{seq_id}.npy")
    if os.path.exists(ef_path):
        mat = np.load(ef_path).astype(np.float32)
        if mat.shape == (L, L):
            return torch.from_numpy(mat).unsqueeze(0).to(device)
    # Fallback to Vienna BPP matrix if EternaFold file is missing
    if s:
        return torch.from_numpy(tpp.pf.bpp_matrix(s, backend="vienna")).unsqueeze(0).to(device)
    return torch.zeros((1, L, L), device=device, dtype=torch.float32)


def eval_validation(model, alphabet, probe, val_rows, device, decoder_type="pairs_deployed"):
    """Evaluate validation macro-F1 utilizing EternaFold BPP and SHAPE reactivity matrices."""
    model.eval()
    probe.eval()
    batch_converter = alphabet.get_batch_converter()
    f1s = []
    
    with torch.no_grad():
        for r in val_rows:
            gold = {(i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
            if not gold:
                continue
            s = r["seq"]
            L = len(s)
            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)
            
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(toks)
            h = out[0].float()[1:1 + L].unsqueeze(0)  # (1, L, 768)
            
            # Load EternaFold BPP matrix (with Vienna fallback)
            ef_bpp = load_ef_bpp(r["id"], L, device, s=s)
            
            # Load 2D SHAPE reactivity matrix (if unavailable, fallback to zero)
            react = r.get("reactivity", [0.0] * L)
            R_shape = torch.from_numpy(psf.compute_shape_outer_product(react)).unsqueeze(0).to(device)
            
            logits = probe(h, ef_bpp, R_shape)  # (1, L, L)
            cm = torch.sigmoid(logits[0]).cpu().numpy()
            cm = (cm + cm.T) / 2.0
            if decoder_type == "threshknot":
                pred_mat = tkd.threshknot(torch.from_numpy(cm), theta=0.3, min_helix_length=2)
                iu = torch.triu_indices(L, L, offset=B.MIN_SEP)
                pred = {(int(a), int(b)) for a, b, keep in zip(iu[0], iu[1], pred_mat[iu[0], iu[1]]) if keep > 0}
            else:
                pred = B.pairs_deployed(cm, 0.1)
            
            tp = len(pred & gold)
            fp = len(pred - gold)
            fn = len(gold - pred)
            f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            f1s.append(f)
            
    return float(np.mean(f1s)) if f1s else 0.0


def main():
    ap = argparse.ArgumentParser(description="Fine-tune LoRA DGRNA + EternaFold Physics + SHAPE Reactivity Fusion")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--decoder", type=str, default="pairs_deployed", choices=["pairs_deployed", "threshknot"])
    ap.add_argument("--split-file", default=os.path.join(HERE, "split_60_30_10_thr0.2.json"))
    ap.add_argument("--extra-train-file", default=os.path.join(HERE, "bprna_rfam_clean.json"))
    ap.add_argument("--dev-ids-file", default=os.path.join(HERE, "dev_clanheldout.json"))
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tlp.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = args.out or os.path.join(HERE, f"lora_shape_physics_dgrna_s{args.seed}.pt")

    print("[shape-train] Loading DGRNA 100M Mamba2 backbone...", flush=True)
    backbone, alphabet, embed_dim = load_dgrna(device)

    print(f"[shape-train] Injecting LoRA (r={args.lora_r}, alpha={args.lora_alpha}, all projection layers)...", flush=True)
    lora_params = inject_lora(backbone, r=args.lora_r, alpha=args.lora_alpha, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    probe = tpp.build_physics_shape_probe_head(in_dim=embed_dim).to(device)

    all_params = list(lora_params) + list(probe.parameters())
    print(f"[shape-train] Trainable parameters: {sum(p.numel() for p in all_params if p.requires_grad):,}", flush=True)

    train_rows, val_rows = tlp.load_dataset_records(args.split_file, args.extra_train_file, args.dev_ids_file, max_len=args.max_len)
    print(f"[shape-train] Train set: {len(train_rows)} seqs | Val set: {len(val_rows)} seqs (seed={args.seed})", flush=True)

    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss()
    batch_converter = alphabet.get_batch_converter()

    step = 0
    best_val_score = -1.0

    print("[shape-train] Starting LoRA + EternaFold Physics + SHAPE training loop...", flush=True)
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        backbone.train()
        probe.train()
        epoch_loss = 0.0

        t0 = time.time()
        for i, r in enumerate(train_rows):
            step += 1
            if step <= args.warmup_steps:
                lr_mult = step / float(args.warmup_steps)
                for param_group in opt.param_groups:
                    param_group['lr'] = args.lr * lr_mult

            opt.zero_grad()
            s = r["seq"]
            L = len(s)
            gold_pairs = {(a, b) for a, b in B.db_to_pairs(r["ss"]) if b - a >= B.MIN_SEP}
            tgt = torch.zeros((L, L), device=device, dtype=torch.float32)
            for a, b in gold_pairs:
                tgt[a, b] = 1.0
                tgt[b, a] = 1.0

            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + L].unsqueeze(0)  # (1, L, 768)
            
            # Load EternaFold BPP matrix (with Vienna fallback)
            ef_bpp = load_ef_bpp(r["id"], L, device, s=s)
            
            # Load 2D SHAPE reactivity matrix (if unavailable, fallback to zero)
            react = r.get("reactivity", [0.0] * L)
            R_shape = torch.from_numpy(psf.compute_shape_outer_product(react)).unsqueeze(0).to(device)
            
            logits = probe(h, ef_bpp, R_shape)[0]  # (L, L)

            sep_mask = torch.triu(torch.ones((L, L), device=device), diagonal=B.MIN_SEP)
            sep_mask = sep_mask + sep_mask.T
            loss = bce(logits[sep_mask > 0], tgt[sep_mask > 0])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

            epoch_loss += loss.item()

            if (i + 1) % 5000 == 0 or (i + 1) == len(train_rows):
                avg_l = epoch_loss / (i + 1)
                print(f"  [epoch {epoch}] {i+1}/{len(train_rows)} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

        val_score = eval_validation(backbone, alphabet, probe, val_rows, device, decoder_type=args.decoder)
        print(f"[epoch {epoch}] loss={epoch_loss/len(train_rows):.4f} val_macro_f1={val_score:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if val_score > best_val_score:
            best_val_score = val_score
            state = {
                "lora": lora_state_dict(backbone),
                "probe": probe.state_dict(),
                "val_score": val_score,
                "epoch": epoch,
                "seed": args.seed,
            }
            torch.save(state, out_path)
            meta = {
                "val_score": best_val_score,
                "epoch": epoch,
                "seed": args.seed,
            }
            with open(out_path + ".json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"[saved] LoRA + EternaFold + SHAPE model checkpoint -> {out_path} (best val {best_val_score:.4f})", flush=True)

    print(f"[complete] Training finished for seed {args.seed}. Best val macro-F1: {best_val_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
