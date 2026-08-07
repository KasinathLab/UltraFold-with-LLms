#!/usr/bin/env python3
"""train_dgrna_shape_gated.py — Retraining DGRNA with Gated SHAPE Reactivity Fusion + EternaFold Physics.

Uses a learnable sigmoid gate to dynamically weight SHAPE reactivity embeddings against sequence embeddings:
  gate = sigmoid(gate_proj([tok_emb; r_emb]))
  inputs_embeds = tok_emb + gate * r_emb
"""

import os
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

EF_DIR = os.path.join(HERE, "data_bpp_eternafold")


def load_ef_bpp(seq_id: str, L: int, device: torch.device, s: str = "") -> torch.Tensor:
    """Load pre-computed EternaFold BPP matrix for sequence ID with Vienna fallback."""
    ef_path = os.path.join(EF_DIR, f"{seq_id}.npy")
    if os.path.exists(ef_path):
        mat = np.load(ef_path).astype(np.float32)
        if mat.shape == (L, L):
            return torch.from_numpy(mat).unsqueeze(0).to(device)
    if s:
        return torch.from_numpy(tpp.pf.bpp_matrix(s, backend="vienna")).unsqueeze(0).to(device)
    return torch.zeros((1, L, L), device=device, dtype=torch.float32)


def forward_dgrna_gated(model, reactivity_proj, gate_proj, toks, react_vec, device):
    """Run DGRNA forward pass with Gated SHAPE reactivity fusion."""
    L = toks.shape[1] - 2  # Strip [cls] and [eos]
    
    clean_react = np.nan_to_num(react_vec, nan=0.0, posinf=3.0, neginf=0.0)
    clean_react = np.clip(clean_react, 0.0, 3.0)
    
    full_r = [0.0] + list(clean_react) + [0.0]
    r_tensor = torch.tensor(full_r, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(-1)  # (1, L+2, 1)
    
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        r_emb = reactivity_proj(r_tensor)  # (1, L+2, 768)
        tok_emb = model.backbone.embedding(toks)  # (1, L+2, 768)
        
        # Gated fusion
        cat_emb = torch.cat([tok_emb, r_emb], dim=-1)  # (1, L+2, 1536)
        gate = torch.sigmoid(gate_proj(cat_emb))  # (1, L+2, 768)
        inputs_embeds = tok_emb + gate * r_emb
        
        out = model(toks, inputs_embeds=inputs_embeds)
        
    h = out[0].float()[1:1 + L].unsqueeze(0)  # (1, L, 768)
    return h


def eval_validation(model, reactivity_proj, gate_proj, alphabet, probe, val_rows, device):
    """Evaluate validation macro-F1 utilizing Gated SHAPE DGRNA embeddings + EternaFold BPP."""
    model.eval()
    reactivity_proj.eval()
    gate_proj.eval()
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
            react = r.get("reactivity", [0.0] * L)
            
            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)
            
            h = forward_dgrna_gated(model, reactivity_proj, gate_proj, toks, react, device)
            ef_bpp = load_ef_bpp(r["id"], L, device, s=s)
            
            logits = probe(h, ef_bpp)  # (1, L, L)
            cm = torch.sigmoid(logits[0]).cpu().numpy()
            cm = (cm + cm.T) / 2.0
            pred = B.pairs_deployed(cm, 0.1)
            
            tp = len(pred & gold)
            fp = len(pred - gold)
            fn = len(gold - pred)
            f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            f1s.append(f)
            
    return float(np.mean(f1s)) if f1s else 0.0


def main():
    ap = argparse.ArgumentParser(description="Retrain DGRNA with Gated 1D SHAPE Reactivity Input + EternaFold Physics")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--split-file", default=os.path.join(HERE, "split_60_30_10_thr0.2.json"))
    extra_shape = os.path.join(HERE, "bprna_rfam_clean_with_shape.json")
    extra_clean = os.path.join(HERE, "bprna_rfam_clean.json")
    ap.add_argument("--extra-train-file", default=extra_shape if os.path.exists(extra_shape) else extra_clean)
    ap.add_argument("--dev-ids-file", default=os.path.join(HERE, "dev_clanheldout.json"))
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tlp.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = args.out or os.path.join(HERE, f"lora_dgrna_shape_gated_s{args.seed}.pt")

    print("[gated-shape-train] Loading DGRNA 100M Mamba2 backbone...", flush=True)
    backbone, alphabet, embed_dim = load_dgrna(device)

    print(f"[gated-shape-train] Injecting LoRA (r={args.lora_r}, alpha={args.lora_alpha})...", flush=True)
    lora_params = inject_lora(backbone, r=args.lora_r, alpha=args.lora_alpha, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    
    reactivity_proj = nn.Linear(1, embed_dim).to(device)
    gate_proj = nn.Linear(embed_dim * 2, embed_dim).to(device)
    probe = tpp.build_physics_probe_head(in_dim=embed_dim).to(device)

    all_params = list(lora_params) + list(reactivity_proj.parameters()) + list(gate_proj.parameters()) + list(probe.parameters())
    print(f"[gated-shape-train] Trainable parameters: {sum(p.numel() for p in all_params if p.requires_grad):,}", flush=True)

    train_rows, val_rows = tlp.load_dataset_records(args.split_file, args.extra_train_file, args.dev_ids_file, max_len=args.max_len)
    print(f"[gated-shape-train] Train set: {len(train_rows)} seqs | Val set: {len(val_rows)} seqs (seed={args.seed})", flush=True)

    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss()
    batch_converter = alphabet.get_batch_converter()

    step = 0
    best_val_score = -1.0

    print("[gated-shape-train] Starting Gated SHAPE-in-Backbone training loop...", flush=True)
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        backbone.train()
        reactivity_proj.train()
        gate_proj.train()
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
            react = r.get("reactivity", [0.0] * L)
            
            gold_pairs = {(a, b) for a, b in B.db_to_pairs(r["ss"]) if b - a >= B.MIN_SEP}
            tgt = torch.zeros((L, L), device=device, dtype=torch.float32)
            for a, b in gold_pairs:
                tgt[a, b] = 1.0
                tgt[b, a] = 1.0

            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)

            h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, react, device)
            ef_bpp = load_ef_bpp(r["id"], L, device, s=s)
            
            logits = probe(h, ef_bpp)  # (1, L, L)
            loss = bce(logits[0], tgt)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 0.5)
            opt.step()

            epoch_loss += loss.item()

            if (i + 1) % 5000 == 0 or (i + 1) == len(train_rows):
                dt = time.time() - t0
                print(f"  [epoch {epoch}] {i+1}/{len(train_rows)} loss={loss.item():.4f} ({dt:.1f}s)", flush=True)

        avg_loss = epoch_loss / len(train_rows)
        val_f1 = eval_validation(backbone, reactivity_proj, gate_proj, alphabet, probe, val_rows, device)
        dt_ep = time.time() - t0
        print(f"[epoch {epoch}] loss={avg_loss:.4f} val_macro_f1={val_f1:.4f} ({dt_ep:.1f}s)", flush=True)

        if val_f1 > best_val_score:
            best_val_score = val_f1
            torch.save({
                "model": probe.state_dict(),
                "reactivity_proj": reactivity_proj.state_dict(),
                "gate_proj": gate_proj.state_dict(),
                "lora": lora_state_dict(backbone),
                "val_macro_f1": val_f1,
                "epoch": epoch
            }, out_path)
            print(f"[saved] Checkpoint -> {out_path} (best val {best_val_score:.4f})", flush=True)

    print(f"[done] Training complete. Best Val Macro-F1 = {best_val_score:.4f}", flush=True)

if __name__ == "__main__":
    main()
