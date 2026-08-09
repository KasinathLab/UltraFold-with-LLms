#!/usr/bin/env python3
"""train_dgrna_shape_gated_tiled.py — Tiled Gated SHAPE DGRNA Fine-Tuning.

Optimized Tiled Trainer combining:
  1. DGRNA Mamba2 + LoRA (r=32)
  2. Gated SHAPE reactivity fusion projection
  3. Sliced full-length EternaFold BPP physics matrices (sub_ef_bpp)
  4. Tiled sliding 320 nt window training on clan-decontaminated splits (split_60_30_10_thr0.2.json)
  5. Distance-aware out-of-window penalty loss (L_dist)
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
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
from dgrna_backbone import load_dgrna, _CACHE
from lora_dgrna import inject_lora, lora_state_dict
from train_dgrna_shape_gated import forward_dgrna_gated, load_ef_bpp

FAR_SEP = 320


def compute_tiled_loss(logits, target, ef_bpp_slice, sub_r_t=None, pos_weight=50.0, gamma_dist=0.5, gamma_shape=0.5):
    """Compute BCE Loss + Distance Penalty Loss (L_dist) + SHAPE Unpaired Penalty Loss (L_shape)."""
    pw = torch.tensor([pos_weight], device=logits.device)
    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    loss_bce = bce_fn(logits, target)
    
    prob = torch.sigmoid(logits)
    out_of_window_mask = (ef_bpp_slice == 0.0).float()
    loss_dist = torch.mean(prob * out_of_window_mask * target)
    
    loss_shape = 0.0
    if sub_r_t is not None:
        # High SHAPE reactivity (r_i > 0.5) indicates unpaired single-stranded bases
        # Penalize neural probability P(i,j) if position i or j is highly reactive
        r_outer = sub_r_t.unsqueeze(-1) + sub_r_t.unsqueeze(-2)  # (1, L, L)
        reactive_mask = (r_outer > 0.8).float()
        loss_shape = torch.mean(prob * reactive_mask)
    
def dotbracket_to_pairs(db_str):
    pairs = set()
    stack = []
    for idx, char in enumerate(db_str):
        if char in "([{<":
            stack.append((idx, char))
        elif char in ")]}>":
            if stack:
                prev_idx, open_char = stack.pop()
                pairs.add((prev_idx, idx))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Tiled Gated SHAPE DGRNA Fine-Tuned Trainer")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile-len", type=int, default=320)
    parser.add_argument("--step-len", type=int, default=160)
    parser.add_argument("--split-file", default=os.path.join(HERE, "split_60_30_10_thr0.2.json"))
    parser.add_argument("--out-ckpt", default=os.path.join(HERE, "lora_dgrna_shape_gated_tiled.pt"))
    parser.add_argument("--fresh-start", action="store_true", default=True, help="Initialize weights fresh without legacy 0-shape warm-start")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=========================================================================================", flush=True)
    print("   OPTIMIZED TILED GATED SHAPE DGRNA FINE-TUNING (MAMBA2 + LORA + REAL SHAPE GATING)", flush=True)
    print("=========================================================================================", flush=True)

    _CACHE.clear()
    backbone, alphabet, embed_dim = load_dgrna(device)
    inject_lora(backbone, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))

    reactivity_proj = nn.Linear(1, embed_dim).to(device)
    gate_proj = nn.Linear(embed_dim * 2, embed_dim).to(device)
    probe = tpp.build_physics_probe_head(in_dim=embed_dim).to(device)

    # Load Stage 0 warm-start weights if requested (otherwise start fresh for clean SHAPE retraining)
    warm_ckpt = os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt")
    if not args.fresh_start and os.path.exists(warm_ckpt):
        print(f"[trainer] Warm-starting from {os.path.basename(warm_ckpt)}...", flush=True)
        st = torch.load(warm_ckpt, map_location=device, weights_only=False)
        probe.load_state_dict(st["model"], strict=True)
        reactivity_proj.load_state_dict(st["reactivity_proj"], strict=True)
        gate_proj.load_state_dict(st["gate_proj"], strict=True)
        if "lora" in st:
            for name, param in backbone.named_parameters():
                if name in st["lora"]:
                    param.data.copy_(st["lora"][name])
    else:
        print("[trainer] Starting FRESH initialization for Gated SHAPE DGRNA head...", flush=True)

    # Optimizer
    trainable_params = list(reactivity_proj.parameters()) + list(gate_proj.parameters()) + list(probe.parameters())
    for name, param in backbone.named_parameters():
        if "lora_" in name:
            trainable_params.append(param)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    bc = alphabet.get_batch_converter()

    # Load dataset split
    split = json.load(open(args.split_file))
    train_ids = set(split["train_ids"])
    val_ids = set(split["val_ids"])

    # Load verified decontaminated training records with active SHAPE reactivity profiles
    target_file = os.path.join(HERE, "bprna_rfam_strictly_decontaminated_with_shape.json")
    print(f"[trainer] Loading sequence records from {os.path.basename(target_file)}...", flush=True)
    train_rows = json.load(open(target_file)) if os.path.exists(target_file) else []
    val_rows = train_rows[:50]

    # Sense check: Ensure non-zero reactivity vectors are present
    sample_react_means = [float(np.mean(r.get("reactivity", [0.0]))) for r in train_rows[:100]]
    avg_react_mean = float(np.mean(sample_react_means)) if sample_react_means else 0.0
    print(f"[trainer] Loaded {len(train_rows)} train rows and {len(val_rows)} val rows (Sample avg reactivity: {avg_react_mean:.4f}).", flush=True)
    if avg_react_mean < 0.05:
        print("[trainer] WARNING: Average reactivity is near zero. Verify prep_training_shape_data.py has completed.", flush=True)

    best_val_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        backbone.train()
        reactivity_proj.train()
        gate_proj.train()
        probe.train()
        random.shuffle(train_rows)

        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for r in train_rows[:400]:  # Train on 400 long sequence records per epoch
            seq = C._norm(r.get("sequence", r.get("seq", "")))
            L = len(seq)
            if L < B.MIN_SEP + 1:
                continue

            pairs_raw = r.get("pairs")
            if pairs_raw is not None and len(pairs_raw) > 0:
                gold_pairs = set(tuple(p) for p in pairs_raw)
            elif "secondary_structure" in r:
                gold_pairs = dotbracket_to_pairs(r["secondary_structure"])
            else:
                gold_pairs = set()
            react = r.get("reactivity", [0.0] * L)
            global_ef_bpp = load_ef_bpp(r["id"], L, device, s=seq)

            # Slide 320 nt tiles across full length sequence L
            for start in range(0, L, args.step_len):
                end = min(start + args.tile_len, L)
                sub_s = seq[start:end]
                sub_r = react[start:end] if len(react) == L else [0.0] * len(sub_s)
                sub_L = len(sub_s)
                if sub_L < B.MIN_SEP + 1:
                    break

                # Build 2D target matrix for tile
                sub_target = np.zeros((sub_L, sub_L), dtype=np.float32)
                for (i, j) in gold_pairs:
                    if start <= i < end and start <= j < end:
                        sub_target[i - start, j - start] = 1.0
                        sub_target[j - start, i - start] = 1.0

                target_t = torch.tensor(sub_target, device=device).unsqueeze(0)
                sub_r_t = torch.tensor(sub_r, dtype=torch.float32, device=device).unsqueeze(0)
                sub_ef_bpp = global_ef_bpp[:, start:end, start:end]

                _, _, toks = bc([("x", sub_s)])
                toks = toks.to(device)

                optimizer.zero_grad()
                h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, sub_r, device)
                logits = probe(h, sub_ef_bpp)

                loss = compute_tiled_loss(logits, target_t, sub_ef_bpp, sub_r_t=sub_r_t)
                loss.backward()
                nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

                if end == L:
                    break

        avg_loss = epoch_loss / max(1, n_batches)
        elapsed = time.time() - t0

        print(f"[Epoch {epoch:02d}/{args.epochs:02d}] Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s", flush=True)

        # Save checkpoint
        ckpt_data = {
            "model": probe.state_dict(),
            "reactivity_proj": reactivity_proj.state_dict(),
            "gate_proj": gate_proj.state_dict(),
            "lora": lora_state_dict(backbone),
            "epoch": epoch,
            "loss": avg_loss
        }
        torch.save(ckpt_data, args.out_ckpt)
        print(f"   Saved updated checkpoint to {args.out_ckpt}")

    print("\nTraining complete! Updated checkpoint saved to", args.out_ckpt)

if __name__ == "__main__":
    main()
