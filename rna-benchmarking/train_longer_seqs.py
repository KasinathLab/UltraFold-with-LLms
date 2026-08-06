#!/usr/bin/env python3
"""train_longer_seqs.py — Training script with configurable max_len for longer sequences.

The key insight: training with max_len=320 but testing on sequences up to 600 nt
forces the model to use sliding-window tiling at test time, which drops accuracy.
Training on full-length sequences eliminates this gap.

This script is a template showing exactly what to change to train on longer sequences.
Replace the backbone section with your own model.

USAGE:
    # Train with max_len=512 (uses more GPU memory but better accuracy on 320-600 nt sequences)
    python train_longer_seqs.py --max-len 512 --epochs 6 --lr 2e-4

    # Train with max_len=600 (covers entire Short/Med tier without tiling)
    python train_longer_seqs.py --max-len 600 --epochs 6 --lr 1e-4

BACKBONE-AGNOSTIC: Replace the backbone loading and forward pass with your own model.

IMPORTANT NOTES ON GPU MEMORY:
    - max_len=320: ~4 GB VRAM per sequence (baseline)
    - max_len=512: ~10 GB VRAM per sequence (2.5x more)
    - max_len=600: ~14 GB VRAM per sequence (3.5x more)

    If you run out of memory, use gradient accumulation (shown below).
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


# ============================================================
# GPU Memory Management
# ============================================================

def estimate_vram_mb(seq_len, embed_dim=768):
    """Estimate peak VRAM usage for a single sequence in MB.

    The 2D probe head creates an (L, L) contact map, which dominates memory.
    """
    contact_map_mb = (seq_len * seq_len * 4) / (1024 * 1024)  # float32
    embedding_mb = (seq_len * embed_dim * 4) / (1024 * 1024)
    # Rough estimate including gradients and intermediate activations
    total_mb = (contact_map_mb + embedding_mb) * 6  # ~6x for backward pass
    return total_mb


# ============================================================
# Gradient Accumulation Wrapper
# ============================================================

class GradientAccumulator:
    """Accumulate gradients over multiple sequences before taking an optimizer step.

    This lets you train on longer sequences without running out of GPU memory.
    Instead of processing 1 long sequence and updating weights, you process
    N shorter chunks and average the gradients before updating.

    Usage:
        accum = GradientAccumulator(optimizer, accumulation_steps=4)

        for seq in dataset:
            loss = compute_loss(seq)
            accum.step(loss)  # Only calls optimizer.step() every 4 calls
    """

    def __init__(self, optimizer, accumulation_steps=4, max_grad_norm=1.0):
        self.optimizer = optimizer
        self.accumulation_steps = accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.current_step = 0

    def step(self, loss, parameters):
        """Accumulate gradient from loss. Step optimizer every N calls."""
        scaled_loss = loss / self.accumulation_steps
        scaled_loss.backward()
        self.current_step += 1

        if self.current_step >= self.accumulation_steps:
            torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.current_step = 0
            return True  # Optimizer stepped
        return False  # Still accumulating


# ============================================================
# Training Template
# ============================================================

def load_dataset_records(split_file, extra_file, dev_ids_file, max_len=512):
    """Load train and val records, allowing longer sequences.

    This is the ONLY change from the original training script:
    max_len is increased from 320 to 512 or 600.
    """
    rows = []

    # Load bpRNA/RFAM clean data
    if extra_file and os.path.exists(extra_file):
        extra = json.load(open(extra_file))
        for r in extra:
            seq = r.get("sequence", r.get("seq", "")).upper().replace("T", "U")
            if len(seq) <= max_len and len(seq) >= 10:
                rows.append({
                    "id": r["id"],
                    "seq": seq,
                    "ss": r["secondary_structure"],
                    "reactivity": r.get("reactivity", [0.0] * len(seq))
                })

    # Load long RNAs (these are critical for Long/XL tier performance)
    long_clean = os.path.join(HERE, "long_rnas_clean.json")
    if os.path.exists(long_clean):
        longs = json.load(open(long_clean))
        for r in longs:
            seq = r.get("sequence", r.get("seq", "")).upper().replace("T", "U")
            if len(seq) <= max_len and len(seq) >= 10:
                rows.append({
                    "id": r["id"],
                    "seq": seq,
                    "ss": r.get("secondary_structure", r.get("ss", "")),
                    "reactivity": r.get("reactivity", [0.0] * len(seq))
                })

    # Split into train and val using dev_clanheldout.json
    dev_ids = set()
    if dev_ids_file and os.path.exists(dev_ids_file):
        dev_ids = set(json.load(open(dev_ids_file)).get("val_ids", []))

    train_rows = [r for r in rows if r["id"] not in dev_ids]
    val_rows = [r for r in rows if r["id"] in dev_ids]

    # Print length distribution
    lengths = [len(r["seq"]) for r in train_rows]
    if lengths:
        print(f"[data] Train sequence length distribution:", flush=True)
        print(f"       min={min(lengths)}, max={max(lengths)}, mean={np.mean(lengths):.0f}", flush=True)
        for bucket in [100, 200, 300, 400, 500, 600]:
            count = sum(1 for l in lengths if l <= bucket)
            print(f"       <= {bucket} nt: {count} ({100*count/len(lengths):.1f}%)", flush=True)

    return train_rows, val_rows


def main():
    ap = argparse.ArgumentParser(description="Train with Longer Sequences")
    ap.add_argument("--max-len", type=int, default=512, help="Maximum sequence length (320, 512, or 600)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (increase if OOM)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-file", default=os.path.join(HERE, "split_60_30_10_thr0.2.json"))
    ap.add_argument("--extra-train-file", default=os.path.join(HERE, "bprna_rfam_clean.json"))
    ap.add_argument("--dev-ids-file", default=os.path.join(HERE, "dev_clanheldout.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = args.out or os.path.join(HERE, f"longer_seq_s{args.seed}.pt")

    # Estimate VRAM requirements
    vram_est = estimate_vram_mb(args.max_len)
    print(f"[config] max_len={args.max_len}, estimated peak VRAM per seq: ~{vram_est:.0f} MB", flush=True)
    if vram_est > 12000:
        print(f"[warning] High VRAM usage! Consider --grad-accum 4 if you run out of memory.", flush=True)

    # Load dataset with longer sequences
    train_rows, val_rows = load_dataset_records(
        args.split_file, args.extra_train_file, args.dev_ids_file,
        max_len=args.max_len
    )
    print(f"[data] Train: {len(train_rows)} seqs | Val: {len(val_rows)} seqs", flush=True)

    # ============================================================
    # >>> REPLACE THIS SECTION: Load YOUR backbone + probe <<<
    # ============================================================
    #
    # backbone = YOUR_BACKBONE.load(device)
    # probe = YOUR_PROBE_HEAD(embed_dim).to(device)
    # optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr)
    #
    # The rest of the training loop is identical to your existing code,
    # just with longer sequences now included in train_rows.
    # ============================================================

    print(f"\n[template] This is a TEMPLATE script.", flush=True)
    print(f"[template] Replace the backbone section above with your model.", flush=True)
    print(f"[template] The key change is: max_len={args.max_len} instead of 320.", flush=True)
    print(f"[template] Your training loop stays exactly the same!", flush=True)

    # If using gradient accumulation for memory savings:
    if args.grad_accum > 1:
        print(f"\n[gradient-accum] Using {args.grad_accum}-step gradient accumulation.", flush=True)
        print(f"[gradient-accum] Effective batch size = {args.grad_accum} sequences.", flush=True)
        # accum = GradientAccumulator(optimizer, accumulation_steps=args.grad_accum)
        # In your loop: accum.step(loss, all_params) instead of loss.backward(); optimizer.step()


if __name__ == "__main__":
    main()
