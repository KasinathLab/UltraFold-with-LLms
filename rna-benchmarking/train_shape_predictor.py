#!/usr/bin/env python3
"""train_shape_predictor.py — Train a neural SHAPE reactivity predictor on Ribonanza data.

This trains a lightweight 1D ConvNet head on top of a frozen RNA backbone to predict
per-nucleotide SHAPE/DMS reactivity from sequence alone.

At inference time, this gives every RNA sequence a predicted SHAPE profile,
so the gated fusion model always has meaningful reactivity input (never all-zeros).

USAGE:
    # Step 1: Download train_data.csv from Kaggle Ribonanza competition
    # Step 2: Train the predictor
    python train_shape_predictor.py \
        --ribonanza-csv /path/to/train_data.csv \
        --epochs 10 \
        --lr 1e-3 \
        --out shape_predictor.pt

BACKBONE-AGNOSTIC: Replace the backbone loading section with your own model.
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
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ============================================================
# SHAPE Predictor Head (backbone-agnostic)
# ============================================================

class ShapePredictorHead(nn.Module):
    """1D ConvNet head that predicts per-nucleotide SHAPE reactivity from backbone embeddings.

    Input:  (batch, seq_len, embed_dim)  — frozen backbone output
    Output: (batch, seq_len, 2)          — predicted [DMS_reactivity, 2A3_reactivity]
    """

    def __init__(self, embed_dim=768, hidden=256, num_layers=4, dropout=0.1):
        super().__init__()
        layers = []
        in_ch = embed_dim
        for i in range(num_layers):
            out_ch = hidden if i < num_layers - 1 else hidden
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=9, padding=4),
                nn.GELU(),
                nn.BatchNorm1d(out_ch),
                nn.Dropout(dropout),
            ])
            in_ch = out_ch
        self.convs = nn.Sequential(*layers)
        self.proj = nn.Linear(hidden, 2)  # 2 channels: DMS and 2A3

    def forward(self, h):
        """h: (batch, seq_len, embed_dim) -> (batch, seq_len, 2)"""
        x = h.transpose(1, 2)  # (batch, embed_dim, seq_len)
        x = self.convs(x)       # (batch, hidden, seq_len)
        x = x.transpose(1, 2)   # (batch, seq_len, hidden)
        return self.proj(x)      # (batch, seq_len, 2)


# ============================================================
# Ribonanza Dataset Loader
# ============================================================

class RibonanzaDataset(Dataset):
    """Loads Ribonanza train_data.csv for SHAPE/DMS reactivity prediction.

    Each row has:
      - sequence: RNA sequence string
      - reactivity_DMS_*: per-nucleotide DMS reactivity values
      - reactivity_2A3_*: per-nucleotide 2A3 reactivity values
      - SN_filter: signal-to-noise filter (1 = high quality)
    """

    def __init__(self, csv_path, max_len=256, snr_filter=True):
        import pandas as pd
        print(f"[ribonanza] Loading {csv_path}...", flush=True)
        df = pd.read_csv(csv_path)

        # Filter for high SNR sequences
        if snr_filter and "SN_filter" in df.columns:
            df = df[df["SN_filter"] == 1]
            print(f"[ribonanza] After SNR filter: {len(df)} sequences", flush=True)

        self.sequences = []
        self.reactivities = []

        # Find reactivity columns
        dms_cols = sorted([c for c in df.columns if c.startswith("reactivity_DMS_")])
        a3_cols = sorted([c for c in df.columns if c.startswith("reactivity_2A3_")])

        if not dms_cols:
            # Alternative column format: reactivity_0001, reactivity_0002, ...
            react_cols = sorted([c for c in df.columns if c.startswith("reactivity_") and not c.startswith("reactivity_error")])
            print(f"[ribonanza] Found {len(react_cols)} reactivity columns (single-channel format)", flush=True)

            for _, row in df.iterrows():
                seq = str(row.get("sequence", "")).upper().replace("T", "U")
                if len(seq) > max_len or len(seq) < 10:
                    continue
                react = np.array([row[c] for c in react_cols[:len(seq)]], dtype=np.float32)
                react = np.nan_to_num(react, nan=0.0)
                react = np.clip(react, -1.0, 5.0)
                self.sequences.append(seq)
                # Store as single channel, duplicated for 2-channel output
                self.reactivities.append(np.stack([react, react], axis=-1))
        else:
            print(f"[ribonanza] Found {len(dms_cols)} DMS + {len(a3_cols)} 2A3 reactivity columns", flush=True)
            for _, row in df.iterrows():
                seq = str(row.get("sequence", "")).upper().replace("T", "U")
                if len(seq) > max_len or len(seq) < 10:
                    continue
                dms = np.array([row[c] for c in dms_cols[:len(seq)]], dtype=np.float32)
                a3 = np.array([row[c] for c in a3_cols[:len(seq)]], dtype=np.float32)
                dms = np.nan_to_num(dms, nan=0.0)
                a3 = np.nan_to_num(a3, nan=0.0)
                dms = np.clip(dms, -1.0, 5.0)
                a3 = np.clip(a3, -1.0, 5.0)
                self.sequences.append(seq)
                self.reactivities.append(np.stack([dms, a3], axis=-1))

        print(f"[ribonanza] Loaded {len(self.sequences)} sequences (max_len={max_len})", flush=True)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.reactivities[idx]


# ============================================================
# Training Loop
# ============================================================

def collate_fn(batch):
    """Collate variable-length sequences into padded batch."""
    seqs, reacts = zip(*batch)
    max_len = max(len(s) for s in seqs)
    padded_reacts = np.zeros((len(seqs), max_len, 2), dtype=np.float32)
    masks = np.zeros((len(seqs), max_len), dtype=np.float32)
    for i, (s, r) in enumerate(zip(seqs, reacts)):
        L = len(s)
        padded_reacts[i, :L] = r[:L]
        masks[i, :L] = 1.0
    return list(seqs), torch.from_numpy(padded_reacts), torch.from_numpy(masks)


def train_epoch(backbone, head, dataloader, optimizer, device, batch_converter=None):
    """Train one epoch of the SHAPE predictor."""
    head.train()
    total_loss = 0.0
    n_batches = 0

    for seqs, react_targets, masks in dataloader:
        react_targets = react_targets.to(device)
        masks = masks.to(device)

        # ============================================================
        # >>> REPLACE THIS SECTION WITH YOUR BACKBONE <<<
        # Get embeddings from your frozen backbone
        # Expected output: h with shape (batch, seq_len, embed_dim)
        # ============================================================
        with torch.no_grad():
            # Example for DGRNA:
            batch_data = [(f"seq_{i}", s) for i, s in enumerate(seqs)]
            _, _, toks = batch_converter(batch_data)
            toks = toks.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            # Strip [cls] and [eos] tokens, get per-residue embeddings
            h = out[0].float()[:, 1:-1, :]  # (batch, seq_len, 768)
        # ============================================================

        # Predict SHAPE reactivity
        pred = head(h)  # (batch, seq_len, 2)

        # Masked MSE loss (only compute loss on non-padded positions)
        loss = ((pred - react_targets) ** 2 * masks.unsqueeze(-1)).sum() / (masks.sum() * 2 + 1e-8)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    ap = argparse.ArgumentParser(description="Train SHAPE Reactivity Predictor on Ribonanza Data")
    ap.add_argument("--ribonanza-csv", required=True, help="Path to Ribonanza train_data.csv")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--embed-dim", type=int, default=768, help="Backbone embedding dimension")
    ap.add_argument("--out", default="shape_predictor.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================================================
    # >>> REPLACE THIS SECTION: Load YOUR frozen backbone <<<
    # ============================================================
    # Example for DGRNA:
    # from dgrna_backbone import load_dgrna
    # backbone, alphabet, embed_dim = load_dgrna(device)
    # backbone.eval()
    # batch_converter = alphabet.get_batch_converter()
    #
    # For your model, load it here and set embed_dim accordingly:
    backbone = None       # YOUR_BACKBONE.load(device)
    batch_converter = None  # YOUR_TOKENIZER
    embed_dim = args.embed_dim
    print(f"[shape-predictor] Using embed_dim={embed_dim}", flush=True)
    # ============================================================

    # Load Ribonanza dataset
    dataset = RibonanzaDataset(args.ribonanza_csv, max_len=args.max_len)
    n_val = int(len(dataset) * 0.05)
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=2, pin_memory=True)

    # Build SHAPE predictor head
    head = ShapePredictorHead(embed_dim=embed_dim).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    print(f"[shape-predictor] Head parameters: {sum(p.numel() for p in head.parameters()):,}", flush=True)

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss = train_epoch(backbone, head, train_loader, optimizer, device, batch_converter)

        # Validation
        head.eval()
        val_loss = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for seqs, react_targets, masks in val_loader:
                react_targets = react_targets.to(device)
                masks = masks.to(device)
                # Same backbone forward pass as training (replace with your backbone)
                batch_data = [(f"seq_{i}", s) for i, s in enumerate(seqs)]
                _, _, toks = batch_converter(batch_data)
                toks = toks.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = backbone(toks)
                h = out[0].float()[:, 1:-1, :]
                pred = head(h)
                loss = ((pred - react_targets) ** 2 * masks.unsqueeze(-1)).sum() / (masks.sum() * 2 + 1e-8)
                val_loss += loss.item()
                n_val_batches += 1
        val_loss /= max(n_val_batches, 1)

        dt = time.time() - t0
        print(f"[epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} ({dt:.1f}s)", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"head": head.state_dict(), "embed_dim": embed_dim}, args.out)
            print(f"[saved] {args.out} (best val_loss={best_val_loss:.4f})", flush=True)

    print(f"[done] Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
