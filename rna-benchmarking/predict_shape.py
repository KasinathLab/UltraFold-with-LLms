#!/usr/bin/env python3
"""predict_shape.py — Inference script to predict SHAPE reactivity for any RNA sequence.

Uses a trained ShapePredictorHead to generate per-nucleotide SHAPE reactivity profiles
from sequence alone. This replaces all-zero vectors in the gated fusion model.

USAGE:
    python predict_shape.py \
        --checkpoint shape_predictor.pt \
        --sequences input_seqs.json \
        --out predicted_shape.json

BACKBONE-AGNOSTIC: Replace the backbone loading section with your own model.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_shape_predictor import ShapePredictorHead


def predict_shape_for_sequence(seq, backbone, head, batch_converter, device):
    """Predict SHAPE reactivity for a single RNA sequence.

    Args:
        seq: RNA sequence string (A, C, G, U)
        backbone: Frozen RNA language model
        head: Trained ShapePredictorHead
        batch_converter: Tokenizer/batch converter for backbone
        device: torch device

    Returns:
        numpy array of shape (seq_len,) with predicted SHAPE reactivity
    """
    head.eval()
    with torch.no_grad():
        # ============================================================
        # >>> REPLACE THIS SECTION WITH YOUR BACKBONE <<<
        # ============================================================
        _, _, toks = batch_converter([("x", seq)])
        toks = toks.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(toks)
        h = out[0].float()[:, 1:-1, :]  # (1, L, embed_dim)
        # ============================================================

        pred = head(h)  # (1, L, 2)
        # Average DMS and 2A3 channels into a single reactivity score
        reactivity = pred[0, :, :].mean(dim=-1).cpu().numpy()  # (L,)
        reactivity = np.clip(reactivity, 0.0, 3.0)

    return reactivity


def predict_shape_batch(sequences, backbone, head, batch_converter, device):
    """Predict SHAPE reactivity for a batch of sequences.

    Args:
        sequences: dict of {seq_id: sequence_string}

    Returns:
        dict of {seq_id: [reactivity_values]}
    """
    results = {}
    head.eval()

    with torch.no_grad():
        for seq_id, seq in sequences.items():
            reactivity = predict_shape_for_sequence(seq, backbone, head, batch_converter, device)
            results[seq_id] = reactivity.tolist()

    return results


def main():
    ap = argparse.ArgumentParser(description="Predict SHAPE Reactivity From Sequence")
    ap.add_argument("--checkpoint", required=True, help="Path to trained shape_predictor.pt")
    ap.add_argument("--sequences", required=True, help="JSON file with sequences: [{id, sequence}, ...]")
    ap.add_argument("--out", default="predicted_shape.json", help="Output JSON with predicted reactivities")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================================================
    # >>> REPLACE THIS SECTION: Load YOUR frozen backbone <<<
    # ============================================================
    backbone = None       # YOUR_BACKBONE.load(device)
    batch_converter = None  # YOUR_TOKENIZER
    # ============================================================

    # Load trained SHAPE predictor head
    st = torch.load(args.checkpoint, map_location=device, weights_only=False)
    embed_dim = st.get("embed_dim", 768)
    head = ShapePredictorHead(embed_dim=embed_dim).to(device)
    head.load_state_dict(st["head"])
    head.eval()
    print(f"[shape-predict] Loaded predictor (embed_dim={embed_dim})", flush=True)

    # Load input sequences
    data = json.load(open(args.sequences))
    sequences = {}
    for r in data:
        seq = r.get("sequence", r.get("seq", "")).upper().replace("T", "U")
        sequences[r["id"]] = seq

    print(f"[shape-predict] Predicting SHAPE for {len(sequences)} sequences...", flush=True)
    results = predict_shape_batch(sequences, backbone, head, batch_converter, device)

    with open(args.out, "w") as f:
        json.dump(results, f)
    print(f"[shape-predict] Saved predictions to {args.out}", flush=True)


if __name__ == "__main__":
    main()
