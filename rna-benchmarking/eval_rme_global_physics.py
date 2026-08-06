#!/usr/bin/env python3
"""eval_rme_global_physics.py — Test Global Physics Matrix Slicing for Tiled Inference.

Precomputes the full-length (1,542 nt) EternaFold/Vienna BPP matrix once for the whole sequence,
and slices sub_ef_bpp = global_ef_bpp[:, start:end, start:end] for each 320 nt tile.
This ensures long-range domain physics context is preserved inside every window!
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
from dgrna_backbone import load_dgrna, _CACHE
from lora_dgrna import inject_lora
from train_dgrna_shape_gated import forward_dgrna_gated, load_ef_bpp

RME_DATA_DIR = os.path.join(HERE, "shape_benchmark", "data")


def load_rme_shape_file(shape_path, L):
    react = [0.0] * L
    if not os.path.exists(shape_path):
        return react
    with open(shape_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    idx = int(parts[0]) - 1
                    val = float(parts[1])
                    if 0 <= idx < L:
                        react[idx] = max(0.0, val)
                except ValueError:
                    continue
    return react


def run_tiled_gated_global_physics(s, react, r_id, backbone, reactivity_proj, gate_proj, batch_converter, probe, device, tile=320, step=160):
    L = len(s)
    # Compute GLOBAL BPP matrix across full length L once!
    global_ef_bpp = load_ef_bpp(r_id, L, device, s=s)

    if L <= tile:
        _, _, toks = batch_converter([("x", s)])
        toks = toks.to(device)
        h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, react, device)
        logits = probe(h, global_ef_bpp)
        cm = torch.sigmoid(logits[0]).cpu().numpy()
        return (cm + cm.T) / 2.0

    accum_cm = np.zeros((L, L), dtype=np.float32)
    count_cm = np.zeros((L, L), dtype=np.float32)

    for start in range(0, L, step):
        end = min(start + tile, L)
        sub_s = s[start:end]
        sub_r = react[start:end] if len(react) == L else [0.0] * len(sub_s)
        sub_L = len(sub_s)
        if sub_L < B.MIN_SEP + 1:
            break

        _, _, toks = batch_converter([("x", sub_s)])
        toks = toks.to(device)

        h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, sub_r, device)
        
        # SLICE the global BPP matrix for this window tile!
        sub_ef_bpp = global_ef_bpp[:, start:end, start:end]

        sub_logits = probe(h, sub_ef_bpp)
        sub_cm = torch.sigmoid(sub_logits[0]).cpu().numpy()

        accum_cm[start:end, start:end] += sub_cm
        count_cm[start:end, start:end] += 1.0

        if end == L:
            break

    count_cm[count_cm == 0] = 1.0
    cm = accum_cm / count_cm
    return (cm + cm.T) / 2.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=================================================================================", flush=True)
    print("   EVALUATING DGRNA GATED FUSION WITH GLOBAL PHYSICS MATRIX SLICING", flush=True)
    print("=================================================================================", flush=True)

    mol_dirs = [d for d in os.listdir(RME_DATA_DIR) if os.path.isdir(os.path.join(RME_DATA_DIR, d))]
    mol_dirs.sort()

    mols = []
    for d in mol_dirs:
        gold_path = os.path.join(RME_DATA_DIR, d, "gold.json")
        shape_path = os.path.join(RME_DATA_DIR, d, f"{d}.shape")
        if os.path.exists(gold_path):
            gold_info = json.load(open(gold_path))
            seq = C._norm(gold_info["sequence"])
            pairs = set(tuple(p) for p in gold_info["pairs"])
            react = load_rme_shape_file(shape_path, len(seq))
            mols.append({
                "id": d,
                "name": gold_info.get("reference_note", d),
                "seq": seq,
                "pairs": pairs,
                "react": react,
                "len": len(seq),
                "kind": gold_info.get("reactivity_kind", "SHAPE")
            })

    ckpt_path = os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt")
    _CACHE.clear()
    backbone, alphabet, embed_dim = load_dgrna(device)
    inject_lora(backbone, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    
    reactivity_proj = nn.Linear(1, embed_dim).to(device)
    gate_proj = nn.Linear(embed_dim * 2, embed_dim).to(device)
    probe = tpp.build_physics_probe_head(in_dim=embed_dim).to(device)

    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    probe.load_state_dict(st["model"], strict=True)
    reactivity_proj.load_state_dict(st["reactivity_proj"], strict=True)
    gate_proj.load_state_dict(st["gate_proj"], strict=True)
    if "lora" in st:
        for name, param in backbone.named_parameters():
            if name in st["lora"]:
                param.data.copy_(st["lora"][name])

    backbone.eval()
    reactivity_proj.eval()
    gate_proj.eval()
    probe.eval()
    bc = alphabet.get_batch_converter()

    f1s = []
    print(f"\n{'Molecule ID':<15} | {'Length':<8} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<9}")
    print("-" * 65)

    with torch.no_grad():
        for m in mols:
            cm = run_tiled_gated_global_physics(m["seq"], m["react"], m["id"], backbone, reactivity_proj, gate_proj, bc, probe, device)
            pred_pairs = B.pairs_deployed(cm, 0.1)
            gold = m["pairs"]
            tp = len(pred_pairs & gold); fp = len(pred_pairs - gold); fn = len(gold - pred_pairs)
            prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            print(f"{m['id']:<15} | {m['len']:<8} | {prec:<10.4f} | {rec:<10.4f} | {f1:<9.4f}")

    print("=" * 65)
    print(f"OVERALL MEAN MACRO-F1: {np.mean(f1s):.4f}")
    print("=" * 65)

if __name__ == "__main__":
    main()