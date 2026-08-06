#!/usr/bin/env python3
"""eval_rme_benchmark.py — Final Held-Out Benchmark on Real Experimental SHAPE/DMS Data.

Evaluates models on the RME Gold-Standard Benchmark Suite (shape_benchmark/data/),
where EVERY sequence has real wet-lab chemical mapping data (.shape / .map)
and crystal/NMR ground-truth 2D secondary structures (gold.json).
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
    """Load real wet-lab SHAPE reactivity values from .shape file."""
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


def run_tiled_gated_rme(s, react, r_id, backbone, reactivity_proj, gate_proj, batch_converter, probe, device, tile=320, step=160):
    L = len(s)
    if L <= tile:
        _, _, toks = batch_converter([("x", s)])
        toks = toks.to(device)
        h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, react, device)
        ef_bpp = load_ef_bpp(r_id, L, device, s=s)
        logits = probe(h, ef_bpp)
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
        ef_bpp = load_ef_bpp(r_id, sub_L, device, s=sub_s)
        
        sub_logits = probe(h, ef_bpp)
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
    print("   FINAL TEST BENCHMARK: REAL WET-LAB EXPERIMENTAL SHAPE DATASET (RME PANEL)", flush=True)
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
                "family": gold_info.get("family", d),
                "seq": seq,
                "pairs": pairs,
                "react": react,
                "len": len(seq),
                "kind": gold_info.get("reactivity_kind", "SHAPE")
            })

    print(f"Loaded {len(mols)} gold-standard molecules with real chemical probing profiles:", flush=True)
    for m in mols:
        has_pos = sum(1 for v in m["react"] if v > 0)
        print(f"  * {m['id']:<12} L={m['len']:<5} Probing: {m['kind']} ({has_pos}/{m['len']} positions non-zero) — {m['name']}")

    # Load Gated Fusion Model Checkpoint
    ckpt_path = os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt")
    print(f"\nLoading Gated Fusion Model: {os.path.basename(ckpt_path)}...", flush=True)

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
    batch_converter = alphabet.get_batch_converter()

    print("\nRunning inference on Real Wet-Lab SHAPE Benchmark...", flush=True)
    results_by_mol = {}
    f1s = []

    with torch.no_grad():
        for m in mols:
            cm = run_tiled_gated_rme(m["seq"], m["react"], m["id"], backbone, reactivity_proj, gate_proj, batch_converter, probe, device)
            pred_pairs = B.pairs_deployed(cm, 0.1)
            gold = m["pairs"]
            
            tp = len(pred_pairs & gold)
            fp = len(pred_pairs - gold)
            fn = len(gold - pred_pairs)
            
            prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1s.append(f1)
            
            results_by_mol[m["id"]] = {
                "length": m["len"],
                "kind": m["kind"],
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1)
            }

    print("\n" + "=" * 90)
    print("   PER-MOLECULE BENCHMARK RESULTS (REAL WET-LAB CHEMICAL MAPPING DATA)")
    print("=" * 90)
    print(f"{'Molecule ID':<15} | {'Length':<8} | {'Probing':<8} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<9}")
    print("-" * 90)
    for m in mols:
        res = results_by_mol[m["id"]]
        print(f"{m['id']:<15} | {res['length']:<8} | {res['kind']:<8} | {res['precision']:<10.4f} | {res['recall']:<10.4f} | {res['f1']:<9.4f}")
    print("=" * 90)
    print(f"  OVERALL MEAN MACRO-F1: {np.mean(f1s):.4f}")
    print("=" * 90 + "\n")

    out_file = os.path.join(HERE, "results_rme_final_benchmark.json")
    with open(out_file, "w") as f:
        json.dump({
            "mean_macro_f1": float(np.mean(f1s)),
            "per_molecule": results_by_mol
        }, f, indent=2)
    print(f"Saved final RME benchmark results to {out_file}")

if __name__ == "__main__":
    main()
