#!/usr/bin/env python3
"""test_window_scaling_dgrna.py — Window Scaling & Plausibility Test for DGRNA.

Evaluates DGRNA across window sizes [320, 512, 800, 1200, 1600 nt] on 16S rRNA (1542 nt)
and the RME benchmark suite to measure:
  1. GPU VRAM consumption & Execution Latency (Plausibility Test).
  2. Structural Macro-F1 accuracy vs. Ground-Truth Crystal Structures.
"""

import os
import sys
import json
import time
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


def run_windowed_prediction(s, react, r_id, backbone, reactivity_proj, gate_proj, probe, batch_converter, device, tile=320):
    L = len(s)
    global_ef_bpp = load_ef_bpp(r_id, L, device, s=s)

    if L <= tile:
        _, _, toks = batch_converter([("x", s)])
        toks = toks.to(device)
        with torch.no_grad():
            h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, react, device)
            logits = probe(h, global_ef_bpp)
            cm = torch.sigmoid(logits[0]).cpu().numpy()
            return (cm + cm.T) / 2.0

    step = tile // 2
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

        with torch.no_grad():
            h = forward_dgrna_gated(backbone, reactivity_proj, gate_proj, toks, sub_r, device)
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


def compute_f1(pred, gold):
    tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=========================================================================================", flush=True)
    print("   DGRNA WINDOW SCALING & PLAUSIBILITY TEST [320, 512, 800, 1200, 1600 nt]", flush=True)
    print("=========================================================================================", flush=True)

    # Load 16S rRNA record
    r16s_dir = os.path.join(RME_DATA_DIR, "16S")
    gold_16s = json.load(open(os.path.join(r16s_dir, "gold.json")))
    seq_16s = C._norm(gold_16s["sequence"])
    pairs_16s = set(tuple(p) for p in gold_16s["pairs"])
    react_16s = load_rme_shape_file(os.path.join(r16s_dir, "16S.shape"), len(seq_16s))

    # Load Model Checkpoint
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

    window_sizes = [320, 512, 800, 1200, 1600]
    scaling_results = []

    print("\nEvaluating 16S rRNA (1,542 nt) across window sizes...", flush=True)

    for w in window_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()

        cm = run_windowed_prediction(seq_16s, react_16s, "16S", backbone, reactivity_proj, gate_proj, probe, bc, device, tile=w)
        elapsed = time.time() - t0
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        pred_pairs = B.pairs_deployed(cm, 0.1)
        prec, rec, f1 = compute_f1(pred_pairs, pairs_16s)

        scaling_results.append({
            "window": w,
            "latency_sec": elapsed,
            "vram_mb": peak_mem_mb,
            "prec": prec,
            "rec": rec,
            "f1": f1
        })

    print("\n" + "=" * 85)
    print("   DGRNA 16S rRNA WINDOW SCALING & PLAUSIBILITY RESULTS")
    print("=" * 85)
    print(f"{'Window Size (nt)':<18} | {'Peak VRAM (MB)':<16} | {'Latency (sec)':<15} | {'16S rRNA F1 Score':<20}")
    print("-" * 85)

    for r in scaling_results:
        print(f"{r['window']:<18} | {r['vram_mb']:<16.1f} | {r['latency_sec']:<15.2f} | {r['f1']:<20.4f}")

    print("=" * 85 + "\n")

    out_file = os.path.join(HERE, "results_window_scaling_dgrna.json")
    with open(out_file, "w") as f:
        json.dump(scaling_results, f, indent=2)
    print(f"Saved window scaling results to {out_file}")

if __name__ == "__main__":
    main()
