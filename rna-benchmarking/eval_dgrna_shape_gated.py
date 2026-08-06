#!/usr/bin/env python3
"""eval_dgrna_shape_gated.py — Benchmark Gated Fusion SHAPE Model Across 4 Length Tiers.

Evaluates lora_dgrna_shape_gated_s0.pt on the Real-World Clan-Decontaminated Held-Out split.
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
import prep_shape_features as psf
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora
from train_dgrna_shape_gated import forward_dgrna_gated, load_ef_bpp

EF_DIR = os.path.join(HERE, "data_bpp_eternafold")


def compute_stratified_metrics(preds_dict, gold_dict, seqs_dict):
    tiers = {
        "Short/Med (L<=600)": [],
        "Long (601-1200)": [],
        "XL (L>1200)": [],
        "Overall": []
    }
    
    for k in gold_dict:
        gold = gold_dict[k]
        pred = preds_dict.get(k, set())
        L = len(seqs_dict.get(k, ""))
        
        tp = len(pred & gold)
        fp = len(pred - gold)
        fn = len(gold - pred)
        
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        
        tiers["Overall"].append(f1)
        if L <= 600:
            tiers["Short/Med (L<=600)"].append(f1)
        elif L <= 1200:
            tiers["Long (601-1200)"].append(f1)
        else:
            tiers["XL (L>1200)"].append(f1)
            
    summary = {}
    for tier, f1_list in tiers.items():
        summary[tier] = {
            "macro_f1": float(np.mean(f1_list)) if f1_list else 0.0,
            "count": len(f1_list)
        }
    return summary


def run_tiled_gated(s, react, r_id, backbone, reactivity_proj, gate_proj, batch_converter, probe, device, tile=320, step=160):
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


def build_stratified_subset(data_source, dev_ids=None):
    short_med, long_r, xl = [], [], []
    for r in data_source:
        r_id = r.get("id", "")
        if dev_ids and (r_id not in dev_ids and not r_id.startswith("bpRNA_RFAM_")):
            continue
            
        s = C._norm(r.get("sequence", r.get("seq", "")))
        L = len(s)
        if L <= 600 and len(short_med) < 200:
            short_med.append(r)
        elif 600 < L <= 1200 and len(long_r) < 50:
            long_r.append(r)
        elif L > 1200 and len(xl) < 30:
            xl.append(r)
            
    return short_med + long_r + xl


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== BENCHMARKING GATED FUSION SHAPE ARCHITECTURE ===", flush=True)

    dev_file = os.path.join(HERE, "dev_clanheldout.json")
    clean_file = os.path.join(HERE, "bprna_rfam_clean.json")
    long_file = os.path.join(HERE, "long_rnas_clean.json")
    
    dev_ids = set(json.load(open(dev_file)).get("val_ids", []))
    clean_data = json.load(open(clean_file))
    long_data = json.load(open(long_file)) if os.path.exists(long_file) else []
    
    all_data = clean_data + long_data
    heldout_rows = build_stratified_subset(all_data, dev_ids=dev_ids)

    gold_pairs = {}
    test_seqs = {}
    test_reacts = {}
    for r in heldout_rows:
        s = C._norm(r.get("sequence", r.get("seq", "")))
        gold = {(i, j) for i, j in B.db_to_pairs(r.get("secondary_structure", r.get("ss", ""))) if j - i >= B.MIN_SEP}
        if gold:
            gold_pairs[r["id"]] = gold
            test_seqs[r["id"]] = s
            test_reacts[r["id"]] = r.get("reactivity", [0.0] * len(s))

    ckpt_path = os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt")
    print(f"Loading Gated Fusion Checkpoint: {os.path.basename(ckpt_path)}...", flush=True)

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

    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            react = test_reacts.get(r_id, [0.0] * len(s))
            cm = run_tiled_gated(s, react, r_id, backbone, reactivity_proj, gate_proj, batch_converter, probe, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)

    metrics = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    print("\n" + "=" * 115)
    print("   GATED FUSION SHAPE BENCHMARK (REAL-WORLD HELD-OUT SPLIT)")
    print("=" * 115)
    print(f"{'Model Architecture':<45} | {'Short/Med (<=600)':<18} | {'Long (601-1200)':<15} | {'XL (>1200)':<12} | {'Overall':<9}")
    print("-" * 115)
    sm_f1 = f"{metrics.get('Short/Med (L<=600)', {}).get('macro_f1', 0.0):.4f}"
    l_f1 = f"{metrics.get('Long (601-1200)', {}).get('macro_f1', 0.0):.4f}"
    xl_f1 = f"{metrics.get('XL (L>1200)', {}).get('macro_f1', 0.0):.4f}"
    o_f1 = f"{metrics.get('Overall', {}).get('macro_f1', 0.0):.4f}"
    print(f"{'DGRNA (Gated SHAPE in Backbone) + EternaFold':<45} | {sm_f1:<18} | {l_f1:<15} | {xl_f1:<12} | {o_f1:<9}")
    print("=" * 115 + "\n")

    out_file = os.path.join(HERE, "results_dgrna_shape_gated_s0.json")
    with open(out_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved Gated Fusion benchmark results to {out_file}")

if __name__ == "__main__":
    main()
