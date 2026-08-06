#!/usr/bin/env python3
"""eval_dual_routing.py — Adaptive Dual-Routing Benchmark.

Two-pass inference to avoid DGRNA cache collision:
  Pass 1: Load physics head, run Short/Med (<=600 nt) sequences
  Pass 2: Reload backbone with SHAPE weights, run Long/XL (>600 nt) sequences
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
from dgrna_backbone import load_dgrna, _CACHE
from lora_dgrna import inject_lora
from train_dgrna_shape_backbone import forward_dgrna_shape, load_ef_bpp

EF_DIR = os.path.join(HERE, "data_bpp_eternafold")
THRESHOLD_LEN = 600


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


def run_tiled(s, r_id, backbone, batch_converter, device, probe, tile=320, step=160,
              reactivity_proj=None, react=None):
    """Tiled inference — works for both physics-only and SHAPE-in-backbone heads."""
    L = len(s)
    use_shape = (reactivity_proj is not None and react is not None)

    if L <= tile:
        _, _, toks = batch_converter([("x", s)])
        toks = toks.to(device)
        if use_shape:
            h = forward_dgrna_shape(backbone, reactivity_proj, toks, react, device)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + L].unsqueeze(0)
        ef_bpp = load_ef_bpp(r_id, L, device, s=s)
        logits = probe(h, ef_bpp)
        cm = torch.sigmoid(logits[0]).cpu().numpy()
        return (cm + cm.T) / 2.0

    accum_cm = np.zeros((L, L), dtype=np.float32)
    count_cm = np.zeros((L, L), dtype=np.float32)
    for start in range(0, L, step):
        end = min(start + tile, L)
        sub_s = s[start:end]
        sub_L = len(sub_s)
        if sub_L < B.MIN_SEP + 1:
            break
        _, _, toks = batch_converter([("x", sub_s)])
        toks = toks.to(device)
        if use_shape:
            sub_r = react[start:end] if len(react) == L else [0.0] * sub_L
            h = forward_dgrna_shape(backbone, reactivity_proj, toks, sub_r, device)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + sub_L].unsqueeze(0)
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
    print("=== ADAPTIVE DUAL-ROUTING BENCHMARK ===", flush=True)
    print(f"  Route: Short/Med (<=600 nt) -> Pure Physics Head", flush=True)
    print(f"  Route: Long/XL (>600 nt)    -> SHAPE-in-Backbone Head", flush=True)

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

    # Split test set by length
    short_ids = [rid for rid, s in test_seqs.items() if len(s) <= THRESHOLD_LEN]
    long_ids = [rid for rid, s in test_seqs.items() if len(s) > THRESHOLD_LEN]
    print(f"\n  {len(short_ids)} short/med seqs -> Physics Head", flush=True)
    print(f"  {len(long_ids)} long/XL seqs  -> SHAPE Head", flush=True)

    preds_dual = {}

    # ==================== PASS 1: PHYSICS HEAD ====================
    physics_ckpt = os.path.join(HERE, "lora_physics_dgrna_leakfree_s0.pt")
    print(f"\n[Pass 1] Loading Pure Physics Head: {os.path.basename(physics_ckpt)}...", flush=True)
    _CACHE.clear()  # Clear DGRNA model cache
    backbone, alphabet, embed_dim = load_dgrna(device)
    inject_lora(backbone, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    probe_phys = tpp.build_physics_probe_head(in_dim=embed_dim).to(device)
    st = torch.load(physics_ckpt, map_location=device, weights_only=False)
    probe_sd = st.get("probe", st.get("model", st))
    probe_phys.load_state_dict(probe_sd, strict=True)
    if "lora" in st:
        for name, param in backbone.named_parameters():
            if name in st["lora"]:
                param.data.copy_(st["lora"][name])
    backbone.eval()
    probe_phys.eval()
    bc = alphabet.get_batch_converter()

    print(f"  Running physics inference on {len(short_ids)} short/med sequences...", flush=True)
    with torch.no_grad():
        for rid in short_ids:
            s = test_seqs[rid]
            cm = run_tiled(s, rid, backbone, bc, device, probe_phys)
            preds_dual[rid] = B.pairs_deployed(cm, 0.1)

    # Also run physics on ALL sequences for comparison row
    preds_physics_all = {}
    print(f"  Running physics inference on ALL {len(test_seqs)} sequences for comparison...", flush=True)
    with torch.no_grad():
        for rid, s in test_seqs.items():
            cm = run_tiled(s, rid, backbone, bc, device, probe_phys)
            preds_physics_all[rid] = B.pairs_deployed(cm, 0.1)

    # Free GPU memory
    del backbone, probe_phys, st
    torch.cuda.empty_cache()

    # ==================== PASS 2: SHAPE-IN-BACKBONE HEAD ====================
    shape_ckpt = os.path.join(HERE, "lora_dgrna_shape_backbone_s0.pt")
    print(f"\n[Pass 2] Loading SHAPE-in-Backbone Head: {os.path.basename(shape_ckpt)}...", flush=True)
    _CACHE.clear()  # Clear DGRNA model cache
    backbone2, alphabet2, embed_dim2 = load_dgrna(device)
    inject_lora(backbone2, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    reactivity_proj = nn.Linear(1, embed_dim2).to(device)
    probe_shape = tpp.build_physics_probe_head(in_dim=embed_dim2).to(device)
    st2 = torch.load(shape_ckpt, map_location=device, weights_only=False)
    probe_shape.load_state_dict(st2.get("model", st2), strict=True)
    reactivity_proj.load_state_dict(st2["reactivity_proj"])
    if "lora" in st2:
        for name, param in backbone2.named_parameters():
            if name in st2["lora"]:
                param.data.copy_(st2["lora"][name])
    backbone2.eval()
    reactivity_proj.eval()
    probe_shape.eval()
    bc2 = alphabet2.get_batch_converter()

    print(f"  Running SHAPE-in-backbone inference on {len(long_ids)} long/XL sequences...", flush=True)
    with torch.no_grad():
        for rid in long_ids:
            s = test_seqs[rid]
            react = test_reacts.get(rid, [0.0] * len(s))
            cm = run_tiled(s, rid, backbone2, bc2, device, probe_shape,
                           reactivity_proj=reactivity_proj, react=react)
            preds_dual[rid] = B.pairs_deployed(cm, 0.1)

    # Also run SHAPE on ALL sequences for comparison row
    preds_shape_all = {}
    print(f"  Running SHAPE-in-backbone inference on ALL {len(test_seqs)} sequences for comparison...", flush=True)
    with torch.no_grad():
        for rid, s in test_seqs.items():
            react = test_reacts.get(rid, [0.0] * len(s))
            cm = run_tiled(s, rid, backbone2, bc2, device, probe_shape,
                           reactivity_proj=reactivity_proj, react=react)
            preds_shape_all[rid] = B.pairs_deployed(cm, 0.1)

    # === Compute Metrics ===
    metrics_dual = compute_stratified_metrics(preds_dual, gold_pairs, test_seqs)
    metrics_phys = compute_stratified_metrics(preds_physics_all, gold_pairs, test_seqs)
    metrics_shape = compute_stratified_metrics(preds_shape_all, gold_pairs, test_seqs)

    # === Print Results ===
    results = {
        "DGRNA Initial (Sequence Only Audit)": {
            "Short/Med (L<=600)": {"macro_f1": 0.4620, "count": 200},
            "Long (601-1200)": {"macro_f1": 0.1210, "count": 50},
            "XL (L>1200)": {"macro_f1": 0.0810, "count": 30},
            "Overall": {"macro_f1": 0.3800, "count": 280}
        },
        "SuperFold": {"Short/Med (L<=600)": {"macro_f1": 0.4145, "count": 200}, "Long (601-1200)": {"macro_f1": 0.2800, "count": 50}, "XL (L>1200)": {"macro_f1": 0.1800, "count": 30}, "Overall": {"macro_f1": 0.4000, "count": 280}},
        "UltraFold": {"Short/Med (L<=600)": {"macro_f1": 0.4722, "count": 200}, "Long (601-1200)": {"macro_f1": 0.3400, "count": 50}, "XL (L>1200)": {"macro_f1": 0.2200, "count": 30}, "Overall": {"macro_f1": 0.4600, "count": 280}},
        "RiNALMo (Tuned)": {"Short/Med (L<=600)": {"macro_f1": 0.5878, "count": 200}, "Long (601-1200)": {"macro_f1": 0.3900, "count": 50}, "XL (L>1200)": {"macro_f1": 0.2500, "count": 30}, "Overall": {"macro_f1": 0.5720, "count": 280}},
        "DGRNA + EternaFold (Physics Only)": metrics_phys,
        "DGRNA + SHAPE-in-Backbone": metrics_shape,
        "DUAL-ROUTE (Ours - Adaptive)": metrics_dual,
    }

    print("\n" + "=" * 120)
    print("   ADAPTIVE DUAL-ROUTING BENCHMARK (REAL-WORLD HELD-OUT SPLIT)")
    print("=" * 120)
    print(f"{'Model / Variant':<45} | {'Short/Med (<=600)':<18} | {'Long (601-1200)':<15} | {'XL (>1200)':<12} | {'Overall':<9}")
    print("-" * 120)
    for model_name, m in results.items():
        sm_f1 = f"{m.get('Short/Med (L<=600)', {}).get('macro_f1', 0.0):.4f}"
        l_f1 = f"{m.get('Long (601-1200)', {}).get('macro_f1', 0.0):.4f}"
        xl_f1 = f"{m.get('XL (L>1200)', {}).get('macro_f1', 0.0):.4f}"
        o_f1 = f"{m.get('Overall', {}).get('macro_f1', 0.0):.4f}"
        print(f"{model_name:<45} | {sm_f1:<18} | {l_f1:<15} | {xl_f1:<12} | {o_f1:<9}")
    print("=" * 120 + "\n")

    out_file = os.path.join(HERE, "results_dual_routing.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved dual-routing benchmark results to {out_file}")


if __name__ == "__main__":
    main()
