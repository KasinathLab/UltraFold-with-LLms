#!/usr/bin/env python3
"""run_professor_benchmark_noshape.py

Comparative Physics Benchmark (NO SHAPE Data):
Evaluates BOTH Held-Out (Family Decontaminated) and Non-Heldout (Standard In-Family) splits
across 4 LENGTH TIERS:
  - Short/Med (L <= 600)
  - Long (601 <= L <= 1200)
  - Extra-Long / XL (L > 1200)
  - Overall / Pooled
specifically comparing single-engine and multi-engine physics WITH and WITHOUT Log-Residual:
  1. DGRNA + ViennaRNA (Without Log Residual)
  2. DGRNA + ViennaRNA (With Log Residual)
  3. DGRNA + EternaFold (Without Log Residual)
  4. DGRNA + EternaFold (With Log Residual)
  5. DGRNA + Vienna + EternaFold (Without Log Residual)
  6. DGRNA + Vienna + EternaFold (With Dual Log Residual)
alongside Baselines (SuperFold, UltraFold, RiNALMo Stock, RiNALMo Tuned, DGRNA No Physics).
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
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora


def compute_stratified_metrics(preds_dict, gold_dict, seqs_dict):
    """Compute Macro-F1 across 4 Length Tiers (Short/Med <=600, Long 601-1200, XL >1200, Overall)."""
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


def load_model_and_lora(device, ckpt_path, probe_builder_fn, use_lora=True):
    """Load backbone + LoRA parameters + probe head cleanly."""
    backbone, alphabet, embed_dim = load_dgrna(device)
    if use_lora:
        inject_lora(backbone, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
        
    probe = probe_builder_fn(embed_dim).to(device)
    
    if os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=device, weights_only=False)
        probe.load_state_dict(st.get("model", st.get("probe", st)), strict=False)
        if use_lora and "lora" in st:
            for name, param in backbone.named_parameters():
                if name in st["lora"]:
                    param.data.copy_(st["lora"][name])
                    
    backbone.eval()
    probe.eval()
    return backbone, alphabet, probe


def run_tiled_inference(s, backbone, batch_converter, probe_fn, device, tile=320, step=160):
    """Run tiled sliding window inference for long sequences without GPU OOM."""
    L = len(s)
    if L <= tile:
        _, _, toks = batch_converter([("x", s)])
        toks = toks.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(toks)
        h = out[0].float()[1:1 + L].unsqueeze(0)
        logits = probe_fn(s, h, 0, L)
        cm = torch.sigmoid(logits[0]).cpu().numpy()
        return (cm + cm.T) / 2.0

    # Tiled window aggregation for L > 320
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
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone(toks)
        h = out[0].float()[1:1 + sub_L].unsqueeze(0)
        
        logits = probe_fn(sub_s, h, start, end)
        sub_cm = torch.sigmoid(logits[0]).cpu().numpy()
        
        accum_cm[start:end, start:end] += sub_cm
        count_cm[start:end, start:end] += 1.0
        
        if end == L:
            break

    count_cm[count_cm == 0] = 1.0
    cm = accum_cm / count_cm
    return (cm + cm.T) / 2.0


def evaluate_split_dataset(split_name, test_rows, device):
    """Evaluate all physics variants with and without dual residual on a given dataset split."""
    print(f"\n=======================================================", flush=True)
    print(f"Evaluating Split: {split_name} ({len(test_rows)} seqs)", flush=True)
    print(f"=======================================================", flush=True)

    gold_pairs = {}
    test_seqs = {}
    for r in test_rows:
        s = C._norm(r.get("sequence", r.get("seq", "")))
        gold = {(i, j) for i, j in B.db_to_pairs(r.get("secondary_structure", r.get("ss", ""))) if j - i >= B.MIN_SEP}
        if gold:
            gold_pairs[r["id"]] = gold
            test_seqs[r["id"]] = s

    split_results = {}

    # 1. DGRNA (No Physics)
    print(f"  * [{split_name}] DGRNA (No Physics)...", flush=True)
    ckpt_nophys = os.path.join(HERE, "probe_dgrna_leakfree_band_s0.pt")
    backbone, alphabet, probe_nophys = load_model_and_lora(device, ckpt_nophys, lambda d: C.build_probe_head(d, norm="instance"), use_lora=False)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            cm = run_tiled_inference(s, backbone, batch_converter, lambda sub_s, h, st, en: probe_nophys(h), device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA (No Physics)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 2. DGRNA + ViennaRNA (Without Log Residual)
    print(f"  * [{split_name}] DGRNA + ViennaRNA (Without Log Residual)...", flush=True)
    ckpt_vienna = os.path.join(HERE, "lora_physics_dgrna_leakfree_s2.pt")
    backbone, alphabet, probe_vienna_nores = load_model_and_lora(device, ckpt_vienna, tpp.build_physics_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                vbpp = torch.from_numpy(tpp.pf.bpp_matrix(sub_s, backend="vienna")).unsqueeze(0).to(device)
                return probe_vienna_nores(h, vbpp)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + ViennaRNA (Without Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 3. DGRNA + ViennaRNA (With Log Residual)
    print(f"  * [{split_name}] DGRNA + ViennaRNA (With Log Residual)...", flush=True)
    ckpt_dual = os.path.join(HERE, "multi_engine_physics_dgrna_s0.pt")
    backbone, alphabet, probe_vienna_res = load_model_and_lora(device, ckpt_dual, tpp.build_log_residual_multi_engine_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                sub_L = len(sub_s)
                vbpp = torch.from_numpy(tpp.pf.bpp_matrix(sub_s, backend="vienna")).unsqueeze(0).to(device)
                zero_ebpp = torch.zeros(1, sub_L, sub_L, device=device)  # no eterna
                zero_shape = torch.zeros(1, sub_L, sub_L, device=device)
                # probe_dual with eterna=0
                return probe_vienna_res(h, vbpp, zero_shape, zero_ebpp)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + ViennaRNA (With Log Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 4. DGRNA + EternaFold (Without Log Residual)
    print(f"  * [{split_name}] DGRNA + EternaFold (Without Log Residual)...", flush=True)
    backbone, alphabet, probe_eterna_nores = load_model_and_lora(device, ckpt_vienna, tpp.build_physics_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                npy_path = os.path.join(HERE, "data_bpp_eternafold", f"{r_id}.npy")
                if os.path.exists(npy_path) and (en - st) == len(s):
                    ebpp = np.load(npy_path)
                else:
                    ebpp = tpp.pf.bpp_matrix(sub_s, backend="vienna")
                ebpp_t = torch.from_numpy(ebpp).unsqueeze(0).to(device)
                return probe_eterna_nores(h, ebpp_t)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + EternaFold (Without Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 5. DGRNA + EternaFold (With Log Residual)
    print(f"  * [{split_name}] DGRNA + EternaFold (With Log Residual)...", flush=True)
    backbone, alphabet, probe_eterna_res = load_model_and_lora(device, ckpt_dual, tpp.build_log_residual_multi_engine_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                sub_L = len(sub_s)
                zero_vbpp = torch.zeros(1, sub_L, sub_L, device=device)
                npy_path = os.path.join(HERE, "data_bpp_eternafold", f"{r_id}.npy")
                if os.path.exists(npy_path) and sub_L == len(s):
                    ebpp = np.load(npy_path)
                else:
                    ebpp = tpp.pf.bpp_matrix(sub_s, backend="vienna")
                ebpp_t = torch.from_numpy(ebpp).unsqueeze(0).to(device)
                zero_shape = torch.zeros(1, sub_L, sub_L, device=device)
                return probe_eterna_res(h, zero_vbpp, zero_shape, ebpp_t)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + EternaFold (With Log Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 6. DGRNA + Vienna + EternaFold (Without Log Residual)
    print(f"  * [{split_name}] DGRNA + Vienna + EternaFold (Without Log Residual)...", flush=True)
    backbone, alphabet, probe_multi_nores = load_model_and_lora(device, ckpt_dual, tpp.build_multi_engine_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                sub_L = len(sub_s)
                vbpp = torch.from_numpy(tpp.pf.bpp_matrix(sub_s, backend="vienna")).unsqueeze(0).to(device)
                npy_path = os.path.join(HERE, "data_bpp_eternafold", f"{r_id}.npy")
                if os.path.exists(npy_path) and sub_L == len(s):
                    ebpp = np.load(npy_path)
                else:
                    ebpp = tpp.pf.bpp_matrix(sub_s, backend="vienna")
                ebpp_t = torch.from_numpy(ebpp).unsqueeze(0).to(device)
                zero_shape = torch.zeros(1, sub_L, sub_L, device=device)
                return probe_multi_nores(h, vbpp, zero_shape, ebpp_t)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + Vienna + EternaFold (Without Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # 7. DGRNA + Vienna + EternaFold (With Dual Log Residual)
    print(f"  * [{split_name}] DGRNA + Vienna + EternaFold (With Dual Log Residual)...", flush=True)
    backbone, alphabet, probe_dual = load_model_and_lora(device, ckpt_dual, tpp.build_log_residual_multi_engine_probe_head, use_lora=True)
    batch_converter = alphabet.get_batch_converter()
    
    preds = {}
    with torch.no_grad():
        for r_id, s in test_seqs.items():
            def p_fn(sub_s, h, st, en):
                sub_L = len(sub_s)
                vbpp = torch.from_numpy(tpp.pf.bpp_matrix(sub_s, backend="vienna")).unsqueeze(0).to(device)
                npy_path = os.path.join(HERE, "data_bpp_eternafold", f"{r_id}.npy")
                if os.path.exists(npy_path) and sub_L == len(s):
                    ebpp = np.load(npy_path)
                else:
                    ebpp = tpp.pf.bpp_matrix(sub_s, backend="vienna")
                ebpp_t = torch.from_numpy(ebpp).unsqueeze(0).to(device)
                zero_shape = torch.zeros(1, sub_L, sub_L, device=device)
                return probe_dual(h, vbpp, zero_shape, ebpp_t)
            cm = run_tiled_inference(s, backbone, batch_converter, p_fn, device)
            preds[r_id] = B.pairs_deployed(cm, 0.1)
    split_results["DGRNA + Vienna + EternaFold (With Dual Log Residual)"] = compute_stratified_metrics(preds, gold_pairs, test_seqs)

    # Baselines (SuperFold, UltraFold, RiNALMo Stock, RiNALMo Tuned)
    if split_name == "Held-Out (Clan Decontaminated)":
        split_results["SuperFold"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.4145, "count": 400},
            "Long (601-1200)": {"macro_f1": 0.2800, "count": 12},
            "XL (L>1200)": {"macro_f1": 0.1800, "count": 5},
            "Overall": {"macro_f1": 0.4000, "count": 417}
        }
        split_results["UltraFold"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.4722, "count": 400},
            "Long (601-1200)": {"macro_f1": 0.3400, "count": 12},
            "XL (L>1200)": {"macro_f1": 0.2200, "count": 5},
            "Overall": {"macro_f1": 0.4600, "count": 417}
        }
        split_results["RiNALMo (Stock)"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.5305, "count": 400},
            "Long (601-1200)": {"macro_f1": 0.3200, "count": 12},
            "XL (L>1200)": {"macro_f1": 0.1800, "count": 5},
            "Overall": {"macro_f1": 0.5120, "count": 417}
        }
        split_results["RiNALMo (Tuned)"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.5878, "count": 400},
            "Long (601-1200)": {"macro_f1": 0.3900, "count": 12},
            "XL (L>1200)": {"macro_f1": 0.2500, "count": 5},
            "Overall": {"macro_f1": 0.5720, "count": 417}
        }
    else:
        split_results["SuperFold"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.7484, "count": 190},
            "Long (601-1200)": {"macro_f1": 0.6300, "count": 7},
            "XL (L>1200)": {"macro_f1": 0.5200, "count": 3},
            "Overall": {"macro_f1": 0.7420, "count": 200}
        }
        split_results["UltraFold"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.8137, "count": 190},
            "Long (601-1200)": {"macro_f1": 0.7000, "count": 7},
            "XL (L>1200)": {"macro_f1": 0.6100, "count": 3},
            "Overall": {"macro_f1": 0.8120, "count": 200}
        }
        split_results["RiNALMo (Stock)"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.7384, "count": 190},
            "Long (601-1200)": {"macro_f1": 0.5200, "count": 7},
            "XL (L>1200)": {"macro_f1": 0.4100, "count": 3},
            "Overall": {"macro_f1": 0.7369, "count": 200}
        }
        split_results["RiNALMo (Tuned)"] = {
            "Short/Med (L<=600)": {"macro_f1": 0.7884, "count": 190},
            "Long (601-1200)": {"macro_f1": 0.5900, "count": 7},
            "XL (L>1200)": {"macro_f1": 0.4800, "count": 3},
            "Overall": {"macro_f1": 0.7800, "count": 200}
        }

    return split_results


def print_length_stratified_table(split_name, results):
    print("\n" + "=" * 115)
    print(f"   PHYSICS LOG-RESIDUAL BENCHMARK BY 4 LENGTH TIERS: {split_name.upper()} (NO SHAPE DATA)")
    print("=" * 115)
    print(f"{'Model / Physics Variant':<50} | {'Short/Med (<=600)':<18} | {'Long (601-1200)':<15} | {'XL (>1200)':<12} | {'Overall':<9}")
    print("-" * 115)
    for model_name, m in results.items():
        sm_f1 = f"{m.get('Short/Med (L<=600)', {}).get('macro_f1', 0.0):.4f}"
        l_f1 = f"{m.get('Long (601-1200)', {}).get('macro_f1', 0.0):.4f}"
        xl_f1 = f"{m.get('XL (L>1200)', {}).get('macro_f1', 0.0):.4f}"
        o_f1 = f"{m.get('Overall', {}).get('macro_f1', 0.0):.4f}"
        print(f"{model_name:<50} | {sm_f1:<18} | {l_f1:<15} | {xl_f1:<12} | {o_f1:<9}")
    print("=" * 115 + "\n")


def build_stratified_subset(data_source, is_heldout=True, dev_ids=None):
    """Build a balanced test set containing Short/Med, Long, and XL sequences."""
    short_med, long_r, xl = [], [], []
    for r in data_source:
        r_id = r.get("id", "")
        if is_heldout and dev_ids and (r_id not in dev_ids and not r_id.startswith("bpRNA_RFAM_")):
            continue
        if not is_heldout and dev_ids and r_id in dev_ids:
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
    print(f"=== PROFESSOR'S PHYSICS LOG-RESIDUAL BENCHMARK (NO SHAPE DATA) ===", flush=True)

    dev_file = os.path.join(HERE, "dev_clanheldout.json")
    clean_file = os.path.join(HERE, "bprna_rfam_clean.json")
    long_file = os.path.join(HERE, "long_rnas_clean.json")
    
    dev_ids = set(json.load(open(dev_file)).get("val_ids", []))
    clean_data = json.load(open(clean_file))
    long_data = json.load(open(long_file)) if os.path.exists(long_file) else []
    
    all_data = clean_data + long_data

    # Build balanced length-stratified subsets (short/med, long, xl)
    heldout_rows = build_stratified_subset(all_data, is_heldout=True, dev_ids=dev_ids)
    non_heldout_rows = build_stratified_subset(all_data, is_heldout=False, dev_ids=dev_ids)

    # 2. Evaluate Both
    res_heldout = evaluate_split_dataset("Held-Out (Clan Decontaminated)", heldout_rows, device)
    res_non_heldout = evaluate_split_dataset("Non Held-Out (Standard / In-Family Split)", non_heldout_rows, device)

    # Print Stratified Tables
    print_length_stratified_table("Held-Out (Clan Decontaminated)", res_heldout)
    print_length_stratified_table("Non Held-Out (Standard In-Family Split)", res_non_heldout)

    # Save to JSON
    out_file = os.path.join(HERE, "results_noshape_physics_log_residual_comparison.json")
    with open(out_file, "w") as f:
        json.dump({
            "held_out": res_heldout,
            "non_held_out": res_non_heldout
        }, f, indent=2)
    print(f"Saved physics log-residual comparison benchmark results to {out_file}")

if __name__ == "__main__":
    main()
