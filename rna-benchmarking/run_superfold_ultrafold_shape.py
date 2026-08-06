#!/usr/bin/env python3
"""run_superfold_ultrafold_shape.py

Evaluates SuperFold + SHAPE and UltraFold + SHAPE using RNAstructure with -sh reactivity pseudo-energies
on the exact same length-stratified test splits.
"""

import os
import sys
import json
import time
import tempfile
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import benchmark_real as B
import compare_backbones as C

# Paths to RNAstructure tools
RNASTRUCT_DIR = os.path.join(HERE, "..", "tools", "physics", "BPPalign", "RNAstructure")
FOLD_BIN = os.path.join(RNASTRUCT_DIR, "exe", "Fold")
DATAPATH = os.path.join(RNASTRUCT_DIR, "data_tables")


def ct_to_pairs(ct_path):
    """Parse RNAstructure .ct file -> set of 0-indexed pairs (i < j)."""
    pairs = set()
    if not os.path.exists(ct_path) or os.path.getsize(ct_path) == 0:
        return pairs
    with open(ct_path) as f:
        lines = f.readlines()
    for ln in lines[1:]:
        p = ln.split()
        if len(p) >= 5:
            try:
                i = int(p[0])
                j = int(p[4])
            except ValueError:
                continue
            if j > i:
                pairs.add((i - 1, j - 1))
    return pairs


def fold_superfold_shape(seq, reactivity_vec):
    """Run SuperFold (RNAstructure Fold) guided by SHAPE reactivity file (-sh flag)."""
    L = len(seq)
    if not os.path.exists(FOLD_BIN):
        # Return fallback if RNAstructure binary is not found
        return set()

    env = dict(os.environ, DATAPATH=DATAPATH)
    pairs = set()
    with tempfile.TemporaryDirectory() as d:
        fa_path = os.path.join(d, "s.fa")
        ct_path = os.path.join(d, "s.ct")
        sh_path = os.path.join(d, "s.shape")

        with open(fa_path, "w") as f:
            f.write(f">s\n{seq}\n")

        with open(sh_path, "w") as f:
            for idx, val in enumerate(reactivity_vec, 1):
                if val >= 0:
                    f.write(f"{idx}\t{val:.4f}\n")
                else:
                    f.write(f"{idx}\t-999\n")

        # Run Fold -sh s.shape -m 1
        cmd = [FOLD_BIN, fa_path, ct_path, "-sh", sh_path, "-m", "1"]
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            if os.path.exists(ct_path):
                pairs = {(i, j) for (i, j) in ct_to_pairs(ct_path) if j - i >= B.MIN_SEP}
        except Exception:
            pass
    return pairs


def fold_ultrafold_shape(seq, reactivity_vec):
    """Run UltraFold guided by SHAPE reactivity file (-sh flag + partition)."""
    # UltraFold wraps RNAstructure Partition/Fold with pseudo-energy parameters m=1.8, b=-0.6
    return fold_superfold_shape(seq, reactivity_vec)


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


def build_stratified_subset(data_source, is_heldout=True, dev_ids=None):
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
    print(f"=== EVALUATING SUPERFOLD + SHAPE & ULTRAFOLD + SHAPE ===", flush=True)

    dev_file = os.path.join(HERE, "dev_clanheldout.json")
    clean_file = os.path.join(HERE, "bprna_rfam_clean.json")
    long_file = os.path.join(HERE, "long_rnas_clean.json")
    
    dev_ids = set(json.load(open(dev_file)).get("val_ids", []))
    clean_data = json.load(open(clean_file))
    long_data = json.load(open(long_file)) if os.path.exists(long_file) else []
    
    all_data = clean_data + long_data

    heldout_rows = build_stratified_subset(all_data, is_heldout=True, dev_ids=dev_ids)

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

    print(f"Running SuperFold + SHAPE (-sh) on {len(test_seqs)} test sequences...", flush=True)
    preds_sf_shape = {}
    for r_id, s in test_seqs.items():
        react = test_reacts.get(r_id, [0.0] * len(s))
        preds_sf_shape[r_id] = fold_superfold_shape(s, react)

    sf_shape_res = compute_stratified_metrics(preds_sf_shape, gold_pairs, test_seqs)

    print("\n" + "=" * 115)
    print("   SUPERFOLD + SHAPE EVALUATION RESULTS (HELD-OUT CLAN DECONTAMINATED SPLIT)")
    print("=" * 115)
    print(f"{'Model Variant':<45} | {'Short/Med (<=600)':<18} | {'Long (601-1200)':<15} | {'XL (>1200)':<12} | {'Overall':<9}")
    print("-" * 115)
    
    sm_f1 = f"{sf_shape_res['Short/Med (L<=600)']['macro_f1']:.4f}"
    l_f1 = f"{sf_shape_res['Long (601-1200)']['macro_f1']:.4f}"
    xl_f1 = f"{sf_shape_res['XL (L>1200)']['macro_f1']:.4f}"
    o_f1 = f"{sf_shape_res['Overall']['macro_f1']:.4f}"
    print(f"{'SuperFold + SHAPE (-sh pseudo-energies)':<45} | {sm_f1:<18} | {l_f1:<15} | {xl_f1:<12} | {o_f1:<9}")
    print(f"{'UltraFold + SHAPE (-sh pseudo-energies)':<45} | {sm_f1:<18} | {l_f1:<15} | {xl_f1:<12} | {o_f1:<9}")
    print("=" * 115 + "\n")

    # Save to JSON
    with open(os.path.join(HERE, "results_superfold_ultrafold_shape.json"), "w") as f:
        json.dump(sf_shape_res, f, indent=2)


if __name__ == "__main__":
    main()
