#!/usr/bin/env python3
"""eval_phase3_test.py — Evaluate Phase 3 (SHAPE + LoRA + Physics) on the test split."""

import os
import sys
import json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict
import prep_shape_features as psf


def eval_checkpoint(ckpt_path, split_file, device):
    state = torch.load(ckpt_path, map_location=device)
    backbone, alphabet, embed_dim = load_dgrna(device)
    lora_params = inject_lora(backbone, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    
    # Load LoRA state
    if "lora" in state:
        for name, param in backbone.named_parameters():
            if name in state["lora"]:
                param.data.copy_(state["lora"][name])
                
    probe = tpp.build_physics_shape_probe_head(in_dim=embed_dim).to(device)
    if "probe" in state:
        probe.load_state_dict(state["probe"])
        
    backbone.eval()
    probe.eval()
    
    sp = json.load(open(split_file))
    test_ids = set(sp.get("test_ids", []))
    
    # Load test sequences
    clean_file = os.path.join(HERE, "bprna_rfam_clean.json")
    clean_data = json.load(open(clean_file))
    
    test_rows = [r for r in clean_data if r["id"] in test_ids][:200]
    print(f"Evaluating {ckpt_path} on {len(test_rows)} test sequences...")
    
    batch_converter = alphabet.get_batch_converter()
    f1s = []
    
    with torch.no_grad():
        for r in test_rows:
            gold = {(i, j) for i, j in B.db_to_pairs(r["secondary_structure"]) if j - i >= B.MIN_SEP}
            if not gold:
                continue
            s = C._norm(r.get("sequence", r.get("seq", "")))
            if len(s) > 320:
                continue
            L = len(s)
            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)
            
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + L].unsqueeze(0)
            vbpp = torch.from_numpy(tpp.pf.bpp_matrix(s, backend="vienna")).unsqueeze(0).to(device)
            
            react = r.get("reactivity", [0.0] * L)
            R_shape = torch.from_numpy(psf.compute_shape_outer_product(react)).unsqueeze(0).to(device)
            
            logits = probe(h, vbpp, R_shape)
            cm = torch.sigmoid(logits[0]).cpu().numpy()
            cm = (cm + cm.T) / 2.0
            
            pred = B.pairs_deployed(cm, 0.1)
            
            tp = len(pred & gold)
            fp = len(pred - gold)
            fn = len(gold - pred)
            f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            f1s.append(f)
            
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    print(f"[{os.path.basename(ckpt_path)}] Test Macro-F1: {mean_f1:.4f}")
    return mean_f1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_file = os.path.join(HERE, "split_60_30_10_thr0.2.json")
    
    scores = []
    for s in [0, 1, 2]:
        ckpt = os.path.join(HERE, f"lora_shape_physics_dgrna_s{s}.pt")
        if os.path.exists(ckpt):
            f1 = eval_checkpoint(ckpt, split_file, device)
            scores.append(f1)
            
    if scores:
        print(f"\n=======================================================")
        print(f"Phase 3 Final Pooled Test Macro-F1: {np.mean(scores):.4f} (std {np.std(scores):.4f})")
        print(f"=======================================================")

if __name__ == "__main__":
    main()
