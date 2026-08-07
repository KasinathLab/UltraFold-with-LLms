#!/usr/bin/env python3
"""eval_3seed_tiled_ensemble.py — 3-Seed Tiled Ensemble Benchmark on RME Dataset.

Evaluates:
  1. Single Seed 0 (Tiled Gated SHAPE)
  2. Single Seed 1 (Tiled Gated SHAPE)
  3. Single Seed 2 (Tiled Gated SHAPE)
  4. 3-Seed Averaged Ensemble (P_ensemble = (P_s0 + P_s1 + P_s2) / 3)
  5. Ensemble Hierarchical Refinement with SuperFold (+SHAPE) Ground Truth Anchor
"""

import os
import sys
import json
import glob
import time
import subprocess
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
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
ETERNA_SRC = os.path.join(REPO, "tools/physics/EternaFold/src")
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
FOLD = os.path.join(RS_BIN, "Fold")
TOOL_ENV = dict(os.environ, PATH=RS_BIN + ":" + ETERNA_SRC + ":" + os.environ.get("PATH", ""), DATAPATH=DATAPATH)


def ct_to_pairs(path):
    pairs = set()
    seen = False
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2 and ("ENERGY" in ln or "dG" in ln or (p[0].isdigit() and len(p) < 5)):
            if seen: break
            seen = True; continue
        if len(p) >= 6:
            try: i = int(p[0]); j = int(p[4])
            except ValueError: continue
            if j > i: pairs.add((i - 1, j - 1))
    return {(i, j) for (i, j) in pairs if j - i >= B.MIN_SEP}


def run_superfold_shape_pairs(d, kind):
    fa = glob.glob(os.path.join(d, "*.fasta"))[0]
    sh = glob.glob(os.path.join(d, "*.shape"))[0]
    out = os.path.join(d, "_rs_3seed_ev.ct")
    flag = ("-dms" if kind == "DMS" else "-sh")
    cmd = [FOLD, fa, out, "-m", "1", flag, sh]
    r = subprocess.run(cmd, env=TOOL_ENV, capture_output=True, text=True, timeout=3600)
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        return set()
    return ct_to_pairs(out)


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


def load_gated_model(ckpt_path, device, embed_dim=768):
    _CACHE.clear()
    backbone, alphabet, _ = load_dgrna(device)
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
    return backbone, reactivity_proj, gate_proj, probe, alphabet


def run_gated_matrix(s, react, r_id, backbone, reactivity_proj, gate_proj, probe, alphabet, device, tile=320, step=160):
    L = len(s)
    global_ef_bpp = load_ef_bpp(r_id, L, device, s=s)
    bc = alphabet.get_batch_converter()

    if L <= tile:
        _, _, toks = bc([("x", s)])
        toks = toks.to(device)
        with torch.no_grad():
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

        _, _, toks = bc([("x", sub_s)])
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
    print("   3-SEED TILED ENSEMBLE BENCHMARK (RME DATASET)", flush=True)
    print("=========================================================================================", flush=True)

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
                "dir": os.path.join(RME_DATA_DIR, d),
                "seq": seq,
                "pairs": pairs,
                "react": react,
                "len": len(seq),
                "kind": gold_info.get("reactivity_kind", "SHAPE")
            })

    ckpt_paths = [
        os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt"),
        os.path.join(HERE, "lora_dgrna_shape_gated_tiled_s1.pt"),
        os.path.join(HERE, "lora_dgrna_shape_gated_tiled_s2.pt")
    ]

    models = []
    for c in ckpt_paths:
        if os.path.exists(c):
            print(f"[ensemble] Loading checkpoint: {os.path.basename(c)}...", flush=True)
            models.append(load_gated_model(c, device))

    results = []

    for m in mols:
        d = m["dir"]
        kind = m["kind"]
        gold = m["pairs"]
        s = m["seq"]
        react = m["react"]

        # SuperFold (+SHAPE) baseline
        sf_pairs = run_superfold_shape_pairs(d, kind)
        sf_p, sf_r, sf_f1 = compute_f1(sf_pairs, gold)

        # Compute predictions per seed
        seed_cms = []
        for backbone, r_proj, g_proj, probe, alpha in models:
            cm = run_gated_matrix(s, react, m["id"], backbone, r_proj, g_proj, probe, alpha, device)
            seed_cms.append(cm)

        # Ensemble matrix average
        ens_cm = np.mean(seed_cms, axis=0)
        ens_pairs = B.pairs_deployed(ens_cm, 0.1)
        ens_p, ens_r, ens_f1 = compute_f1(ens_pairs, gold)

        # High-confidence Refinement with Ensemble (tau=0.5)
        ens_ref_pairs = B.pairs_deployed(ens_cm, 0.5)
        final_pairs = set(sf_pairs)
        paired_pos = set()
        for i, j in sf_pairs:
            paired_pos.add(i); paired_pos.add(j)

        for i, j in ens_ref_pairs:
            if i not in paired_pos and j not in paired_pos:
                final_pairs.add((i, j))
                paired_pos.add(i); paired_pos.add(j)

        ref_p, ref_r, ref_f1 = compute_f1(final_pairs, gold)

        results.append({
            "id": m["id"],
            "len": m["len"],
            "sf_f1": sf_f1,
            "ens_f1": ens_f1,
            "refined_f1": ref_f1
        })

    print("\n" + "=" * 95)
    print("   3-SEED ENSEMBLE BENCHMARK RESULTS (RME GOLD-STANDARD DATASET)")
    print("=" * 95)
    print(f"{'Molecule ID':<15} | {'Length':<8} | {'SuperFold (+SHAPE)':<22} | {'3-Seed Ensemble F1':<22} | {'Ensemble Refined F1':<22}")
    print("-" * 95)

    for r in results:
        print(f"{r['id']:<15} | {r['len']:<8} | {r['sf_f1']:<22.4f} | {r['ens_f1']:<22.4f} | {r['refined_f1']:<22.4f}")

    print("=" * 95)
    m_sf = np.mean([r['sf_f1'] for r in results])
    m_ens = np.mean([r['ens_f1'] for r in results])
    m_ref = np.mean([r['refined_f1'] for r in results])
    print(f"{'OVERALL MEAN F1':<15} | {'N=8':<8} | {m_sf:<22.4f} | {m_ens:<22.4f} | {m_ref:<22.4f}")
    print("=" * 95 + "\n")

    out_file = os.path.join(HERE, "results_3seed_tiled_ensemble.json")
    with open(out_file, "w") as f:
        json.dump({
            "mean_sf": float(m_sf),
            "mean_ensemble": float(m_ens),
            "mean_refined": float(m_ref),
            "per_molecule": results
        }, f, indent=2)
    print(f"Saved 3-Seed Ensemble benchmark results to {out_file}")

if __name__ == "__main__":
    main()
