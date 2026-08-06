#!/usr/bin/env python3
"""run_rme_all_baselines_with_shape.py — Head-to-Head SHAPE-Guided Benchmark.

Evaluates all models WITH REAL EXPERIMENTAL SHAPE DATA on the RME Benchmark Suite:
  1. SuperFold with SHAPE (RNAstructure Fold -sh/-dms)
  2. SuperFold Sequence Only (RNAstructure Fold -m 1)
  3. UltraFold with SHAPE (Ultrafold.py on .map files)
  4. DGRNA + Gated SHAPE (Ours)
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
from dgrna_backbone import load_dgrna, _CACHE
from lora_dgrna import inject_lora
from train_dgrna_shape_gated import forward_dgrna_gated, load_ef_bpp

RME_DATA_DIR = os.path.join(HERE, "shape_benchmark", "data")
REPO = os.path.abspath(os.path.join(HERE, ".."))
RS_BIN = "/mnt/work_1/vemu9934/conda-envs/UltraFold/bin"
ETERNA_SRC = os.path.join(REPO, "tools/physics/EternaFold/src")
DATAPATH = "/mnt/work_1/vemu9934/conda-envs/UltraFold/share/rnastructure/data_tables"
FOLD = os.path.join(RS_BIN, "Fold")
ULTRAFOLD = os.path.join(REPO, "src/ultrafold/Ultrafold.py")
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


def run_superfold_shape(d, kind, evidence=True):
    fa = glob.glob(os.path.join(d, "*.fasta"))[0]
    sh = glob.glob(os.path.join(d, "*.shape"))[0]
    out = os.path.join(d, "_rs_%s.ct" % ("ev" if evidence else "seq"))
    flag = ("-dms" if kind == "DMS" else "-sh")
    cmd = [FOLD, fa, out, "-m", "1"] + ([flag, sh] if evidence else [])
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, capture_output=True, text=True, timeout=3600)
    dt = time.time() - t0
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        return set(), dt
    return ct_to_pairs(out), dt


def run_ultrafold_shape(d, kind):
    mp = glob.glob(os.path.join(d, "*.map"))[0]
    wd = os.path.join(d, "_uf"); os.makedirs(wd, exist_ok=True)
    cmd = [sys.executable, ULTRAFOLD, os.path.abspath(mp), "--engine", "eternafold", "--np", "8"]
    if kind == "DMS": cmd.append("--DMS")
    t0 = time.time()
    r = subprocess.run(cmd, env=TOOL_ENV, cwd=wd, capture_output=True, text=True, timeout=7200)
    dt = time.time() - t0
    cts = sorted(glob.glob(os.path.join(wd, "results", "merged_wPK_*.ct"))) or \
          sorted(glob.glob(os.path.join(wd, "results", "merged_*.ct")))
    if not cts:
        return set(), dt
    return ct_to_pairs(cts[-1]), dt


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


def compute_f1(pred, gold):
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=========================================================================================", flush=True)
    print("   HEAD-TO-HEAD BENCHMARK WITH REAL SHAPE DATA (RME GOLD-STANDARD DATASET)", flush=True)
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

    # Load DGRNA Gated Model
    ckpt_path = os.path.join(HERE, "lora_dgrna_shape_gated_s0.pt")
    print(f"[dgrna] Loading Gated Fusion Model: {os.path.basename(ckpt_path)}...", flush=True)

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

    table_rows = []

    for m in mols:
        d = m["dir"]
        kind = m["kind"]
        gold = m["pairs"]
        s = m["seq"]
        react = m["react"]

        # 1. SuperFold WITH SHAPE (-sh / -dms)
        sf_shape_pairs, _ = run_superfold_shape(d, kind, evidence=True)
        sf_shape_f1 = compute_f1(sf_shape_pairs, gold)

        # 2. SuperFold SEQUENCE ONLY (-m 1)
        sf_seq_pairs, _ = run_superfold_shape(d, kind, evidence=False)
        sf_seq_f1 = compute_f1(sf_seq_pairs, gold)

        # 3. UltraFold WITH SHAPE (.map)
        uf_shape_pairs, _ = run_ultrafold_shape(d, kind)
        uf_shape_f1 = compute_f1(uf_shape_pairs, gold)

        # 4. DGRNA Gated SHAPE (Ours)
        with torch.no_grad():
            cm = run_tiled_gated_rme(s, react, m["id"], backbone, reactivity_proj, gate_proj, bc, probe, device)
            dgrna_pairs = B.pairs_deployed(cm, 0.1)
        dgrna_f1 = compute_f1(dgrna_pairs, gold)

        table_rows.append({
            "id": m["id"],
            "len": m["len"],
            "sf_seq": sf_seq_f1,
            "sf_shape": sf_shape_f1,
            "uf_shape": uf_shape_f1,
            "dgrna_shape": dgrna_f1
        })

    # Print Table
    print("\n" + "=" * 115)
    print("   HEAD-TO-HEAD REAL SHAPE BENCHMARK (RME GOLD-STANDARD DATASET)")
    print("=" * 115)
    print(f"{'Molecule ID':<15} | {'Length':<8} | {'SuperFold (Seq Only)':<22} | {'SuperFold (+SHAPE)':<20} | {'UltraFold (+SHAPE)':<20} | {'DGRNA Gated (+SHAPE)':<22}")
    print("-" * 115)

    for r in table_rows:
        print(f"{r['id']:<15} | {r['len']:<8} | {r['sf_seq']:<22.4f} | {r['sf_shape']:<20.4f} | {r['uf_shape']:<20.4f} | {r['dgrna_shape']:<22.4f}")

    print("=" * 115)
    mean_sf_seq = np.mean([r['sf_seq'] for r in table_rows])
    mean_sf_shape = np.mean([r['sf_shape'] for r in table_rows])
    mean_uf_shape = np.mean([r['uf_shape'] for r in table_rows])
    mean_dgrna_shape = np.mean([r['dgrna_shape'] for r in table_rows])

    print(f"{'OVERALL MEAN F1':<15} | {'N=8':<8} | {mean_sf_seq:<22.4f} | {mean_sf_shape:<20.4f} | {mean_uf_shape:<20.4f} | {mean_dgrna_shape:<22.4f}")
    print("=" * 115 + "\n")

    out_file = os.path.join(HERE, "results_rme_all_baselines_with_shape.json")
    with open(out_file, "w") as f:
        json.dump({
            "means": {
                "superfold_seq_only": float(mean_sf_seq),
                "superfold_with_shape": float(mean_sf_shape),
                "ultrafold_with_shape": float(mean_uf_shape),
                "dgrna_gated_with_shape": float(mean_dgrna_shape)
            },
            "per_molecule": table_rows
        }, f, indent=2)
    print(f"Saved full head-to-head benchmark results to {out_file}")

if __name__ == "__main__":
    main()
