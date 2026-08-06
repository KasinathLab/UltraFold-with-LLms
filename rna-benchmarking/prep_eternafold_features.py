#!/usr/bin/env python3
"""
prep_eternafold_features.py — Multi-Engine Physics Ensembling (Lever 1)

This script computes the EternaFold Base-Pairing Probability (BPP) matrices
for the datasets using the compiled EternaFold binary.
It saves the resulting matrices as .npy files keyed by sequence ID.
"""

import os
import sys
import json
import subprocess
import tempfile
import numpy as np
from multiprocessing import Pool
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
EF_BIN = os.path.join(HERE, "third_party", "EternaFold", "src", "contrafold")
EF_PARAMS = os.path.join(HERE, "third_party", "EternaFold", "parameters", "EternaFoldParams.v1")
OUT_DIR = os.path.join(HERE, "data_bpp_eternafold")

def get_eternafold_bpp(seq: str, seq_id: str) -> np.ndarray:
    L = len(seq)
    matrix = np.zeros((L, L), dtype=np.float16)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        seq_file = os.path.join(tmpdir, "seq.fa")
        post_file = os.path.join(tmpdir, "post.txt")
        
        with open(seq_file, "w") as f:
            f.write(f">{seq_id}\n{seq}\n")
            
        cmd = [EF_BIN, "predict", seq_file, "--params", EF_PARAMS, "--posteriors", "0.001", post_file]
        try:
            # Run silently
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            
            # Parse posteriors
            if os.path.exists(post_file):
                with open(post_file, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 3: continue
                        
                        i = int(parts[0]) - 1  # 1-indexed to 0-indexed
                        base = parts[1]
                        
                        for p in parts[2:]:
                            if ":" not in p: continue
                            j_str, prob_str = p.split(":")
                            j = int(j_str) - 1
                            prob = float(prob_str)
                            
                            matrix[i, j] = prob
                            matrix[j, i] = prob
        except Exception as e:
            print(f"Error processing {seq_id}: {e}")
            
    return matrix


def process_record(args):
    seq_id, seq = args
    out_path = os.path.join(OUT_DIR, f"{seq_id}.npy")
    if os.path.exists(out_path):
        return True
    
    bpp = get_eternafold_bpp(seq, seq_id)
    np.save(out_path, bpp)
    return True


def main():
    if not os.path.exists(EF_BIN):
        print(f"Error: EternaFold binary not found at {EF_BIN}. Please compile it first.")
        sys.exit(1)
        
    os.makedirs(OUT_DIR, exist_ok=True)
    
    datasets = [
        "split_60_30_10_thr0.2.json",
        "bprna_rfam_clean.json",
        "dev_clanheldout.json"
    ]
    
    tasks = {}
    for ds_name in datasets:
        ds_path = os.path.join(HERE, ds_name)
        if not os.path.exists(ds_path):
            continue
            
        with open(ds_path, "r") as f:
            data = json.load(f)
            
        # Determine dataset format
        if isinstance(data, dict) and "train" in data:
            for split in ["train", "val", "test"]:
                for r in data.get(split, []):
                    s = r.get("seq") or r.get("sequence", "")
                    if s and "id" in r:
                        tasks[r["id"]] = s
        elif isinstance(data, list):
            for r in data:
                s = r.get("seq") or r.get("sequence", "")
                if s and "id" in r:
                    tasks[r["id"]] = s
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, dict):
                    s = v.get("seq") or v.get("sequence", "")
                    if s:
                        tasks[k] = s
            
    print(f"Found {len(tasks)} unique sequences to process.")
    
    task_list = list(tasks.items())
    
    with Pool(os.cpu_count() or 4) as p:
        list(tqdm(p.imap_unordered(process_record, task_list), total=len(task_list), desc="Computing EternaFold BPPs"))

    print("Done!")

if __name__ == "__main__":
    main()
