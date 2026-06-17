#!/usr/bin/env python3
"""Compare RNA secondary structure predictions across three folding strategies:
  1. EternaFold-only (thermodynamic baseline)
  2. RiNALMo-only (attention-map constraints from a 650M-parameter RNA foundation model)
  3. Integrated (RiNALMo attention-constrained EternaFold)

Outputs pairwise Jaccard similarity and pair-count statistics.
"""
import os
import sys
import subprocess
import time
import math


def parse_dp(filepath, prob_threshold=0.5):
    """Parse a UltraFold .dp file (base-pair probability matrix).
    
    Format:
      Line 1: sequence length
      Line 2: header "i  j  -log10(Probability)"
      Remaining: i  j  neglog10_prob
    
    Returns a set of (i, j) pairs where probability >= prob_threshold.
    """
    pairs = set()
    if not filepath or not os.path.exists(filepath):
        return pairs
    with open(filepath, 'r') as f:
        lines = f.readlines()
    if len(lines) < 3:
        return pairs
    for line in lines[2:]:
        parts = line.strip().split()
        if len(parts) >= 3:
            try:
                i = int(parts[0])
                j = int(parts[1])
                neglog10_p = float(parts[2])
                prob = 10 ** (-neglog10_p)
                if prob >= prob_threshold and i < j:
                    pairs.add((i, j))
            except (ValueError, OverflowError):
                continue
    return pairs


def parse_ct(filepath):
    """Parse a UltraFold .ct connectivity table file.
    
    Format: 6 columns per line (index, base, prev, next, partner, original_index).
    First line is the header.
    """
    pairs = set()
    if not filepath or not os.path.exists(filepath):
        return pairs
    with open(filepath, 'r') as f:
        lines = f.readlines()
    if not lines:
        return pairs
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                i = int(parts[0])
                partner = int(parts[4])
                if partner > 0 and i < partner:
                    pairs.add((i, partner))
            except ValueError:
                continue
    return pairs


def parse_pk(filepath, max_index=None):
    """Parse a constraint .pk file (pairs of 1-indexed nucleotide positions).
    
    Optionally filters out pairs with indices > max_index.
    """
    pairs = set()
    if not filepath or not os.path.exists(filepath):
        return pairs
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    i = int(parts[0])
                    j = int(parts[1])
                    # Skip out-of-range indices
                    if max_index and (i > max_index or j > max_index):
                        continue
                    if i < j:
                        pairs.add((i, j))
                    elif j < i:
                        pairs.add((j, i))
                except ValueError:
                    continue
    return pairs


def run_cmd(cmd):
    print(f"\n[RUNNING]: {cmd}")
    start = time.time()
    res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed = time.time() - start
    print(f"[FINISHED] in {elapsed:.2f}s, exit code: {res.returncode}")
    if res.returncode != 0:
        print("[ERROR DETAILS]:", res.stderr.decode('utf-8', 'replace')[:500])
    return res.returncode == 0


def get_stats(set1, name1, set2, name2):
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    only1 = set1 - set2
    only2 = set2 - set1
    jaccard = len(intersection) / len(union) if len(union) > 0 else 1.0
    print(f"\nComparison: {name1} vs {name2}")
    print(f"  {name1} pairs: {len(set1)}")
    print(f"  {name2} pairs: {len(set2)}")
    print(f"  Overlap (shared pairs): {len(intersection)}")
    print(f"  Unique to {name1}: {len(only1)}")
    print(f"  Unique to {name2}: {len(only2)}")
    print(f"  Jaccard Similarity: {jaccard:.4f}")
    return len(intersection), jaccard


def count_seq_length(map_file):
    """Count the number of nucleotides in a .map file."""
    count = 0
    with open(map_file, 'r') as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def main():
    map_file = "examples/ESR1/E_DMS_fwd_ESR1_first_3000.map"
    env_path = 'PATH="/opt/conda/envs/eternafold/bin/eternafold-bin:$PATH"'
    seq_len = count_seq_length(map_file)
    print(f"Sequence length: {seq_len} nt")
    
    # Probability threshold for extracting predicted pairs from .dp files
    DP_THRESHOLD = 0.01  # Pairs with P >= 1% are considered predicted
    
    # 1. Run EternaFold-only
    cmd_et = f'{env_path} venv/bin/python src/ultrafold/Ultrafold.py {map_file} --engine eternafold'
    print("=== Step 1: Running EternaFold-only ===")
    run_et = run_cmd(cmd_et)
    
    # 2. Run RiNALMo-only (standalone constraint generator)
    cmd_llm = f'venv/bin/python tools/llm_constraint_generator.py --seq {map_file} --device cuda --out-pk results/llm_only.pk'
    print("\n=== Step 2: Running RiNALMo-only ===")
    run_llm = run_cmd(cmd_llm)
    
    # 3. Run Integrated (RiNALMo + EternaFold)
    cmd_integrated = f'{env_path} venv/bin/python src/ultrafold/Ultrafold.py {map_file} --engine rinalmo --device cuda'
    print("\n=== Step 3: Running RiNALMo + EternaFold (Integrated) ===")
    run_int = run_cmd(cmd_integrated)
    
    if not (run_et and run_llm and run_int):
        print("\n[ERROR] One or more runs failed. Cannot complete comparison.")
        sys.exit(1)
        
    # Locate output files by matching manifests to engines
    results_dir = "results"
    et_dp_file = None
    et_ct_file = None
    int_dp_file = None
    int_ct_file = None
    
    for f in os.listdir(results_dir):
        if not f.startswith("run_manifest_E_DMS_fwd_ESR1_first_3000_"):
            continue
        sig = f.replace("run_manifest_E_DMS_fwd_ESR1_first_3000_", "").replace(".txt", "")
        manifest_path = os.path.join(results_dir, f)
        with open(manifest_path, 'r') as mf:
            content = mf.read()
        
        dp_path = os.path.join(results_dir, f"merged_E_DMS_fwd_ESR1_first_3000_{sig}.dp")
        ct_path = os.path.join(results_dir, f"merged_E_DMS_fwd_ESR1_first_3000_{sig}.ct")
        
        if "engine:   eternafold" in content:
            et_dp_file = dp_path if os.path.exists(dp_path) else None
            et_ct_file = ct_path if os.path.exists(ct_path) else None
        elif "engine:   rinalmo" in content:
            int_dp_file = dp_path if os.path.exists(dp_path) else None
            int_ct_file = ct_path if os.path.exists(ct_path) else None

    llm_pk_file = "results/llm_only.pk"
    
    print("\n=== Output Files ===")
    print(f"EternaFold-only DP: {et_dp_file}")
    print(f"EternaFold-only CT: {et_ct_file}")
    print(f"RiNALMo-only PK:   {llm_pk_file}")
    print(f"Integrated DP:      {int_dp_file}")
    print(f"Integrated CT:      {int_ct_file}")

    # Parse structures
    # For EternaFold and Integrated: use .dp files (partition probabilities) as primary,
    # and CT files as secondary (CT may have 0 pairs if the fold step failed).
    print(f"\n=== Parsing Structures (DP threshold: P >= {DP_THRESHOLD}) ===")
    
    et_dp_pairs = parse_dp(et_dp_file, prob_threshold=DP_THRESHOLD)
    et_ct_pairs = parse_ct(et_ct_file)
    llm_pairs = parse_pk(llm_pk_file, max_index=seq_len)
    int_dp_pairs = parse_dp(int_dp_file, prob_threshold=DP_THRESHOLD)
    int_ct_pairs = parse_ct(int_ct_file)
    
    # Use DP pairs as the primary representation (more informative than CT)
    et_pairs = et_dp_pairs if len(et_dp_pairs) > 0 else et_ct_pairs
    int_pairs = int_dp_pairs if len(int_dp_pairs) > 0 else int_ct_pairs
    
    et_source = "DP" if len(et_dp_pairs) > 0 else "CT"
    int_source = "DP" if len(int_dp_pairs) > 0 else "CT"
    
    print(f"EternaFold-only pairs: {len(et_pairs)} (source: {et_source}, CT: {len(et_ct_pairs)}, DP: {len(et_dp_pairs)})")
    print(f"RiNALMo-only pairs:    {len(llm_pairs)} (from .pk, filtered to indices <= {seq_len})")
    print(f"Integrated pairs:      {len(int_pairs)} (source: {int_source}, CT: {len(int_ct_pairs)}, DP: {len(int_dp_pairs)})")
    
    # Pairwise comparisons
    print("\n=== Pairwise Comparisons ===")
    get_stats(et_pairs, "EternaFold-only", llm_pairs, "RiNALMo-only")
    get_stats(llm_pairs, "RiNALMo-only", int_pairs, "Integrated")
    get_stats(et_pairs, "EternaFold-only", int_pairs, "Integrated")


if __name__ == "__main__":
    main()
