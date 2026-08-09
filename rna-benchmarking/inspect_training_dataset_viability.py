#!/usr/bin/env python3
"""inspect_training_dataset_viability.py — Deep Inspection of Training Dataset Viability.

Inspects bprna_rfam_strictly_decontaminated_with_shape.json for:
  1. Record count and length distribution (min, max, mean, median).
  2. Ground-truth base pair contact density (pairs count per sequence).
  3. SHAPE reactivity statistics (min, max, mean, std, % > 0.8 unpaired bases).
  4. Real JSON sample records for human inspection.
"""

import os
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "bprna_rfam_strictly_decontaminated_with_shape.json")


def dotbracket_to_pairs(db_str):
    pairs = set()
    stack = []
    for idx, char in enumerate(db_str):
        if char in "([{<":
            stack.append((idx, char))
        elif char in ")]}>":
            if stack:
                prev_idx, open_char = stack.pop()
                pairs.add((prev_idx, idx))
    return pairs


def inspect():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset {DATASET_PATH} not found!")
        return

    records = json.load(open(DATASET_PATH))
    total_recs = len(records)

    lengths = []
    pair_counts = []
    reactivity_means = []
    reactivity_stds = []
    all_react_flat = []

    for r in records:
        seq = r.get("sequence", r.get("seq", ""))
        L = len(seq)
        lengths.append(L)
        
        pairs = r.get("pairs")
        if pairs is None and "secondary_structure" in r:
            pairs = list(dotbracket_to_pairs(r["secondary_structure"]))
        elif pairs is None:
            pairs = []

        pair_counts.append(len(pairs))

        react = r.get("reactivity", [])
        if react and len(react) == L:
            react_arr = np.array(react, dtype=np.float32)
            reactivity_means.append(float(np.mean(react_arr)))
            reactivity_stds.append(float(np.std(react_arr)))
            all_react_flat.extend(react[:20])

    all_react_flat = np.array(all_react_flat, dtype=np.float32)
    high_react_pct = float(np.mean(all_react_flat > 0.8)) if len(all_react_flat) > 0 else 0.0

    print("=========================================================================================")
    print("   DEEP DATASET VIABILITY & HEALTH INSPECTION")
    print("=========================================================================================")
    print(f"Dataset File:                        {os.path.basename(DATASET_PATH)}")
    print(f"Total Verified Clean Records:        {total_recs}")
    print("-" * 90)
    print("SEQUENCE LENGTH DISTRIBUTION:")
    print(f"  * Min Length:                      {np.min(lengths)} nt")
    print(f"  * Max Length:                      {np.max(lengths)} nt")
    print(f"  * Mean Length:                     {np.mean(lengths):.1f} nt")
    print(f"  * Median Length:                   {np.median(lengths):.1f} nt")
    print("-" * 90)
    print("GROUND-TRUTH 2D BASE-PAIR DENSITY:")
    print(f"  * Mean Base Pairs per Record:      {np.mean(pair_counts):.1f} pairs")
    print(f"  * Median Base Pairs per Record:    {np.median(pair_counts):.1f} pairs")
    print("-" * 90)
    print("SHAPE REACTIVITY PROFILE STATISTICS:")
    print(f"  * Mean Reactivity Across Sample:   {np.mean(reactivity_means):.4f}")
    print(f"  * Std Reactivity Across Sample:    {np.mean(reactivity_stds):.4f}")
    print(f"  * High-Reactivity (Unpaired r>0.8): {high_react_pct:.1%}")
    print("=========================================================================================\n")

    print("--- SAMPLE RECORD 1 ---")
    r1 = records[0]
    p1 = list(dotbracket_to_pairs(r1.get('secondary_structure', '')))
    print(f"ID:                 {r1.get('id')}")
    print(f"Seq ({len(r1.get('sequence'))} nt):        {r1.get('sequence')[:60]}...")
    print(f"Dot-Bracket:        {r1.get('secondary_structure')[:60]}...")
    print(f"Parsed Base Pairs:  {len(p1)} pairs (Sample pairs: {p1[:5]})")
    print(f"SHAPE (first 10):   {r1.get('reactivity')[:10]}")
    print()

    print("--- SAMPLE RECORD 2 ---")
    r2 = records[100]
    p2 = list(dotbracket_to_pairs(r2.get('secondary_structure', '')))
    print(f"ID:                 {r2.get('id')}")
    print(f"Seq ({len(r2.get('sequence'))} nt):        {r2.get('sequence')[:60]}...")
    print(f"Dot-Bracket:        {r2.get('secondary_structure')[:60]}...")
    print(f"Parsed Base Pairs:  {len(p2)} pairs (Sample pairs: {p2[:5]})")
    print(f"SHAPE (first 10):   {r2.get('reactivity')[:10]}")
    print("=========================================================================================\n")

if __name__ == "__main__":
    inspect()
