#!/usr/bin/env python3
"""
audit_shape_source.py
Inspect the canonical dataset to determine what SHAPE/reactivity fields exist,
their distributions, and verify the binary LOW/HIGH/MISSING encoding.
"""

import os
import sys
import json
import random
import numpy as np

BENCH_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
DATASET_PATH = os.path.join(BENCH_DIR, "dataset_35374_plus_22_WITH_SHAPE.json")
TRAIN_IDS_PATH = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/full_run/train_ids.txt")

with open(DATASET_PATH, "r") as f:
    ds = json.load(f)

print(f"Loaded {len(ds)} records from {DATASET_PATH}", flush=True)

# Find all field names across the dataset
all_fields = set()
field_types = {}
for r in ds:
    for k, v in r.items():
        all_fields.add(k)
        if k not in field_types and v is not None:
            field_types[k] = type(v).__name__

print("All field names and sample types:", flush=True)
for k in sorted(all_fields):
    non_null = sum(1 for r in ds if r.get(k) is not None)
    print(f"  {k}: {non_null}/{len(ds)} non-null, sample type: {field_types.get(k)}", flush=True)

# Look at reactivity in the first 5 records
for i in range(min(5, len(ds))):
    r = ds[i]
    print(f"\nRecord {i} ID={r.get('id')}:", flush=True)
    react = r.get("reactivity")
    if react is not None:
        arr = np.array(react)
        print(f"  reactivity: len={len(arr)}, min={arr.min():.4f}, max={arr.max():.4f}, mean={arr.mean():.4f}, sample={arr[:5]}", flush=True)
    else:
        print("  reactivity: None", flush=True)
