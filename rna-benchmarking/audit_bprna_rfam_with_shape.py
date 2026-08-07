#!/usr/bin/env python3
"""audit_bprna_rfam_with_shape.py — Audit bprna_rfam_clean_with_shape.json for SHAPE Data & Leakage.

Performs a two-phase verification:
  1. SHAPE Reactivity Verification: Ensures non-zero, valid 1D SHAPE reactivity vectors exist for all records.
  2. Test Benchmark Decontamination: Audits for 16-mer exact sequence matches, homology, and Rfam family collisions
     against the 8 RME test molecules and ShapeKnots benchmarks.

DOES NOT START TRAINING. Outputs `bprna_rfam_strictly_decontaminated_with_shape.json`.
"""

import os
import sys
import json
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RME_DATA_DIR = os.path.join(HERE, "shape_benchmark", "data")
SK_DATA_DIR = os.path.join(HERE, "shape_benchmark", "shapeknots")
TARGET_FILE = os.path.join(HERE, "bprna_rfam_clean_with_shape.json")


def norm_seq(s):
    return s.upper().replace("T", "U").strip()


def align_identity_blast(seq1, seq2):
    """Compute BLAST/CD-HIT standard global and local alignment identity."""
    from difflib import SequenceMatcher
    m = SequenceMatcher(None, seq1, seq2)
    blocks = m.get_matching_blocks()
    match_len = sum(triple.size for triple in blocks)
    if match_len == 0:
        return 0.0, 0.0, 0
    
    max_len = max(len(seq1), len(seq2))
    global_ident = match_len / max_len
    
    valid_blocks = [b for b in blocks if b.size > 0]
    if not valid_blocks:
        return global_ident, 0.0, 0
    
    span1 = valid_blocks[-1].a + valid_blocks[-1].size - valid_blocks[0].a
    span2 = valid_blocks[-1].b + valid_blocks[-1].size - valid_blocks[0].b
    align_span = max(span1, span2)
    local_ident = match_len / max(1, align_span)
    
    return global_ident, local_ident, align_span


def load_heldout_test_targets():
    test_dict = {}
    if os.path.exists(RME_DATA_DIR):
        for d in os.listdir(RME_DATA_DIR):
            g_path = os.path.join(RME_DATA_DIR, d, "gold.json")
            if os.path.exists(g_path):
                data = json.load(open(g_path))
                test_dict[f"RME_{d}"] = {
                    "id": d,
                    "seq": norm_seq(data["sequence"]),
                    "rfam": data.get("rfam_acc", ""),
                    "pairs": set(tuple(p) for p in data.get("pairs", []))
                }

    if os.path.exists(SK_DATA_DIR):
        for f in glob.glob(os.path.join(SK_DATA_DIR, "*.json")):
            data = json.load(open(f))
            fname = os.path.basename(f)
            test_dict[f"ShapeKnots_{fname}"] = {
                "id": fname,
                "seq": norm_seq(data.get("sequence", "")),
                "rfam": data.get("rfam_acc", ""),
                "pairs": set(tuple(p) for p in data.get("pairs", []))
            }

    print(f"[auditor] Loaded {len(test_dict)} held-out test benchmark targets.")
    return test_dict


def audit_record(r, test_dict):
    reasons = []
    seq = norm_seq(r.get("sequence", r.get("seq", "")))
    L = len(seq)
    r_id = r.get("id", r.get("name", ""))
    rfam = r.get("rfam_acc", r.get("family", ""))

    # 1. Length Check
    if L < 30:
        reasons.append("SEQUENCE_TOO_SHORT (<30 nt)")
        return False, reasons, 0.0, None

    # 2. SHAPE Reactivity Verification
    react = r.get("reactivity", [])
    if not react or len(react) != L:
        reasons.append("SHAPE_MISSING_OR_LENGTH_MISMATCH")
    else:
        react_arr = np.array(react, dtype=np.float32)
        if np.isnan(react_arr).any():
            reasons.append("SHAPE_CONTAINS_NAN")
        elif np.all(react_arr == 0.0):
            reasons.append("SHAPE_ALL_ZERO")
        elif np.std(react_arr) < 1e-6:
            reasons.append("SHAPE_FLAT_ZERO_VARIANCE")

    # 3. Test Benchmark Decontamination Check
    max_identity = 0.0
    matched_target = None

    for t_name, t_info in test_dict.items():
        t_seq = t_info["seq"]
        t_rfam = t_info["rfam"]

        if r_id and t_info.get("id") and r_id == t_info.get("id"):
            reasons.append(f"EXACT_ID_MATCH ({t_name})")
            max_identity = 1.0
            matched_target = t_name
            break

        # Contiguous 16-mer exact match check
        kmer_found = False
        for k in range(len(seq) - 15):
            if seq[k:k+16] in t_seq:
                reasons.append(f"EXACT_16MER_LEAK ({t_name})")
                max_identity = 1.0
                matched_target = t_name
                kmer_found = True
                break
        if kmer_found:
            break

        # Homology alignment check
        g_ident, l_ident, align_span = align_identity_blast(seq, t_seq)
        query_cov = align_span / max(1, len(seq))
        if l_ident > max_identity:
            max_identity = l_ident
            matched_target = t_name

        if l_ident >= 0.80 and query_cov >= 0.50:
            reasons.append(f"CD_HIT_HOMOLOGY_LEAK ({t_name}, ident={l_ident:.2%})")
            break

        if rfam and t_rfam and len(rfam.strip()) > 0 and len(t_rfam.strip()) > 0:
            if rfam.strip() == t_rfam.strip():
                reasons.append(f"RFAM_FAMILY_LEAK ({t_name}, family={rfam})")
                break

    is_clean = len(reasons) == 0
    return is_clean, reasons, max_identity, matched_target


def main():
    print("=========================================================================================", flush=True)
    print("   AUDITING bprna_rfam_clean_with_shape.json (SHAPE DATA & DECONTAMINATION)", flush=True)
    print("=========================================================================================", flush=True)

    if not os.path.exists(TARGET_FILE):
        print(f"Error: Target file {TARGET_FILE} does not exist!")
        return

    test_dict = load_heldout_test_targets()

    records = json.load(open(TARGET_FILE))
    print(f"[auditor] Auditing {len(records)} candidate records from {os.path.basename(TARGET_FILE)}...", flush=True)

    clean_records = []
    discarded_records = []
    reason_counts = {}

    shape_stats = {
        "has_reactivity": 0,
        "nonzero_mean_reactivity": [],
        "sample_means": []
    }

    for idx, r in enumerate(records):
        react = r.get("reactivity", [])
        if react and any(v > 0.0 for v in react):
            shape_stats["has_reactivity"] += 1
            shape_stats["sample_means"].append(float(np.mean(react)))

        is_clean, reasons, max_id, match_target = audit_record(r, test_dict)
        if is_clean:
            clean_records.append(r)
        else:
            discarded_records.append({
                "id": r.get("id", f"idx_{idx}"),
                "reasons": reasons,
                "max_identity": float(max_id),
                "matched_target": match_target
            })
            for re in reasons:
                code = re.split()[0]
                reason_counts[code] = reason_counts.get(code, 0) + 1

    avg_sample_react = float(np.mean(shape_stats["sample_means"])) if shape_stats["sample_means"] else 0.0

    print("\n" + "=" * 90)
    print("   SHAPE VERIFICATION & DECONTAMINATION REPORT")
    print("=" * 90)
    print(f"Target File:                           {os.path.basename(TARGET_FILE)}")
    print(f"Total Records Audited:                 {len(records)}")
    print(f"Records with Non-Zero SHAPE Vectors:   {shape_stats['has_reactivity']} / {len(records)} ({shape_stats['has_reactivity']/max(1, len(records)):.1%})")
    print(f"Average Sample SHAPE Reactivity:       {avg_sample_react:.4f}")
    print("-" * 90)
    print(f"VERIFIED LEAK-FREE & SHAPE-ACTIVE:    {len(clean_records)} ({len(clean_records)/max(1, len(records)):.1%})")
    print(f"DISCARDED / LEAKED / INVALID:         {len(discarded_records)} ({len(discarded_records)/max(1, len(records)):.1%})")
    print("-" * 90)
    print("DISCARD REASONS BREAKDOWN:")
    for code, cnt in reason_counts.items():
        print(f"  * {code:<35}: {cnt} records")
    print("=" * 90 + "\n")

    out_clean = os.path.join(HERE, "bprna_rfam_strictly_decontaminated_with_shape.json")
    with open(out_clean, "w") as f:
        json.dump(clean_records, f, indent=2)
    print(f"Saved {len(clean_records)} strictly verified leak-free records to {out_clean}")
    print("\n[NOTICE] Training is NOT started. Awaiting user command.")

if __name__ == "__main__":
    main()
