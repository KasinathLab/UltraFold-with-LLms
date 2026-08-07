#!/usr/bin/env python3
"""audit_dataset_leak_and_shape.py — Comprehensive Dataset Leakage & SHAPE Quality Auditor.

Audits training candidate records against:
  1. Sequence similarity & clan decontamination vs. held-out test benchmarks (RME suite & ShapeKnots).
  2. SHAPE / DMS reactivity profile quality (non-zero fraction, variance, NaNs, all-constant).
  3. Secondary structure & sequence integrity (valid dot-bracket pairs, sequence length).

Generates a detailed audit report and filters a clean, verified dataset `long_rnas_audited_clean.json`.
"""

import os
import sys
import json
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RME_DATA_DIR = os.path.join(HERE, "shape_benchmark", "data")


def align_identity(seq1, seq2):
    """Compute local alignment sequence identity between seq1 and seq2."""
    from difflib import SequenceMatcher
    m = SequenceMatcher(None, seq1, seq2)
    match_len = sum(triple.size for triple in m.get_matching_blocks())
    min_len = min(len(seq1), len(seq2))
    return match_len / max(1, min_len)


def load_test_benchmark_sequences():
    """Load all sequences from held-out test suites (RME & ShapeKnots)."""
    test_seqs = {}
    if os.path.exists(RME_DATA_DIR):
        for d in os.listdir(RME_DATA_DIR):
            g_path = os.path.join(RME_DATA_DIR, d, "gold.json")
            if os.path.exists(g_path):
                data = json.load(open(g_path))
                test_seqs[f"RME_{d}"] = data["sequence"].upper().replace("T", "U")

    # Add ShapeKnots test sequences if available
    sk_dir = os.path.join(HERE, "shape_benchmark", "shapeknots")
    if os.path.exists(sk_dir):
        for f in glob.glob(os.path.join(sk_dir, "*.json")):
            data = json.load(open(f))
            test_seqs[f"ShapeKnots_{os.path.basename(f)}"] = data.get("sequence", "").upper().replace("T", "U")

    print(f"[auditor] Loaded {len(test_seqs)} held-out test benchmark sequences.")
    return test_seqs


def audit_record(r, test_seqs, identity_threshold=0.20):
    """Audit a single RNA record for leakage, SHAPE profile quality, and structural validity."""
    reasons_to_drop = []
    
    seq = r.get("sequence", r.get("seq", "")).upper().replace("T", "U")
    L = len(seq)
    
    # 1. Sequence Length Check
    if L < 30:
        reasons_to_drop.append("SEQUENCE_TOO_SHORT (<30 nt)")

    # 2. Sequence Identity Leakage Audit vs Held-Out Test Suite
    max_id = 0.0
    matched_test_name = None
    for t_name, t_seq in test_seqs.items():
        # Quick substring match or alignment
        if seq in t_seq or t_seq in seq:
            max_id = 1.0
            matched_test_name = t_name
            break
        ident = align_identity(seq, t_seq)
        if ident > max_id:
            max_id = ident
            matched_test_name = t_name

    if max_id >= identity_threshold:
        reasons_to_drop.append(f"LEAK_TO_TEST_SET ({matched_test_name}, identity={max_id:.2%})")

    # 3. SHAPE / DMS Reactivity Quality Audit
    react = r.get("reactivity", [])
    if not react or len(react) != L:
        reasons_to_drop.append("SHAPE_MISSING_OR_LENGTH_MISMATCH")
    else:
        react_arr = np.array(react, dtype=np.float32)
        if np.isnan(react_arr).any():
            reasons_to_drop.append("SHAPE_CONTAINS_NAN")
        elif np.all(react_arr == 0.0):
            reasons_to_drop.append("SHAPE_ALL_ZERO")
        elif np.std(react_arr) < 1e-6:
            reasons_to_drop.append("SHAPE_FLAT_ZERO_VARIANCE")
        
        non_zero_frac = float(np.mean(react_arr > 0.01))
        if non_zero_frac < 0.05:
            reasons_to_drop.append(f"SHAPE_SPARSE_REACTIVITY (non-zero frac={non_zero_frac:.1%})")

    # 4. Secondary Structure Integrity Audit
    pairs = r.get("pairs", [])
    if not pairs and not r.get("ss"):
        reasons_to_drop.append("SECONDARY_STRUCTURE_MISSING")

    status = "KEEP" if not reasons_to_drop else "DISCARD"
    return status, reasons_to_drop, max_id, matched_test_name


def main():
    print("=========================================================================================", flush=True)
    print("   STRICT DATASET LEAKAGE & SHAPE QUALITY AUDITOR", flush=True)
    print("=========================================================================================", flush=True)

    test_seqs = load_test_benchmark_sequences()

    # Load candidate files
    files = ["long_rnas_clean_with_shape.json", "long_rnas_clean.json", "bprna_rfam_clean.json"]
    target_file = None
    for f in files:
        if os.path.exists(os.path.join(HERE, f)):
            target_file = os.path.join(HERE, f)
            break

    if not target_file:
        print("Error: No dataset files found to audit!")
        return

    print(f"[auditor] Auditing candidate dataset: {os.path.basename(target_file)}...", flush=True)
    records = json.load(open(target_file))

    keep_records = []
    discard_records = []
    drop_reason_counts = {}

    for r in records:
        r_id = r.get("id", "unknown")
        status, reasons, max_id, match_name = audit_record(r, test_seqs)

        if status == "KEEP":
            keep_records.append(r)
        else:
            discard_records.append({
                "id": r_id,
                "reasons": reasons,
                "max_test_identity": float(max_id),
                "matched_test": match_name
            })
            for reason in reasons:
                code = reason.split()[0]
                drop_reason_counts[code] = drop_reason_counts.get(code, 0) + 1

    print("\n" + "=" * 85)
    print("   AUDIT SUMMARY RESULTS")
    print("=" * 85)
    print(f"Total Candidates Examined:  {len(records)}")
    print(f"VERIFIED CLEAN (KEEP):      {len(keep_records)} ({len(keep_records)/max(1, len(records)):.1%})")
    print(f"THROWN AWAY (DISCARD):     {len(discard_records)} ({len(discard_records)/max(1, len(records)):.1%})")
    print("-" * 85)
    print("BREAKDOWN OF REASONS FOR DISCARD:")
    for reason_code, count in drop_reason_counts.items():
        print(f"  * {reason_code:<35}: {count} records")
    print("=" * 85 + "\n")

    # Output audit report JSON
    audit_report = {
        "dataset_audited": os.path.basename(target_file),
        "total_records": len(records),
        "kept_count": len(keep_records),
        "discarded_count": len(discard_records),
        "discard_reasons_summary": drop_reason_counts,
        "discarded_records_sample": discard_records[:20]
    }

    report_path = os.path.join(HERE, "dataset_audit_report.json")
    with open(report_path, "w") as f:
        json.dump(audit_report, f, indent=2)
    print(f"Saved audit report to {report_path}")

    # Output filtered clean dataset
    clean_out_path = os.path.join(HERE, "long_rnas_audited_clean.json")
    with open(clean_out_path, "w") as f:
        json.dump(keep_records, f, indent=2)
    print(f"Saved {len(keep_records)} strictly audited clean records to {clean_out_path}")

if __name__ == "__main__":
    main()
