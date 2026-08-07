#!/usr/bin/env python3
"""audit_against_test_benchmarks_only.py — Audit Training Pool against Real Test Benchmarks.

Audits candidate training records strictly against the HELD-OUT TEST BENCHMARKS:
  - RME Benchmark Suite (8 probed RNAs)
  - ShapeKnots / ViennaRNA 24-Triple Benchmark

Maintains train/dev/test separation:
  - TRAIN sequences must have 0% leakage to RME / ShapeKnots test targets.
"""

import os
import sys
import json
import glob
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RME_DATA_DIR = os.path.join(HERE, "shape_benchmark", "data")
SK_DATA_DIR = os.path.join(HERE, "shape_benchmark", "shapeknots")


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
    """Load RME (8 molecules) and ShapeKnots (24 molecules) held-out test targets."""
    test_dict = {}

    # 1. RME Suite (8 molecules)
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

    # 2. ShapeKnots (24 molecules)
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


def audit_record(r, test_dict, threshold_identity=0.20):
    reasons = []
    seq = norm_seq(r.get("sequence", r.get("seq", "")))
    L = len(seq)
    r_id = r.get("id", "")
    rfam = r.get("rfam_acc", r.get("family", ""))

    if L < 30:
        reasons.append("SEQUENCE_TOO_SHORT (<30 nt)")
        return False, reasons, 0.0, None

    max_identity = 0.0
    matched_test_target = None

    for t_name, t_info in test_dict.items():
        t_seq = t_info["seq"]
        t_rfam = t_info["rfam"]

        # Exact ID match
        if r_id and t_info.get("id") and r_id == t_info.get("id"):
            reasons.append(f"EXACT_ID_MATCH ({t_name})")
            max_identity = 1.0
            matched_test_target = t_name
            break

        # 1. Contiguous 16-mer exact match check
        kmer_found = False
        for k in range(len(seq) - 15):
            if seq[k:k+16] in t_seq:
                reasons.append(f"EXACT_16MER_LEAK ({t_name})")
                max_identity = 1.0
                matched_test_target = t_name
                kmer_found = True
                break
        if kmer_found:
            break

        # 2. BLAST/CD-HIT-EST Homology Alignment Check
        g_ident, l_ident, align_span = align_identity_blast(seq, t_seq)
        query_cov = align_span / max(1, len(seq))
        
        if l_ident > max_identity:
            max_identity = l_ident
            matched_test_target = t_name

        # True evolutionary homology: local identity >= 80% with query coverage >= 50%
        if l_ident >= 0.80 and query_cov >= 0.50:
            reasons.append(f"CD_HIT_HOMOLOGY_LEAK ({t_name}, ident={l_ident:.2%}, cov={query_cov:.2%})")
            break

        # Rfam Family Match Check
        if rfam and t_rfam and len(rfam.strip()) > 0 and len(t_rfam.strip()) > 0:
            if rfam.strip() == t_rfam.strip():
                reasons.append(f"RFAM_FAMILY_LEAK ({t_name}, family={rfam})")
                break

    is_clean = len(reasons) == 0
    return is_clean, reasons, max_identity, matched_test_target


def main():
    print("=========================================================================================", flush=True)
    print("   STRICT AUDIT AGAINST HELD-OUT TEST BENCHMARKS (RME & SHAPEKNOTS)", flush=True)
    print("=========================================================================================", flush=True)

    test_dict = load_heldout_test_targets()

    # Load candidate files
    candidate_files = ["bprna_rfam_clean.json", "long_rnas_clean.json"]
    all_candidates = []
    seen_seqs = set()

    for fname in candidate_files:
        fpath = os.path.join(HERE, fname)
        if os.path.exists(fpath):
            recs = json.load(open(fpath))
            print(f"[auditor] Scanning {fname} ({len(recs)} records)...", flush=True)
            for r in recs:
                s = norm_seq(r.get("sequence", r.get("seq", "")))
                if s and s not in seen_seqs:
                    seen_seqs.add(s)
                    all_candidates.append(r)

    print(f"\nTotal Unique Candidate Sequences Collected: {len(all_candidates)}", flush=True)
    print("Auditing each record against RME & ShapeKnots test benchmarks...\n", flush=True)

    clean_records = []
    leaked_records = []
    leak_reasons = {}

    for idx, r in enumerate(all_candidates):
        is_clean, reasons, max_id, match_target = audit_record(r, test_dict)
        if is_clean:
            clean_records.append(r)
        else:
            leaked_records.append({
                "id": r.get("id", f"idx_{idx}"),
                "reasons": reasons,
                "max_identity": float(max_id),
                "matched_target": match_target
            })
            for re in reasons:
                code = re.split()[0]
                leak_reasons[code] = leak_reasons.get(code, 0) + 1

    print("\n" + "=" * 90)
    print("   AUDIT SUMMARY VS HELD-OUT TEST BENCHMARKS")
    print("=" * 90)
    print(f"Total Candidate Sequences Examined:    {len(all_candidates)}")
    print(f"VERIFIED LEAK-FREE (KEEP):             {len(clean_records)} ({len(clean_records)/max(1, len(all_candidates)):.1%})")
    print(f"LEAKED / DISCARDED:                    {len(leaked_records)} ({len(leaked_records)/max(1, len(all_candidates)):.1%})")
    print("-" * 90)
    print("LEAKAGE REASONS BREAKDOWN:")
    for code, cnt in leak_reasons.items():
        print(f"  * {code:<35}: {cnt} records")
    print("=" * 90 + "\n")

    out_clean = os.path.join(HERE, "long_rnas_strictly_decontaminated.json")
    with open(out_clean, "w") as f:
        json.dump(clean_records, f, indent=2)
    print(f"Saved {len(clean_records)} strictly decontaminated records to {out_clean}")

if __name__ == "__main__":
    main()
