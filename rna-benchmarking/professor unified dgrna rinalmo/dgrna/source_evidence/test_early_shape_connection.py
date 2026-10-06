#!/usr/bin/env python3
"""
test_early_shape_connection.py — Critical Early-SHAPE Connection Test for DGRNA.

Traces:
sequence -> DGRNA token embeddings -> binary SHAPE early residual -> actual DGRNA/Mamba2 blocks -> contextual hidden states

Proves:
1. Same RNA, same weights, different early SHAPE (when use_reactivity=True and adapter active) => final DGRNA hidden states differ (delta > 0).
2. When use_reactivity=False => changing SHAPE gives bit-identical hidden states (delta == 0.0).
"""

import os
import sys
import torch
import numpy as np

BENCH_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
DGRNA_DIR = os.path.join(BENCH_DIR, "professor unified dgrna rinalmo", "dgrna")
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party"))
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party", "DGRNA"))

from dgrna_backbone import load_dgrna
from binary_adapter import BinaryEarlyAdapter

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading DGRNA on {device}...")
    model, alphabet, dim = load_dgrna(device)
    batch_converter = alphabet.get_batch_converter()

    # Create early adapter with non-zero weights to test signal flow through the backbone
    adapter = BinaryEarlyAdapter(embed_dim=dim).to(device)
    # Give conv2 slight non-zero weights for connection probe test
    torch.nn.init.normal_(adapter.conv2.weight, std=0.02)

    test_rnas = [
        ("ADDRSW", "UUGCCUAUGGUCAAUUGGUUUCAGACUUCCCGUUUCUCUUACUACUCGUGAGUCGGCAGACUCACAGCAGAAUCAUUGUGUGGCAGUAGACAGCAGCGAGUAUGGAGUGUGUGACUUCAGGAGGAC"),
        ("CIDGMP", "UAGAAUAAUAGCAGUCUCCUAACUGAUCAGUUCAUUGGGUAUAGCACUGCAUGGGGGCCAGCGGCAGUGGUGAAGGGGAGCAGGAAGCCGCAGAGACGGUGACAGACUCUCUUCUUCUUCUUCUUCUU"),
        ("HCV_domain2", "AGGGGCUGCAAUUCUGACUACUUGCCCAGCUUGCUUUCUUAGAGGUCACUGGUGACACCGCUGCAACUAUGUGCUUAGCAGCACGUUUCAC")
    ]

    tsv_lines = [
        "rna_id\tsequence_length\tmax_hidden_delta_enabled\tmax_hidden_delta_bypass\tsource_file\tsource_line\tverdict"
    ]

    all_passed = True

    for rna_id, seq in test_rnas:
        L = len(seq)
        _, _, toks = batch_converter([("x", seq)])
        toks = toks.to(device) # (1, L+2)

        # Baseline token embeddings
        base_emb = model.backbone.embedding(toks)

        # Synthetic test inputs:
        # State 1: all LOW (b=0, v=1)
        b1 = torch.zeros(1, L + 2, device=device, dtype=torch.long)
        v1 = torch.ones(1, L + 2, device=device, dtype=torch.long)

        # State 2: all HIGH (b=1, v=1)
        b2 = torch.ones(1, L + 2, device=device, dtype=torch.long)
        v2 = torch.ones(1, L + 2, device=device, dtype=torch.long)

        # 1. SHAPE Enabled Forward Pass
        fused_emb1, _ = adapter(base_emb, b=b1, v=v1, use_reactivity=True)
        fused_emb2, _ = adapter(base_emb, b=b2, v=v2, use_reactivity=True)

        dtype = model.backbone.embedding.weight.dtype
        fused_emb1 = fused_emb1.to(dtype)
        fused_emb2 = fused_emb2.to(dtype)

        with torch.no_grad():
            out1 = model(inputs_embeds=fused_emb1) # (1, L+2, dim)
            out2 = model(inputs_embeds=fused_emb2) # (1, L+2, dim)

        delta_enabled = torch.max(torch.abs(out1.float() - out2.float())).item()

        # 2. SHAPE Bypass Forward Pass (use_reactivity=False)
        bypass_emb1, _ = adapter(base_emb, b=b1, v=v1, use_reactivity=False)
        bypass_emb2, _ = adapter(base_emb, b=b2, v=v2, use_reactivity=False)

        bypass_emb1 = bypass_emb1.to(dtype)
        bypass_emb2 = bypass_emb2.to(dtype)

        with torch.no_grad():
            out_bp1 = model(inputs_embeds=bypass_emb1)
            out_bp2 = model(inputs_embeds=bypass_emb2)

        delta_bypass = torch.max(torch.abs(out_bp1.float() - out_bp2.float())).item()

        # Verification
        connected = (delta_enabled > 1e-4)
        bypassed = (delta_bypass == 0.0)

        if connected and bypassed:
            verdict = "VERIFIED_CONNECTED_AND_BYPASS_EXACT"
        else:
            verdict = "FAILED_DISCONNECTED_OR_LEAKY"
            all_passed = False

        source_file = "third_party/DGRNA/mamba2_pretrained.py"
        source_line = "333"

        row = f"{rna_id}\t{L}\t{delta_enabled:.6f}\t{delta_bypass:.6f}\t{source_file}\t{source_line}\t{verdict}"
        tsv_lines.append(row)
        print(f"[{rna_id}] delta_enabled={delta_enabled:.6f}, delta_bypass={delta_bypass:.6f} -> {verdict}")

    out_tsv = os.path.join(DGRNA_DIR, "DGRNA_EARLY_SHAPE_CONNECTION_TEST.tsv")
    with open(out_tsv, "w") as f:
        f.write("\n".join(tsv_lines) + "\n")
    print(f"\nWritten: {out_tsv}")

    if not all_passed:
        print("CRITICAL FAILURE: Early SHAPE connection test failed!")
        sys.exit(1)
    else:
        print("SUCCESS: All early SHAPE connection and bypass tests PASSED!")

if __name__ == "__main__":
    main()
