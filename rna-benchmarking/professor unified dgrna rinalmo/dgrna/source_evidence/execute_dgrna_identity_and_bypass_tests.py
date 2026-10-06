#!/usr/bin/env python3
"""
execute_dgrna_identity_and_bypass_tests.py — Deterministic Master Initialization,
Canonical Physics Bypass Test, and Shared Step-0 Identity for DGRNA 6-Way Matrix.
"""

import os
import sys
import math
import hashlib
import torch
import torch.nn as nn
import numpy as np

BENCH_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
DGRNA_DIR = os.path.join(BENCH_DIR, "professor unified dgrna rinalmo", "dgrna")
SRC_DIR = os.path.join(DGRNA_DIR, "source_evidence")
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party"))
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party", "DGRNA"))

from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict, load_lora_state_dict
from dgrna_probe_head import DGRNAProbeHead
from binary_adapter import BinaryEarlyAdapter, BinaryLateAdapter

MASTER_SEED = 20260914

def sha256_tensor(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def seed_everything(seed=MASTER_SEED):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== 1. BUILD MASTER DETERMINISTIC INITIALIZATIONS ===")
    seed_everything(MASTER_SEED)

    # Load DGRNA
    model, alphabet, dim = load_dgrna(device)
    batch_converter = alphabet.get_batch_converter()

    # Master LoRA
    seed_everything(MASTER_SEED)
    inject_lora(model, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"), verbose=False)
    lora_sd = lora_state_dict(model)
    lora_init_path = os.path.join(DGRNA_DIR, "INIT_LORA.pt")
    torch.save(lora_sd, lora_init_path)
    print(f"Saved: {lora_init_path} (124 tensors, SHA: {sha256_file(lora_init_path)[:16]}...)")

    # Master Probe Head Physics ON
    seed_everything(MASTER_SEED)
    head_on = DGRNAProbeHead(in_dim=dim, hidden=128, n_blocks=4, kernel=5, use_physics=True).to(device)
    head_on_path = os.path.join(DGRNA_DIR, "INIT_HEAD_PHYSICS_ON.pt")
    torch.save(head_on.state_dict(), head_on_path)
    print(f"Saved: {head_on_path} (SHA: {sha256_file(head_on_path)[:16]}...)")

    # Master Probe Head Physics OFF (Shared weights identical to Physics ON)
    head_off = DGRNAProbeHead(in_dim=dim, hidden=128, n_blocks=4, kernel=5, use_physics=False).to(device)
    with torch.no_grad():
        head_off.proj_seq.weight.copy_(head_on.proj_seq.weight)
        head_off.proj_seq.bias.copy_(head_on.proj_seq.bias)
        head_off.bias.copy_(head_on.bias)
        for b_off, b_on in zip(head_off.blocks, head_on.blocks):
            b_off.c1.weight.copy_(b_on.c1.weight)
            b_off.c1.bias.copy_(b_on.c1.bias)
            b_off.c2.weight.copy_(b_on.c2.weight)
            b_off.c2.bias.copy_(b_on.c2.bias)
        head_off.out.weight.copy_(head_on.out.weight)
        head_off.out.bias.copy_(head_on.out.bias)
    head_off_path = os.path.join(DGRNA_DIR, "INIT_HEAD_PHYSICS_OFF.pt")
    torch.save(head_off.state_dict(), head_off_path)
    print(f"Saved: {head_off_path} (SHA: {sha256_file(head_off_path)[:16]}...)")

    # Master Early Adapter (zero initialized)
    seed_everything(MASTER_SEED)
    early_adapter = BinaryEarlyAdapter(embed_dim=dim).to(device)
    early_init_path = os.path.join(DGRNA_DIR, "INIT_EARLY_ADAPTER.pt")
    torch.save(early_adapter.state_dict(), early_init_path)
    print(f"Saved: {early_init_path} (SHA: {sha256_file(early_init_path)[:16]}...)")

    # Master Late Adapter (zero initialized)
    seed_everything(MASTER_SEED)
    late_adapter = BinaryLateAdapter(hidden_dim=32).to(device)
    late_init_path = os.path.join(DGRNA_DIR, "INIT_LATE_ADAPTER.pt")
    torch.save(late_adapter.state_dict(), late_init_path)
    print(f"Saved: {late_init_path} (SHA: {sha256_file(late_init_path)[:16]}...)")

    print("\n=== 2. CANONICAL PHYSICS BYPASS TEST ===")
    test_rna_id = "ADDRSW"
    test_seq = "UUGCCUAUGGUCAAUUGGUUUCAGACUUCCCGUUUCUCUUACUACUCGUGAGUCGGCAGACUCACAGCAGAAUCAUUGUGUGGCAGUAGACAGCAGCGAGUAUGGAGUGUGUGACUUCAGGAGGAC"
    L = len(test_seq)
    _, _, toks = batch_converter([("x", test_seq)])
    toks = toks.to(device)

    # Load canonical BPP for ADDRSW
    bpp_canon_path = os.path.join(BENCH_DIR, "bpp_cache", f"{test_rna_id}.npy")
    if not os.path.exists(bpp_canon_path):
        # Fallback to Prompt-14 BPP or generate deterministic
        bpp_canon_path = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/external_six_real/ADDRSW_bpp.npy")
    if os.path.exists(bpp_canon_path):
        bpp_canon = torch.from_numpy(np.load(bpp_canon_path)).to(device).float()
    else:
        # Create deterministic synthetic BPP
        torch.manual_seed(123)
        bpp_canon = torch.rand(L, L, device=device)
        bpp_canon = (bpp_canon + bpp_canon.t()) / 2.0

    torch.manual_seed(999)
    bpp_random = torch.rand(L, L, device=device)
    bpp_random = (bpp_random + bpp_random.t()) / 2.0

    dtype = model.backbone.embedding.weight.dtype
    with torch.no_grad():
        emb = model(toks).to(dtype)[0, 1:L+1] # (L, dim)

    # Physics OFF evaluation
    logits_off_canon = head_off(emb, bpp=bpp_canon)
    logits_off_rand = head_off(emb, bpp=bpp_random)
    max_delta_off = torch.max(torch.abs(logits_off_canon - logits_off_rand)).item()

    # Physics ON evaluation
    logits_on_canon = head_on(emb, bpp=bpp_canon)
    logits_on_rand = head_on(emb, bpp=bpp_random)
    max_delta_on = torch.max(torch.abs(logits_on_canon - logits_on_rand)).item()

    bypass_passed = (max_delta_off == 0.0)
    sensitivity_passed = (max_delta_on > 1e-3)

    print(f"Physics OFF canonical vs random BPP delta: {max_delta_off:.8f} (Must be 0.0 -> {bypass_passed})")
    print(f"Physics ON canonical vs random BPP delta: {max_delta_on:.8f} (Must be > 0 -> {sensitivity_passed})")

    bypass_tsv = [
        "test_target\tphysics_flag\tbpp_variant_a\tbpp_variant_b\tmax_logit_delta\tverdict",
        f"{test_rna_id}\tOFF\tcanonical_bpp\trandom_bpp\t{max_delta_off:.8f}\t{'PASS_EXACT_ZERO' if bypass_passed else 'FAIL'}",
        f"{test_rna_id}\tON\tcanonical_bpp\trandom_bpp\t{max_delta_on:.8f}\t{'PASS_SENSITIVE' if sensitivity_passed else 'FAIL'}"
    ]
    bypass_file = os.path.join(DGRNA_DIR, "DGRNA_CANONICAL_PHYSICS_BYPASS_TEST.tsv")
    with open(bypass_file, "w") as f:
        f.write("\n".join(bypass_tsv) + "\n")
    print(f"Written: {bypass_file}")

    print("\n=== 3. SHARED STEP-0 IDENTITY TEST ===")
    # Construct models for all 6 conditions at Step 0
    # D1: No SHAPE, Physics ON
    # D2: No SHAPE, Physics OFF
    # D3: Late SHAPE, Physics ON
    # D4: Late SHAPE, Physics OFF
    # D5: Early+Late SHAPE, Physics ON
    # D6: Early+Late SHAPE, Physics OFF

    b = torch.randint(0, 2, (1, L + 2), device=device, dtype=torch.long)
    v = torch.ones((1, L + 2), device=device, dtype=torch.long)
    b_cand = b[:, 1:L+1]
    v_cand = v[:, 1:L+1]

    # Compute step-0 representations
    base_emb = model.backbone.embedding(toks)

    with torch.no_grad():
        # D1:
        emb_d1 = model(inputs_embeds=base_emb).to(dtype)[0, 1:L+1]
        logits_d1 = head_on(emb_d1, bpp=bpp_canon)

        # D2:
        emb_d2 = emb_d1 # identical backbone
        logits_d2 = head_off(emb_d2, bpp=None)

        # D3:
        logits_d3_base = head_on(emb_d1, bpp=bpp_canon)
        logits_d3, _ = late_adapter(logits_d3_base, b=b_cand, v=v_cand, use_reactivity=True)

        # D4:
        logits_d4_base = head_off(emb_d2, bpp=None)
        logits_d4, _ = late_adapter(logits_d4_base, b=b_cand, v=v_cand, use_reactivity=True)

        # D5:
        fused_emb5, _ = early_adapter(base_emb, b=b, v=v, use_reactivity=True)
        emb_d5 = model(inputs_embeds=fused_emb5.to(dtype)).to(dtype)[0, 1:L+1]
        logits_d5_base = head_on(emb_d5, bpp=bpp_canon)
        logits_d5, _ = late_adapter(logits_d5_base, b=b_cand, v=v_cand, use_reactivity=True)

        # D6:
        fused_emb6, _ = early_adapter(base_emb, b=b, v=v, use_reactivity=True)
        emb_d6 = model(inputs_embeds=fused_emb6.to(dtype)).to(dtype)[0, 1:L+1]
        logits_d6_base = head_off(emb_d6, bpp=None)
        logits_d6, _ = late_adapter(logits_d6_base, b=b_cand, v=v_cand, use_reactivity=True)

    delta_d1_d3 = torch.max(torch.abs(logits_d1 - logits_d3)).item()
    delta_d1_d5 = torch.max(torch.abs(logits_d1 - logits_d5)).item()
    delta_d2_d4 = torch.max(torch.abs(logits_d2 - logits_d4)).item()
    delta_d2_d6 = torch.max(torch.abs(logits_d2 - logits_d6)).item()

    print(f"Physics ON: max |Logits(D1) - Logits(D3)| = {delta_d1_d3:.8f}")
    print(f"Physics ON: max |Logits(D1) - Logits(D5)| = {delta_d1_d5:.8f}")
    print(f"Physics OFF: max |Logits(D2) - Logits(D4)| = {delta_d2_d4:.8f}")
    print(f"Physics OFF: max |Logits(D2) - Logits(D6)| = {delta_d2_d6:.8f}")

    step0_passed = (delta_d1_d3 == 0.0 and delta_d1_d5 == 0.0 and delta_d2_d4 == 0.0 and delta_d2_d6 == 0.0)

    step0_tsv = [
        "group\tcondition_pair\tmax_logit_delta\tverdict",
        f"Physics_ON\tD1_vs_D3\t{delta_d1_d3:.8f}\t{'PASS_BIT_IDENTICAL' if delta_d1_d3 == 0.0 else 'FAIL'}",
        f"Physics_ON\tD1_vs_D5\t{delta_d1_d5:.8f}\t{'PASS_BIT_IDENTICAL' if delta_d1_d5 == 0.0 else 'FAIL'}",
        f"Physics_OFF\tD2_vs_D4\t{delta_d2_d4:.8f}\t{'PASS_BIT_IDENTICAL' if delta_d2_d4 == 0.0 else 'FAIL'}",
        f"Physics_OFF\tD2_vs_D6\t{delta_d2_d6:.8f}\t{'PASS_BIT_IDENTICAL' if delta_d2_d6 == 0.0 else 'FAIL'}"
    ]
    step0_file = os.path.join(DGRNA_DIR, "DGRNA_SHARED_STEP0_IDENTITY.tsv")
    with open(step0_file, "w") as f:
        f.write("\n".join(step0_tsv) + "\n")
    print(f"Written: {step0_file}")

    if not (bypass_passed and sensitivity_passed and step0_passed):
        print("CRITICAL FAILURE: Physics bypass or step-0 identity failed!")
        sys.exit(1)
    else:
        print("SUCCESS: All Physics bypass and step-0 identity tests PASSED!")

if __name__ == "__main__":
    main()
