#!/usr/bin/env python3
"""
execute_dgrna_preflights.py — Unified Gradient Audit and 2-Step Real Preflight Pilot for DGRNA 6-Way Matrix.
"""

import os
import sys
import json
import time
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

import benchmark_real as B
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, load_lora_state_dict
from dgrna_probe_head import DGRNAProbeHead
from binary_adapter import BinaryEarlyAdapter, BinaryLateAdapter
from binary_reactivity import encode_binary_reactivity

CONDITIONS = [
    {"id": "D1", "shape": "none", "physics": True,  "early": False, "late": False},
    {"id": "D2", "shape": "none", "physics": False, "early": False, "late": False},
    {"id": "D3", "shape": "late", "physics": True,  "early": False, "late": True},
    {"id": "D4", "shape": "late", "physics": False, "early": False, "late": True},
    {"id": "D5", "shape": "both", "physics": True,  "early": True,  "late": True},
    {"id": "D6", "shape": "both", "physics": False, "early": True,  "late": True},
]

def load_canonical_bpp(rna_id, L, device):
    p = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/full_run/bpp", f"{rna_id}_bpp.npy")
    if os.path.exists(p):
        arr = np.load(p)
        return torch.from_numpy(arr).to(device).float()
    p_six = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/external_six_real", f"{rna_id}_bpp.npy")
    if os.path.exists(p_six):
        arr = np.load(p_six)
        return torch.from_numpy(arr).to(device).float()
    raise FileNotFoundError(f"Canonical BPP not found for {rna_id}")

def setup_condition_modules(cond, model, device, dim):
    # Reset LoRA weights to master initialization
    lora_init = torch.load(os.path.join(DGRNA_DIR, "INIT_LORA.pt"), map_location=device)
    load_lora_state_dict(model, lora_init)

    # Setup Probe Head
    use_phys = cond["physics"]
    head = DGRNAProbeHead(in_dim=dim, hidden=128, n_blocks=4, kernel=5, use_physics=use_phys).to(device)
    head_init_file = "INIT_HEAD_PHYSICS_ON.pt" if use_phys else "INIT_HEAD_PHYSICS_OFF.pt"
    head.load_state_dict(torch.load(os.path.join(DGRNA_DIR, head_init_file), map_location=device))

    # Early adapter
    early_adapter = None
    if cond["early"]:
        early_adapter = BinaryEarlyAdapter(embed_dim=dim).to(device)
        early_adapter.load_state_dict(torch.load(os.path.join(DGRNA_DIR, "INIT_EARLY_ADAPTER.pt"), map_location=device))

    # Late adapter
    late_adapter = None
    if cond["late"]:
        late_adapter = BinaryLateAdapter(hidden_dim=32).to(device)
        late_adapter.load_state_dict(torch.load(os.path.join(DGRNA_DIR, "INIT_LATE_ADAPTER.pt"), map_location=device))

    return head, early_adapter, late_adapter

def get_trainable_params(model, head, early_adapter, late_adapter):
    params = []
    for n, p in model.named_parameters():
        if "lora_" in n and p.requires_grad:
            params.append(p)
    for p in head.parameters():
        if p.requires_grad:
            params.append(p)
    if early_adapter is not None:
        for p in early_adapter.parameters():
            if p.requires_grad:
                params.append(p)
    if late_adapter is not None:
        for p in late_adapter.parameters():
            if p.requires_grad:
                params.append(p)
    return params

def main():
    start_time = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== DGRNA PREFLIGHT PILOT & GRADIENT AUDIT ===", flush=True)
    print(f"Device: {device}", flush=True)

    sample_file = os.path.join(SRC_DIR, "preflight_samples.json")
    samples = json.load(open(sample_file))
    print(f"Samples loaded: {[s['id'] for s in samples]}", flush=True)

    bpps = {s["id"]: load_canonical_bpp(s["id"], len(s["sequence"]), device) for s in samples}

    print("Loading base DGRNA model...", flush=True)
    model, alphabet, dim = load_dgrna(device)
    for p in model.parameters():
        p.requires_grad_(False)

    print("Injecting LoRA adapters into base model...", flush=True)
    inject_lora(model, r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"), verbose=False)
    batch_converter = alphabet.get_batch_converter()

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(50.0, device=device))

    grad_audit_rows = [
        "condition\tfoundation_grads_none\tlora_grads_nonzero\thead_grads_nonzero\tearly_adapter_grads\tlate_adapter_grads\tverdict"
    ]
    preflight_rows = [
        "condition\trna_id\tstep\tloss\tlora_grad_norm\thead_grad_norm\tearly_grad_norm\tlate_grad_norm\tpeak_vram_gb"
    ]

    for cond_idx, cond in enumerate(CONDITIONS, 1):
        cid = cond["id"]
        t_cond = time.time()
        print(f"\n--- Condition {cid} ({cond_idx}/6): Shape={cond['shape']}, Physics={cond['physics']} ---", flush=True)

        head, early, late = setup_condition_modules(cond, model, device, dim)
        train_params = get_trainable_params(model, head, early, late)
        opt = torch.optim.AdamW(train_params, lr=2e-4)

        torch.cuda.reset_peak_memory_stats()

        for step_idx, s in enumerate(samples, 1):
            t_step = time.time()
            opt.zero_grad()
            seq = s["sequence"]
            L = len(seq)
            _, _, toks = batch_converter([("x", seq)])
            toks = toks.to(device)

            gold_pairs = {(a, b) for a, b in B.db_to_pairs(s["secondary_structure"]) if b - a >= B.MIN_SEP}
            tgt = torch.zeros(L, L, device=device, dtype=torch.float32)
            for a, b in gold_pairs:
                tgt[a, b] = 1.0
                tgt[b, a] = 1.0

            b_vec, v_vec = encode_binary_reactivity(s["reactivity"])
            b_t = torch.tensor(b_vec, device=device).unsqueeze(0)
            v_t = torch.tensor(v_vec, device=device).unsqueeze(0)
            b_tok = torch.zeros(1, L+2, device=device, dtype=torch.long)
            v_tok = torch.zeros(1, L+2, device=device, dtype=torch.long)
            b_tok[0, 1:L+1] = b_t[0]
            v_tok[0, 1:L+1] = v_t[0]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                base_emb = model.backbone.embedding(toks)
                if early is not None:
                    fused_emb, _ = early(base_emb, b=b_tok, v=v_tok, use_reactivity=True)
                    emb = model(inputs_embeds=fused_emb.to(model.backbone.embedding.weight.dtype))
                else:
                    emb = model(toks)

                emb_res = emb[0, 1:L+1]
                bpp = bpps[s["id"]] if cond["physics"] else None
                logits = head(emb_res, bpp=bpp)

                if late is not None:
                    logits, _ = late(logits, b=b_t, v=v_t, use_reactivity=True)

                mask = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=B.MIN_SEP)
                loss = criterion(logits[mask], tgt[mask])
            loss.backward()

            # Measure grad norms
            lora_norm = torch.norm(torch.stack([torch.norm(p.grad) for n, p in model.named_parameters() if "lora_" in n and p.grad is not None])).item()
            head_norm = torch.norm(torch.stack([torch.norm(p.grad) for p in head.parameters() if p.grad is not None])).item()
            early_norm = torch.norm(torch.stack([torch.norm(p.grad) for p in early.parameters() if p.grad is not None])).item() if early is not None else 0.0
            late_norm = torch.norm(torch.stack([torch.norm(p.grad) for p in late.parameters() if p.grad is not None])).item() if late is not None else 0.0

            # Gradient audit on step 1
            if step_idx == 1:
                foundation_none = True
                for n, p in model.named_parameters():
                    if "lora_" not in n:
                        if p.grad is not None and torch.count_nonzero(p.grad) > 0:
                            foundation_none = False
                            break
                lora_nonzero = (lora_norm > 0.0)
                head_nonzero = (head_norm > 0.0)
                early_status = "NONZERO" if (early is not None and early_norm > 0.0) else ("NOT_USED" if early is None else "ZERO")
                late_status = "NONZERO" if (late is not None and late_norm > 0.0) else ("NOT_USED" if late is None else "ZERO")
                v_audit = "PASSED" if (foundation_none and lora_nonzero and head_nonzero and 
                                      early_status in ["NONZERO", "NOT_USED"] and 
                                      late_status in ["NONZERO", "NOT_USED"]) else "FAILED"
                grad_audit_rows.append(f"{cid}\t{'TRUE' if foundation_none else 'FALSE'}\t{'TRUE' if lora_nonzero else 'FALSE'}\t{'TRUE' if head_nonzero else 'FALSE'}\t{early_status}\t{late_status}\t{v_audit}")

            opt.step()

            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
            dt_step = time.time() - t_step
            preflight_rows.append(f"{cid}\t{s['id']}\t{step_idx}\t{loss.item():.6f}\t{lora_norm:.6f}\t{head_norm:.6f}\t{early_norm:.6f}\t{late_norm:.6f}\t{peak_vram:.2f}")
            print(f"[{cid}] Step {step_idx} ({s['id']}) in {dt_step:.2f}s | Loss: {loss.item():.4f} | LoRA: {lora_norm:.4f} | Head: {head_norm:.4f} | Early: {early_norm:.4f} | Late: {late_norm:.4f} | VRAM: {peak_vram:.2f} GB", flush=True)

        print(f"[{cid}] Completed in {time.time()-t_cond:.2f}s", flush=True)

    # Save outputs
    grad_audit_file = os.path.join(DGRNA_DIR, "DGRNA_GRADIENT_AUDIT.tsv")
    with open(grad_audit_file, "w") as f:
        f.write("\n".join(grad_audit_rows) + "\n")
    print(f"\nWritten: {grad_audit_file}", flush=True)

    preflight_file = os.path.join(DGRNA_DIR, "DGRNA_FINAL_PREFLIGHT_2STEP.tsv")
    with open(preflight_file, "w") as f:
        f.write("\n".join(preflight_rows) + "\n")
    print(f"Written: {preflight_file}", flush=True)

    print(f"\nALL PREFLIGHTS & AUDITS COMPLETED SUCCESSFULLY IN {time.time()-start_time:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
