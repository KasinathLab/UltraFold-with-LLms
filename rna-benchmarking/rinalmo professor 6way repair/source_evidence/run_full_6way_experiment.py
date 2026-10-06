#!/usr/bin/env python3
"""
run_full_6way_experiment.py — Real 6-Way Matrix Training & Evaluation on Matched Subset.

Conditions:
  C1: No SHAPE, Physics ON
  C2: No SHAPE, Physics OFF
  C3: SHAPE before head only, Physics ON
  C4: SHAPE before head only, Physics OFF
  C5: SHAPE into RiNALMo + before head, Physics ON
  C6: SHAPE into RiNALMo + before head, Physics OFF

Specifications:
- Terminology: Training/dev dataset uses SYNTHETIC_BINARY_REACTIVITY_PROXY.
  Authentic wet-lab measurements are exclusively in the six-real diagnostic panel.
- RiNALMo Backbone: multimolecule/rinalmo-giga-ss (FROZEN, eval mode).
  Architecture: "Frozen RiNALMo-giga-ss backbone + trained pair head".
- Subset: 33,356 Train RNAs, 1,756 Dev RNAs (L <= 1022 nt, token length <= 1024).
- 3 Epochs per condition consuming exact Prompt-14 epoch orders.
- Loss: BCEWithLogitsLoss(pos_weight=50.0) on upper triangle (j - i >= 4).
- Optimizer: AdamW(lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01), clip_norm=1.0.
- Checkpointing: epoch_1.pt, epoch_2.pt, epoch_3.pt, best.pt (selected by DEV MACRO-F1 only).
- Independent atomic resumability after each completed epoch.
- Authentic Six-Real Diagnostic evaluated only on best checkpoint.
"""

import os
import sys
import json
import time
import math
import hashlib
import argparse
import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict

BENCH_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking"
REPAIR_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/rinalmo professor 6way repair"
HF_MODEL_DIR = "/home/vemu9934/.cache/huggingface/hub/models--multimolecule--rinalmo-giga-ss/snapshots/91fb955de36712b0910b4ea058bb08679eb6edf9"
BPP_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/prompt fourteen/run_20260827_071151/full_run/bpp"
EPOCH_ORDERS_DIR = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/prompt fourteen/run_20260827_071151/full_run/epoch_orders"
DATASET_PATH = "/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/dataset_35374_plus_22_WITH_SHAPE.json"

sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(REPAIR_DIR, "source_evidence"))

from multimolecule import RiNALMoForSecondaryStructurePrediction, RnaTokenizer
from rinalmo_probe_head import RiNALMoProbeHead
from rinalmo_binary_adapter import (
    encode_binary_reactivity,
    RiNALMoBinaryEarlyAdapter,
    RiNALMoBinaryLateAdapter,
)

MASTER_SEED = 20260912
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CONDITIONS = [
    {
        "cid": "C1",
        "shape_placement": "No SHAPE",
        "physics": "ON",
        "use_early": False,
        "use_late": False,
        "physics_on": True,
        "init_head": "INIT_PHYSICS_ON.pt",
    },
    {
        "cid": "C2",
        "shape_placement": "No SHAPE",
        "physics": "OFF",
        "use_early": False,
        "use_late": False,
        "physics_on": False,
        "init_head": "INIT_PHYSICS_OFF.pt",
    },
    {
        "cid": "C3",
        "shape_placement": "Before head only",
        "physics": "ON",
        "use_early": False,
        "use_late": True,
        "physics_on": True,
        "init_head": "INIT_PHYSICS_ON.pt",
        "init_late": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "C4",
        "shape_placement": "Before head only",
        "physics": "OFF",
        "use_early": False,
        "use_late": True,
        "physics_on": False,
        "init_head": "INIT_PHYSICS_OFF.pt",
        "init_late": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "C5",
        "shape_placement": "Into RiNALMo + before head",
        "physics": "ON",
        "use_early": True,
        "use_late": True,
        "physics_on": True,
        "init_head": "INIT_PHYSICS_ON.pt",
        "init_early": "INIT_EARLY_ADAPTER.pt",
        "init_late": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "C6",
        "shape_placement": "Into RiNALMo + before head",
        "physics": "OFF",
        "use_early": True,
        "use_late": True,
        "physics_on": False,
        "init_head": "INIT_PHYSICS_OFF.pt",
        "init_early": "INIT_EARLY_ADAPTER.pt",
        "init_late": "INIT_LATE_ADAPTER.pt",
    },
]

SIX_REAL_TARGETS = [
    {
        "id": "ADDRSW",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/ADDRSW/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/ADDRSW/ADDRSW.shape"),
        "bpp_file": os.path.join(BPP_DIR, "ADDRSW_bpp.npy"),
    },
    {
        "id": "CIDGMP",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/CIDGMP/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/CIDGMP/CIDGMP.shape"),
        "bpp_file": os.path.join(BPP_DIR, "CIDGMP_bpp.npy"),
    },
    {
        "id": "HCV_domain2",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/HCV_domain2/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/HCV_domain2/HCV_domain2.shape"),
        "bpp_file": os.path.join(BPP_DIR, "HCV_domain2_bpp.npy"),
    },
    {
        "id": "GLYCFN",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/GLYCFN/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/GLYCFN/GLYCFN.shape"),
        "bpp_file": os.path.join(BPP_DIR, "GLYCFN_bpp.npy"),
    },
    {
        "id": "ASH1-E2A",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/ASH1-E2A/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/ASH1-E2A/ASH1-E2A.shape"),
        "bpp_file": os.path.join(BPP_DIR, "ASH1-E2A_bpp.npy"),
    },
    {
        "id": "RPS28B_UTR",
        "gold_json": os.path.join(BENCH_DIR, "shape_benchmark/data/RPS28B/gold.json"),
        "shape_file": os.path.join(BENCH_DIR, "shape_benchmark/data/RPS28B/RPS28B.shape"),
        "bpp_file": os.path.join(BPP_DIR, "RPS28B_UTR_bpp.npy"),
    },
]


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def compute_pair_metrics(pred_pairs, gold_pairs):
    tp = len(pred_pairs & gold_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)
    p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2.0 * p * r / (p + r) if (p + r) > 0.0 else (1.0 if (tp + fp + fn) == 0 else 0.0)
    return tp, fp, fn, p, r, f1


def decode_pairs_deployed(logits, tau=0.5, min_sep=4):
    """
    Canonical benchmark decoder:
    Sigmoid logits >= tau, upper triangle j - i >= min_sep.
    """
    prob = torch.sigmoid(logits)
    L = prob.shape[0]
    pred_pairs = set()
    coords = torch.nonzero(prob >= tau, as_tuple=False)
    for row in coords:
        i, j = row[0].item(), row[1].item()
        if j - i >= min_sep:
            pred_pairs.add((i, j))
    return pred_pairs


class ExperimentRunner:
    def __init__(self, device_str="cuda"):
        self.device = torch.device(device_str)
        print(f"Initializing ExperimentRunner on device: {self.device}")
        
        # Load RiNALMo Model & Tokenizer
        print(f"Loading RiNALMo backbone from: {HF_MODEL_DIR}")
        self.tokenizer = RnaTokenizer.from_pretrained(HF_MODEL_DIR)
        self.backbone = RiNALMoForSecondaryStructurePrediction.from_pretrained(HF_MODEL_DIR).to(self.device).eval()
        self.backbone.model.embeddings.token_dropout = False
        self.backbone.config.token_dropout = False
        for p in self.backbone.parameters():
            p.requires_grad = False
        print("RiNALMo backbone loaded and strictly frozen (eval mode).")

        # Load ID lists
        with open(os.path.join(REPAIR_DIR, "RINALMO_MATCHED_TRAIN_IDS.txt")) as f:
            self.train_ids = [line.strip() for line in f if line.strip()]
        with open(os.path.join(REPAIR_DIR, "RINALMO_MATCHED_DEV_IDS.txt")) as f:
            self.dev_ids = [line.strip() for line in f if line.strip()]
        print(f"Matched Train IDs: {len(self.train_ids)}, Matched Dev IDs: {len(self.dev_ids)}")

        # Load filtered epoch orders
        self.epoch_orders = {}
        train_set = set(self.train_ids)
        for ep in (1, 2, 3):
            order_path = os.path.join(EPOCH_ORDERS_DIR, f"epoch_{ep}.tsv")
            with open(order_path, "r") as f:
                lines = [line.strip().split("\t") for line in f if line.strip()]
            data_rows = lines[1:] # Skip header
            raw_ids = [r[1] for r in data_rows]
            filtered = [rid for rid in raw_ids if rid in train_set]
            assert len(filtered) == 33356, f"Epoch {ep} filtered count is {len(filtered)}, expected 33356"
            self.epoch_orders[ep] = filtered
            print(f"Epoch {ep} order loaded: {len(filtered)} RNAs.")

        # Load full dataset into memory
        print(f"Loading dataset: {DATASET_PATH}")
        with open(DATASET_PATH) as f:
            full_data = json.load(f)
        self.data_by_id = {row["id"]: row for row in full_data}
        print(f"Dataset indexed: {len(self.data_by_id)} total RNAs in database.")

        # Pre-encode synthetic binary reactivity proxy for train and dev
        print("Pre-encoding synthetic binary reactivity proxy for matched dataset...")
        t0 = time.time()
        self.binary_shape_cache = {}
        for rid in set(self.train_ids + self.dev_ids):
            row = self.data_by_id[rid]
            raw_react = row.get("reactivity", None)
            b, v = encode_binary_reactivity(raw_react)
            self.binary_shape_cache[rid] = (b, v)
        print(f"Pre-encoded {len(self.binary_shape_cache)} synthetic binary reactivity proxies in {time.time() - t0:.2f}s.")

    def build_condition_modules(self, cond):
        cid = cond["cid"]
        phys_on = cond["physics_on"]
        use_early = cond["use_early"]
        use_late = cond["use_late"]

        head = RiNALMoProbeHead(in_dim=1280, hidden=128, physics=phys_on).to(self.device)
        early = RiNALMoBinaryEarlyAdapter(embed_dim=1280).to(self.device) if use_early else None
        late = RiNALMoBinaryLateAdapter(hidden_dim=32).to(self.device) if use_late else None

        # Load matched deterministic initializations
        head_path = os.path.join(REPAIR_DIR, cond["init_head"])
        head.load_state_dict(torch.load(head_path, map_location=self.device))
        print(f"[{cid}] Loaded matched head initialization: {cond['init_head']}")

        if use_early:
            early_path = os.path.join(REPAIR_DIR, cond["init_early"])
            early.load_state_dict(torch.load(early_path, map_location=self.device))
            print(f"[{cid}] Loaded matched early adapter initialization: {cond['init_early']}")

        if use_late:
            late_path = os.path.join(REPAIR_DIR, cond["init_late"])
            late.load_state_dict(torch.load(late_path, map_location=self.device))
            print(f"[{cid}] Loaded matched late adapter initialization: {cond['init_late']}")

        # Trainable parameters
        trainable_params = list(head.parameters())
        if use_early:
            trainable_params += list(early.parameters())
        if use_late:
            trainable_params += list(late.parameters())

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=1e-4,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        )

        n_params = sum(p.numel() for p in trainable_params if p.requires_grad)
        print(f"[{cid}] Trainable parameter count: {n_params:,}")

        return head, early, late, optimizer, n_params

    def forward_sample(self, cond, head, early, late, rna_id, is_train=True):
        row = self.data_by_id[rna_id]
        seq = row["sequence"]
        L = len(seq)

        enc = self.tokenizer(seq, return_tensors="pt")
        input_ids = enc["input_ids"].to(self.device) # (1, T)
        T = input_ids.shape[1]

        # Physics handling
        bpp_tensor = None
        if cond["physics_on"]:
            bpp_path = os.path.join(BPP_DIR, f"{rna_id}_bpp.npy")
            bpp_np = np.load(bpp_path)
            bpp_tensor = torch.from_numpy(bpp_np).unsqueeze(0).to(self.device).float()

        # SHAPE handling
        if cond["use_early"] or cond["use_late"]:
            b_res, v_res = self.binary_shape_cache[rna_id]
            b_res_t = torch.from_numpy(b_res).unsqueeze(0).to(self.device).long()
            v_res_t = torch.from_numpy(v_res).unsqueeze(0).to(self.device).long()

            if cond["use_early"]:
                b_tok = torch.zeros(1, T, dtype=torch.long, device=self.device)
                v_tok = torch.zeros(1, T, dtype=torch.long, device=self.device)
                b_tok[0, 1:1+L] = b_res_t[0]
                v_tok[0, 1:1+L] = v_res_t[0]
                word_embeds = self.backbone.model.embeddings.word_embeddings(input_ids)
                fused_embeds, _ = early(word_embeds, b_tok, v_tok)
                h = self.backbone.model(inputs_embeds=fused_embeds).last_hidden_state[:, 1:1+L, :].float()
            else:
                with torch.no_grad():
                    h = self.backbone.model(input_ids=input_ids).last_hidden_state[:, 1:1+L, :].float()
        else:
            with torch.no_grad():
                h = self.backbone.model(input_ids=input_ids).last_hidden_state[:, 1:1+L, :].float()

        logits = head(h, bpp=bpp_tensor)

        if cond["use_late"]:
            logits, _ = late(logits, b_res_t, v_res_t)

        return logits, L, row["pairs"]

    def evaluate_dev(self, cond, head, early, late):
        head.eval()
        if early: early.eval()
        if late: late.eval()

        per_rna_records = []
        total_tp, total_fp, total_fn = 0, 0, 0

        with torch.no_grad():
            for rna_id in self.dev_ids:
                row = self.data_by_id[rna_id]
                seq = row["sequence"]
                L = len(seq)
                gold_pairs = {(i, j) for (i, j) in row["pairs"] if (j - i >= 4)}

                logits, _, _ = self.forward_sample(cond, head, early, late, rna_id, is_train=False)
                pred_pairs = decode_pairs_deployed(logits[0], tau=0.5, min_sep=4)

                tp, fp, fn, p, r, f1 = compute_pair_metrics(pred_pairs, gold_pairs)
                total_tp += tp
                total_fp += fp
                total_fn += fn
                per_rna_records.append({
                    "rna_id": rna_id,
                    "length": L,
                    "gold_pairs": len(gold_pairs),
                    "pred_pairs": len(pred_pairs),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                })

        macro_f1 = float(np.mean([rec["f1"] for rec in per_rna_records]))
        denom = 2 * total_tp + total_fp + total_fn
        micro_f1 = float(2 * total_tp / denom) if denom > 0 else 0.0

        return macro_f1, micro_f1, per_rna_records

    def evaluate_six_real(self, cond, head, early, late):
        head.eval()
        if early: early.eval()
        if late: late.eval()

        results = []
        with torch.no_grad():
            for target in SIX_REAL_TARGETS:
                rid = target["id"]
                with open(target["gold_json"]) as f:
                    gold_info = json.load(f)
                seq = gold_info["sequence"]
                L = len(seq)
                gold_pairs = {(i, j) for (i, j) in gold_info["pairs"] if (j - i >= 4)}

                # BPP
                bpp_tensor = None
                if cond["physics_on"]:
                    bpp_np = np.load(target["bpp_file"])
                    bpp_tensor = torch.from_numpy(bpp_np).unsqueeze(0).to(self.device).float()

                # Authentic wet-lab SHAPE
                b_res_t, v_res_t = None, None
                if cond["use_early"] or cond["use_late"]:
                    # Read authentic wet-lab .shape file
                    shape_vals = []
                    with open(target["shape_file"]) as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 2:
                                shape_vals.append(float(parts[1]))
                    assert len(shape_vals) == L, f"SHAPE length {len(shape_vals)} != RNA length {L} for {rid}"
                    b_res, v_res = encode_binary_reactivity(shape_vals)
                    b_res_t = torch.from_numpy(b_res).unsqueeze(0).to(self.device).long()
                    v_res_t = torch.from_numpy(v_res).unsqueeze(0).to(self.device).long()

                enc = self.tokenizer(seq, return_tensors="pt")
                input_ids = enc["input_ids"].to(self.device)
                T = input_ids.shape[1]

                if cond["use_early"]:
                    b_tok = torch.zeros(1, T, dtype=torch.long, device=self.device)
                    v_tok = torch.zeros(1, T, dtype=torch.long, device=self.device)
                    b_tok[0, 1:1+L] = b_res_t[0]
                    v_tok[0, 1:1+L] = v_res_t[0]
                    word_embeds = self.backbone.model.embeddings.word_embeddings(input_ids)
                    fused_embeds, _ = early(word_embeds, b_tok, v_tok)
                    h = self.backbone.model(inputs_embeds=fused_embeds).last_hidden_state[:, 1:1+L, :].float()
                else:
                    h = self.backbone.model(input_ids=input_ids).last_hidden_state[:, 1:1+L, :].float()

                logits = head(h, bpp=bpp_tensor)
                if cond["use_late"]:
                    logits, _ = late(logits, b_res_t, v_res_t)

                pred_pairs = decode_pairs_deployed(logits[0], tau=0.5, min_sep=4)
                tp, fp, fn, p, r, f1 = compute_pair_metrics(pred_pairs, gold_pairs)
                results.append({
                    "target": rid,
                    "length": L,
                    "gold_pairs": len(gold_pairs),
                    "pred_pairs": len(pred_pairs),
                    "precision": p,
                    "recall": r,
                    "f1": f1,
                })

        macro_f1 = float(np.mean([r["f1"] for r in results]))
        return macro_f1, results

    def run_condition(self, cond):
        cid = cond["cid"]
        print(f"\n========================================================")
        print(f"STARTING FULL 3-EPOCH TRAINING: CONDITION {cid}")
        print(f"SHAPE Placement: {cond['shape_placement']} | Physics: {cond['physics']}")
        print(f"========================================================")

        cond_ckpt_dir = os.path.join(REPAIR_DIR, "checkpoints", cid)
        os.makedirs(cond_ckpt_dir, exist_ok=True)
        resumable_path = os.path.join(cond_ckpt_dir, "resumable_state.pt")

        head, early, late, optimizer, n_params = self.build_condition_modules(cond)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([50.0], device=self.device))

        start_epoch = 1
        best_dev_macro_f1 = -1.0
        best_epoch = -1
        epoch_history = []

        # Check resumability
        if os.path.exists(resumable_path):
            print(f"[{cid}] Found existing resumable state at: {resumable_path}")
            state = torch.load(resumable_path, map_location=self.device)
            head.load_state_dict(state["head_state_dict"])
            if early and state["early_state_dict"]:
                early.load_state_dict(state["early_state_dict"])
            if late and state["late_state_dict"]:
                late.load_state_dict(state["late_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            torch.set_rng_state(state["rng_state"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng_state"].cpu())
            start_epoch = state["completed_epoch"] + 1
            best_dev_macro_f1 = state["best_dev_macro_f1"]
            best_epoch = state["best_epoch"]
            epoch_history = state["epoch_history"]
            print(f"[{cid}] Resuming from completed epoch {state['completed_epoch']}. Best dev macro-F1 so far: {best_dev_macro_f1:.6f}")

        total_cond_t0 = time.time()

        for epoch in range(start_epoch, 4):
            print(f"\n--- [{cid}] Starting Epoch {epoch}/3 ---")
            head.train()
            if early: early.train()
            if late: late.train()

            epoch_order = self.epoch_orders[epoch]
            ep_t0 = time.time()
            running_loss = 0.0
            n_steps = len(epoch_order)

            for step_idx, rna_id in enumerate(epoch_order):
                logits, L, pairs = self.forward_sample(cond, head, early, late, rna_id, is_train=True)

                # Candidate upper triangle (j - i >= 4)
                mask = torch.triu(torch.ones(L, L, device=self.device, dtype=torch.bool), diagonal=4)
                target = torch.zeros(L, L, device=self.device, dtype=torch.float32)
                for i, j in pairs:
                    if j - i >= 4:
                        target[i, j] = 1.0

                cand_logits = logits[0, mask]
                cand_targets = target[mask]
                loss = criterion(cand_logits, cand_targets)

                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                params = list(head.parameters())
                if early: params += list(early.parameters())
                if late: params += list(late.parameters())
                torch.nn.utils.clip_grad_norm_(params, 1.0)

                optimizer.step()
                running_loss += loss.item()

                if (step_idx + 1) % 2000 == 0 or (step_idx + 1) == n_steps:
                    elapsed = time.time() - ep_t0
                    steps_per_sec = (step_idx + 1) / elapsed
                    cur_loss = running_loss / (step_idx + 1)
                    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    print(f"[{cid}] Epoch {epoch} [{step_idx+1}/{n_steps}] | Loss: {cur_loss:.4f} | Speed: {steps_per_sec:.1f} st/s | Peak VRAM: {vram_gb:.2f} GB")

            epoch_mean_loss = running_loss / n_steps
            epoch_time = time.time() - ep_t0
            peak_vram = torch.cuda.max_memory_allocated() / (1024**3)

            # Evaluate Dev set
            print(f"[{cid}] Epoch {epoch} complete. Evaluating on full matched dev set (1,756 RNAs)...")
            dev_t0 = time.time()
            dev_macro_f1, dev_micro_f1, dev_records = self.evaluate_dev(cond, head, early, late)
            dev_time = time.time() - dev_t0
            print(f"[{cid}] Epoch {epoch} Dev Eval in {dev_time:.1f}s | Dev Macro-F1: {dev_macro_f1:.6f} | Dev Micro-F1: {dev_micro_f1:.6f}")

            # Save epoch checkpoint
            epoch_ckpt_path = os.path.join(cond_ckpt_dir, f"epoch_{epoch}.pt")
            save_payload = {
                "cid": cid,
                "epoch": epoch,
                "head_state_dict": head.state_dict(),
                "early_state_dict": early.state_dict() if early else None,
                "late_state_dict": late.state_dict() if late else None,
                "train_mean_loss": epoch_mean_loss,
                "dev_macro_f1": dev_macro_f1,
                "dev_micro_f1": dev_micro_f1,
                "trainable_params": n_params,
            }
            torch.save(save_payload, epoch_ckpt_path)
            epoch_sha = sha256_file(epoch_ckpt_path)

            rec = {
                "epoch": epoch,
                "train_mean_loss": epoch_mean_loss,
                "dev_macro_f1": dev_macro_f1,
                "dev_micro_f1": dev_micro_f1,
                "rna_count": n_steps,
                "checkpoint_sha256": epoch_sha,
                "runtime_seconds": round(epoch_time + dev_time, 2),
                "peak_vram_gb": round(peak_vram, 2),
            }
            epoch_history.append(rec)

            # Checkpoint selection: DEV MACRO-F1 ONLY
            if dev_macro_f1 > best_dev_macro_f1:
                best_dev_macro_f1 = dev_macro_f1
                best_epoch = epoch
                best_ckpt_path = os.path.join(cond_ckpt_dir, "best.pt")
                torch.save(save_payload, best_ckpt_path)
                print(f"[{cid}] NEW BEST CHECKPOINT at Epoch {epoch} (Dev Macro-F1: {dev_macro_f1:.6f}). Saved to best.pt.")

                # Write dev prediction scores for best epoch
                scores_tsv = os.path.join(REPAIR_DIR, f"RINALMO_{cid}_DEV_SCORES.tsv")
                with open(scores_tsv, "w") as f:
                    f.write("rna_id\tlength\tgold_pairs\tpred_pairs\ttp\tfp\tfn\tprecision\trecall\tf1\n")
                    for r in dev_records:
                        f.write(f"{r['rna_id']}\t{r['length']}\t{r['gold_pairs']}\t{r['pred_pairs']}\t{r['tp']}\t{r['fp']}\t{r['fn']}\t{r['precision']:.6f}\t{r['recall']:.6f}\t{r['f1']:.6f}\n")

            # Write condition epoch results TSV
            cond_tsv = os.path.join(REPAIR_DIR, f"RINALMO_{cid}_EPOCH_RESULTS.tsv")
            with open(cond_tsv, "w") as f:
                f.write("epoch\ttrain_mean_loss\tdev_macro_f1\tdev_micro_f1\trna_count\tcheckpoint_sha256\truntime_seconds\tpeak_vram_gb\n")
                for r in epoch_history:
                    f.write(f"{r['epoch']}\t{r['train_mean_loss']:.6f}\t{r['dev_macro_f1']:.6f}\t{r['dev_micro_f1']:.6f}\t{r['rna_count']}\t{r['checkpoint_sha256']}\t{r['runtime_seconds']}\t{r['peak_vram_gb']}\n")

            # Save resumable state atomically
            resumable_payload = {
                "completed_epoch": epoch,
                "head_state_dict": head.state_dict(),
                "early_state_dict": early.state_dict() if early else None,
                "late_state_dict": late.state_dict() if late else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state(),
                "best_dev_macro_f1": best_dev_macro_f1,
                "best_epoch": best_epoch,
                "epoch_history": epoch_history,
            }
            tmp_resumable = resumable_path + ".tmp"
            torch.save(resumable_payload, tmp_resumable)
            os.replace(tmp_resumable, resumable_path)

        # 3 epochs complete. Evaluate best checkpoint on authentic Six-Real diagnostic panel
        print(f"\n[{cid}] Training complete. Evaluating BEST checkpoint (Epoch {best_epoch}) on Six-Real Diagnostic Panel...")
        best_state = torch.load(os.path.join(cond_ckpt_dir, "best.pt"), map_location=self.device)
        head.load_state_dict(best_state["head_state_dict"])
        if early and best_state["early_state_dict"]: early.load_state_dict(best_state["early_state_dict"])
        if late and best_state["late_state_dict"]: late.load_state_dict(best_state["late_state_dict"])

        six_real_macro_f1, six_real_records = self.evaluate_six_real(cond, head, early, late)
        print(f"[{cid}] Six-Real Diagnostic Macro-F1: {six_real_macro_f1:.6f}")

        six_real_tsv = os.path.join(REPAIR_DIR, f"RINALMO_{cid}_SIX_REAL_SCORES.tsv")
        with open(six_real_tsv, "w") as f:
            f.write("target\tlength\tgold_pairs\tpred_pairs\tprecision\trecall\tf1\n")
            for r in six_real_records:
                f.write(f"{r['target']}\t{r['length']}\t{r['gold_pairs']}\t{r['pred_pairs']}\t{r['precision']:.6f}\t{r['recall']:.6f}\t{r['f1']:.6f}\n")

        best_ckpt_sha = sha256_file(os.path.join(cond_ckpt_dir, "best.pt"))
        best_dev_rec = [r for r in epoch_history if r["epoch"] == best_epoch][0]
        cond_total_runtime = time.time() - total_cond_t0

        summary = {
            "condition": cid,
            "shape_placement": cond["shape_placement"],
            "physics": cond["physics"],
            "best_epoch": best_epoch,
            "dev_macro_f1": best_dev_rec["dev_macro_f1"],
            "dev_micro_f1": best_dev_rec["dev_micro_f1"],
            "six_real_macro_f1": six_real_macro_f1,
            "trainable_params": n_params,
            "runtime": f"{cond_total_runtime:.1f}s",
            "peak_vram": f"{best_dev_rec['peak_vram_gb']}GB",
            "best_checkpoint": f"checkpoints/{cid}/best.pt",
            "best_checkpoint_sha256": best_ckpt_sha,
        }
        return summary, six_real_records, epoch_history


def generate_consolidated_reports(results, all_six_real, all_epoch_histories):
    # 1. RINALMO_ALL_EPOCH_RESULTS.tsv
    all_ep_path = os.path.join(REPAIR_DIR, "RINALMO_ALL_EPOCH_RESULTS.tsv")
    with open(all_ep_path, "w") as f:
        f.write("condition\tepoch\ttrain_mean_loss\tdev_macro_f1\tdev_micro_f1\trna_count\tcheckpoint_sha256\truntime_seconds\tpeak_vram_gb\n")
        for cid, history in all_epoch_histories.items():
            for r in history:
                f.write(f"{cid}\t{r['epoch']}\t{r['train_mean_loss']:.6f}\t{r['dev_macro_f1']:.6f}\t{r['dev_micro_f1']:.6f}\t{r['rna_count']}\t{r['checkpoint_sha256']}\t{r['runtime_seconds']}\t{r['peak_vram_gb']}\n")
    print(f"Written consolidated epoch results to: {all_ep_path}")

    # 2. RINALMO_SIX_REAL_SCORES.tsv
    six_real_path = os.path.join(REPAIR_DIR, "RINALMO_SIX_REAL_SCORES.tsv")
    with open(six_real_path, "w") as f:
        f.write("condition\ttarget\tlength\tgold_pairs\tpred_pairs\tprecision\trecall\tf1\n")
        for cid, records in all_six_real.items():
            for r in records:
                f.write(f"{cid}\t{r['target']}\t{r['length']}\t{r['gold_pairs']}\t{r['pred_pairs']}\t{r['precision']:.6f}\t{r['recall']:.6f}\t{r['f1']:.6f}\n")
    print(f"Written consolidated six-real scores to: {six_real_path}")

    # 3. RINALMO_REAL_6WAY_RESULTS.tsv
    results_path = os.path.join(REPAIR_DIR, "RINALMO_REAL_6WAY_RESULTS.tsv")
    with open(results_path, "w") as f:
        cols = [
            "condition", "shape_placement", "physics", "best_epoch",
            "dev_macro_f1", "dev_micro_f1", "six_real_macro_f1",
            "trainable_params", "runtime", "peak_vram",
            "best_checkpoint", "best_checkpoint_sha256"
        ]
        f.write("\t".join(cols) + "\n")
        for r in results:
            row = [
                r["condition"], r["shape_placement"], r["physics"], str(r["best_epoch"]),
                f"{r['dev_macro_f1']:.6f}", f"{r['dev_micro_f1']:.6f}", f"{r['six_real_macro_f1']:.6f}",
                str(r["trainable_params"]), r["runtime"], r["peak_vram"],
                r["best_checkpoint"], r["best_checkpoint_sha256"]
            ]
            f.write("\t".join(row) + "\n")
    print(f"Written 6-way results to: {results_path}")

    # 4. RINALMO_REAL_6WAY_DELTAS.tsv
    # Only calculate one-factor matched deltas:
    # Physics: C1-C2, C3-C4, C5-C6
    # SHAPE under Physics ON: C3-C1, C5-C1, C5-C3
    # SHAPE under Physics OFF: C4-C2, C6-C2, C6-C4
    res_by_cid = {r["condition"]: r for r in results}
    delta_comparisons = [
        # (comparison_type, label, cond_A, cond_B) -> A minus B
        ("Physics Effect", "Physics ON vs OFF (No SHAPE)", "C1", "C2"),
        ("Physics Effect", "Physics ON vs OFF (SHAPE before head)", "C3", "C4"),
        ("Physics Effect", "Physics ON vs OFF (SHAPE early + late)", "C5", "C6"),
        ("SHAPE Effect (Physics ON)", "SHAPE late vs None (Physics ON)", "C3", "C1"),
        ("SHAPE Effect (Physics ON)", "SHAPE early+late vs None (Physics ON)", "C5", "C1"),
        ("SHAPE Effect (Physics ON)", "SHAPE early+late vs late only (Physics ON)", "C5", "C3"),
        ("SHAPE Effect (Physics OFF)", "SHAPE late vs None (Physics OFF)", "C4", "C2"),
        ("SHAPE Effect (Physics OFF)", "SHAPE early+late vs None (Physics OFF)", "C6", "C2"),
        ("SHAPE Effect (Physics OFF)", "SHAPE early+late vs late only (Physics OFF)", "C6", "C4"),
    ]

    deltas_path = os.path.join(REPAIR_DIR, "RINALMO_REAL_6WAY_DELTAS.tsv")
    with open(deltas_path, "w") as f:
        f.write("comparison_category\tcomparison_name\tcond_high\tcond_low\tdev_macro_f1_high\tdev_macro_f1_low\tdelta_dev_macro_f1\tsix_real_macro_f1_high\tsix_real_macro_f1_low\tdelta_six_real_macro_f1\n")
        for cat, name, cA, cB in delta_comparisons:
            rA = res_by_cid[cA]
            rB = res_by_cid[cB]
            delta_dev = rA["dev_macro_f1"] - rB["dev_macro_f1"]
            delta_six = rA["six_real_macro_f1"] - rB["six_real_macro_f1"]
            f.write(f"{cat}\t{name}\t{cA}\t{cB}\t{rA['dev_macro_f1']:.6f}\t{rB['dev_macro_f1']:.6f}\t{delta_dev:+.6f}\t{rA['six_real_macro_f1']:.6f}\t{rB['six_real_macro_f1']:.6f}\t{delta_six:+.6f}\n")
    print(f"Written one-factor matched deltas to: {deltas_path}")


def main():
    parser = argparse.ArgumentParser(description="Run real 6-way matrix training.")
    parser.add_argument("--condition", type=str, default="all", help="Specific condition to run (C1..C6) or all")
    parser.add_argument("--debug_steps", type=int, default=0, help="If > 0, run only this many train and dev steps for testing")
    args = parser.parse_args()

    runner = ExperimentRunner()

    conds_to_run = CONDITIONS if args.condition == "all" else [c for c in CONDITIONS if c["cid"] == args.condition]

    all_results = []
    all_six_real = {}
    all_epoch_histories = {}

    for cond in conds_to_run:
        if args.debug_steps > 0:
            # Temporarily slice orders and dev ids for testing
            for ep in (1, 2, 3):
                runner.epoch_orders[ep] = runner.epoch_orders[ep][:args.debug_steps]
            runner.dev_ids = runner.dev_ids[:args.debug_steps]

        summary, six_records, ep_history = runner.run_condition(cond)
        all_results.append(summary)
        all_six_real[cond["cid"]] = six_records
        all_epoch_histories[cond["cid"]] = ep_history

    if (args.condition == "all" or len(all_results) == 6) and args.debug_steps == 0:
        generate_consolidated_reports(all_results, all_six_real, all_epoch_histories)
        print("\nAll conditions successfully completed and reports generated!")


if __name__ == "__main__":
    main()
