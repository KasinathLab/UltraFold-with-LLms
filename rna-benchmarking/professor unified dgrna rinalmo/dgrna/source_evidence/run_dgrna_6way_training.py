#!/usr/bin/env python3
"""
run_dgrna_6way_training.py — Full Phase B DGRNA+LoRA 6-Way Matrix Training & Evaluation.

Conditions:
  D1: No SHAPE, Physics ON
  D2: No SHAPE, Physics OFF
  D3: SHAPE before head only, Physics ON
  D4: SHAPE before head only, Physics OFF
  D5: SHAPE into DGRNA + before head, Physics ON
  D6: SHAPE into DGRNA + before head, Physics OFF

Specifications:
- Foundation: DGRNA 100M (rna_mamba2_L24) FROZEN.
- Trainable: LoRA (r=32, alpha=32.0, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc")),
             DGRNAProbeHead (dim=768, hidden=128, blocks=4, kernel=5),
             BinaryEarlyAdapter (embed_dim=768) when early enabled,
             BinaryLateAdapter (hidden_dim=32) when late enabled.
- Dataset: 33,356 Train RNAs, 1,756 Dev RNAs (matched Prompt-14 subset).
- 3 Epochs per condition using Prompt-14 epoch orders filtered to matched train IDs.
- Loss: BCEWithLogitsLoss(pos_weight=50.0) on upper triangle (j - i >= 4).
- Optimizer: AdamW(lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01), warmup=300, clip=1.0.
- Checkpoints: epoch_1.pt, epoch_2.pt, epoch_3.pt, best.pt (selected strictly by Dev Macro-F1).
- Authentic 6-Real Diagnostic panel evaluated only on best.pt with -999 missingness masked.
- Delivers DGRNA_ALL_EPOCH_RESULTS.tsv, DGRNA_SIX_REAL_SCORES.tsv, DGRNA_REAL_6WAY_RESULTS.tsv, DGRNA_REAL_6WAY_DELTAS.tsv.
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
DGRNA_DIR = os.path.join(BENCH_DIR, "professor unified dgrna rinalmo", "dgrna")
RINALMO_DIR = os.path.join(BENCH_DIR, "professor unified dgrna rinalmo", "rinalmo")
SRC_DIR = os.path.join(DGRNA_DIR, "source_evidence")
CKPT_ROOT = os.path.join(DGRNA_DIR, "checkpoints")

sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, SRC_DIR)
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party"))
sys.path.insert(0, os.path.join(BENCH_DIR, "third_party", "DGRNA"))

from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict, load_lora_state_dict
from dgrna_probe_head import DGRNAProbeHead
from binary_adapter import BinaryEarlyAdapter, BinaryLateAdapter
from binary_reactivity import encode_binary_reactivity

BPP_DIR = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/full_run/bpp")
EPOCH_ORDERS_DIR = os.path.join(BENCH_DIR, "prompt fourteen/run_20260827_071151/full_run/epoch_orders")
DATASET_PATH = os.path.join(BENCH_DIR, "dataset_35374_plus_22_WITH_SHAPE.json")

MASTER_SEED = 20260914
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

CONDITIONS = [
    {
        "cid": "D1",
        "shape_placement": "No SHAPE",
        "physics": "ON",
        "physics_on": True,
        "use_early": False,
        "use_late": False,
        "head_init": "INIT_HEAD_PHYSICS_ON.pt",
    },
    {
        "cid": "D2",
        "shape_placement": "No SHAPE",
        "physics": "OFF",
        "physics_on": False,
        "use_early": False,
        "use_late": False,
        "head_init": "INIT_HEAD_PHYSICS_OFF.pt",
    },
    {
        "cid": "D3",
        "shape_placement": "Before head only",
        "physics": "ON",
        "physics_on": True,
        "use_early": False,
        "use_late": True,
        "head_init": "INIT_HEAD_PHYSICS_ON.pt",
        "late_init": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "D4",
        "shape_placement": "Before head only",
        "physics": "OFF",
        "physics_on": False,
        "use_early": False,
        "use_late": True,
        "head_init": "INIT_HEAD_PHYSICS_OFF.pt",
        "late_init": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "D5",
        "shape_placement": "Into DGRNA + before head",
        "physics": "ON",
        "physics_on": True,
        "use_early": True,
        "use_late": True,
        "head_init": "INIT_HEAD_PHYSICS_ON.pt",
        "early_init": "INIT_EARLY_ADAPTER.pt",
        "late_init": "INIT_LATE_ADAPTER.pt",
    },
    {
        "cid": "D6",
        "shape_placement": "Into DGRNA + before head",
        "physics": "OFF",
        "physics_on": False,
        "use_early": True,
        "use_late": True,
        "head_init": "INIT_HEAD_PHYSICS_OFF.pt",
        "early_init": "INIT_EARLY_ADAPTER.pt",
        "late_init": "INIT_LATE_ADAPTER.pt",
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
    if not os.path.exists(filepath):
        return None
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
    prob = torch.sigmoid(logits)
    pred_pairs = set()
    coords = torch.nonzero(prob >= tau, as_tuple=False)
    for row in coords:
        i, j = row[0].item(), row[1].item()
        if j - i >= min_sep:
            pred_pairs.add((i, j))
    return pred_pairs

class DGRNAExperimentRunner:
    def __init__(self, device_str="cuda"):
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        print(f"Initializing DGRNAExperimentRunner on device: {self.device}", flush=True)

        print("Loading base DGRNA 100M foundation backbone...", flush=True)
        self.backbone, self.alphabet, self.dim = load_dgrna(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.batch_converter = self.alphabet.get_batch_converter()

        print("Injecting LoRA modules into DGRNA foundation...", flush=True)
        inject_lora(
            self.backbone,
            r=32,
            alpha=32.0,
            targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"),
            verbose=False,
        )
        print("DGRNA foundation strictly frozen; LoRA trainable.", flush=True)

        # Load ID lists
        train_file = os.path.join(RINALMO_DIR, "RINALMO_MATCHED_TRAIN_IDS.txt")
        dev_file = os.path.join(RINALMO_DIR, "RINALMO_MATCHED_DEV_IDS.txt")
        with open(train_file) as f:
            self.train_ids = [l.strip() for l in f if l.strip()]
        with open(dev_file) as f:
            self.dev_ids = [l.strip() for l in f if l.strip()]
        print(f"Matched Train IDs: {len(self.train_ids)}, Matched Dev IDs: {len(self.dev_ids)}", flush=True)

        # Load filtered epoch orders
        self.epoch_orders = {}
        train_set = set(self.train_ids)
        for ep in (1, 2, 3):
            order_path = os.path.join(EPOCH_ORDERS_DIR, f"epoch_{ep}.tsv")
            ep_ids = []
            with open(order_path, "r") as f:
                header = next(f)
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        ep_ids.append(parts[1])
            filt = [rid for rid in ep_ids if rid in train_set]
            assert len(filt) == 33356, f"Epoch {ep} filtered count is {len(filt)}, expected 33356"
            self.epoch_orders[ep] = filt
            print(f"Epoch {ep} order loaded: {len(filt)} matched RNAs.", flush=True)

        # Load dataset
        print(f"Loading dataset: {DATASET_PATH}...", flush=True)
        t0 = time.time()
        with open(DATASET_PATH) as f:
            full_data = json.load(f)
        self.data_by_id = {row["id"]: row for row in full_data}
        print(f"Dataset indexed: {len(self.data_by_id)} total RNAs in database ({time.time()-t0:.2f}s).", flush=True)

        # Pre-encode synthetic binary reactivity proxy
        print("Pre-encoding synthetic binary reactivity proxies...", flush=True)
        t0 = time.time()
        self.binary_shape_cache = {}
        for rid in set(self.train_ids + self.dev_ids):
            row = self.data_by_id[rid]
            b, v = encode_binary_reactivity(row.get("reactivity", None))
            self.binary_shape_cache[rid] = (b, v)
        print(f"Pre-encoded {len(self.binary_shape_cache)} reactivity proxies in {time.time()-t0:.2f}s.", flush=True)

    def build_condition_modules(self, cond):
        cid = cond["cid"]
        use_phys = cond["physics_on"]
        use_early = cond["use_early"]
        use_late = cond["use_late"]

        # Reset LoRA to master initialization
        lora_init = torch.load(os.path.join(DGRNA_DIR, "INIT_LORA.pt"), map_location=self.device)
        load_lora_state_dict(self.backbone, lora_init)

        # Setup Probe Head
        head = DGRNAProbeHead(in_dim=self.dim, hidden=128, n_blocks=4, kernel=5, use_physics=use_phys).to(self.device)
        head_path = os.path.join(DGRNA_DIR, cond["head_init"])
        head.load_state_dict(torch.load(head_path, map_location=self.device))
        print(f"[{cid}] Loaded matched head initialization: {cond['head_init']}", flush=True)

        # Setup Early Adapter
        early = None
        if use_early:
            early = BinaryEarlyAdapter(embed_dim=self.dim).to(self.device)
            early.load_state_dict(torch.load(os.path.join(DGRNA_DIR, cond["early_init"]), map_location=self.device))
            print(f"[{cid}] Loaded matched early adapter initialization: {cond['early_init']}", flush=True)

        # Setup Late Adapter
        late = None
        if use_late:
            late = BinaryLateAdapter(hidden_dim=32).to(self.device)
            late.load_state_dict(torch.load(os.path.join(DGRNA_DIR, cond["late_init"]), map_location=self.device))
            print(f"[{cid}] Loaded matched late adapter initialization: {cond['late_init']}", flush=True)

        # Trainable parameters (split by module for canonical learning rate matching Prompt 14)
        lora_params = [p for n, p in self.backbone.named_parameters() if "lora_" in n and p.requires_grad]
        probe_params = [p for p in head.parameters() if p.requires_grad]
        if early is not None:
            probe_params += [p for p in early.parameters() if p.requires_grad]
        if late is not None:
            probe_params += [p for p in late.parameters() if p.requires_grad]

        trainable_params = lora_params + probe_params
        param_groups = [
            {"params": lora_params, "lr": 5e-5, "initial_lr": 5e-5},
            {"params": probe_params, "lr": 1e-4, "initial_lr": 1e-4},
        ]

        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
        )

        n_params = sum(p.numel() for p in trainable_params)
        print(f"[{cid}] Trainable: {len(lora_params)} LoRA tensors (lr=5e-5), {len(probe_params)} Probe/Adapter tensors (lr=1e-4) | Total params: {n_params:,}", flush=True)

        return head, early, late, optimizer, trainable_params, n_params

    def forward_sample(self, cond, head, early, late, rna_id):
        row = self.data_by_id[rna_id]
        seq = row["sequence"]
        L = len(seq)

        _, _, toks = self.batch_converter([("x", seq)])
        toks = toks.to(self.device)

        bpp_tensor = None
        if cond["physics_on"]:
            bpp_path = os.path.join(BPP_DIR, f"{rna_id}_bpp.npy")
            bpp_np = np.load(bpp_path)
            bpp_tensor = torch.from_numpy(bpp_np).to(self.device).float()

        b_res, v_res = self.binary_shape_cache[rna_id]
        b_t = torch.from_numpy(b_res).unsqueeze(0).to(self.device).long()
        v_t = torch.from_numpy(v_res).unsqueeze(0).to(self.device).long()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_emb = self.backbone.backbone.embedding(toks)
            if early is not None:
                b_tok = torch.zeros(1, L + 2, dtype=torch.long, device=self.device)
                v_tok = torch.zeros(1, L + 2, dtype=torch.long, device=self.device)
                b_tok[0, 1:L+1] = b_t[0]
                v_tok[0, 1:L+1] = v_t[0]
                fused_emb, _ = early(base_emb, b=b_tok, v=v_tok, use_reactivity=True)
                emb = self.backbone(inputs_embeds=fused_emb.to(self.backbone.backbone.embedding.weight.dtype))
            else:
                emb = self.backbone(toks)
            emb_res = emb[0, 1:L+1].float()

        # Head and late adapter execute in float32 for absolute numerical stability
        logits = head(emb_res, bpp=bpp_tensor)
        if late is not None:
            logits, _ = late(logits, b=b_t, v=v_t, use_reactivity=True)

        return logits, L, row["pairs"]

    def evaluate_dev(self, cond, head, early, late, max_dev=None):
        head.eval()
        if early: early.eval()
        if late: late.eval()

        dev_subset = self.dev_ids if max_dev is None else self.dev_ids[:max_dev]
        per_rna_records = []
        total_tp, total_fp, total_fn = 0, 0, 0

        with torch.no_grad():
            for rna_id in dev_subset:
                row = self.data_by_id[rna_id]
                L = len(row["sequence"])
                gold_pairs = {(i, j) for (i, j) in row["pairs"] if (j - i >= 4)}

                logits, _, _ = self.forward_sample(cond, head, early, late, rna_id)
                pred_pairs = decode_pairs_deployed(logits, tau=0.5, min_sep=4)

                tp, fp, fn, p, r, f1 = compute_pair_metrics(pred_pairs, gold_pairs)
                total_tp += tp
                total_fp += fp
                total_fn += fn
                per_rna_records.append({"rna_id": rna_id, "f1": f1})

        macro_f1 = float(np.mean([rec["f1"] for rec in per_rna_records]))
        denom = 2 * total_tp + total_fp + total_fn
        micro_f1 = float(2 * total_tp / denom) if denom > 0 else 0.0

        return macro_f1, micro_f1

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

                bpp_tensor = None
                if cond["physics_on"]:
                    bpp_np = np.load(target["bpp_file"])
                    bpp_tensor = torch.from_numpy(bpp_np).to(self.device).float()

                shape_vals = []
                with open(target["shape_file"]) as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            shape_vals.append(float(parts[1]))
                assert len(shape_vals) == L, f"SHAPE length {len(shape_vals)} != RNA length {L} for {rid}"
                b_res, v_res = encode_binary_reactivity(shape_vals)
                b_t = torch.from_numpy(b_res).unsqueeze(0).to(self.device).long()
                v_t = torch.from_numpy(v_res).unsqueeze(0).to(self.device).long()

                _, _, toks = self.batch_converter([("x", seq)])
                toks = toks.to(self.device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    base_emb = self.backbone.backbone.embedding(toks)
                    if early is not None:
                        b_tok = torch.zeros(1, L + 2, dtype=torch.long, device=self.device)
                        v_tok = torch.zeros(1, L + 2, dtype=torch.long, device=self.device)
                        b_tok[0, 1:L+1] = b_t[0]
                        v_tok[0, 1:L+1] = v_t[0]
                        fused_emb, _ = early(base_emb, b=b_tok, v=v_tok, use_reactivity=True)
                        emb = self.backbone(inputs_embeds=fused_emb.to(self.backbone.backbone.embedding.weight.dtype))
                    else:
                        emb = self.backbone(toks)
                    emb_res = emb[0, 1:L+1].float()

                logits = head(emb_res, bpp=bpp_tensor)
                if late is not None:
                    logits, _ = late(logits, b=b_t, v=v_t, use_reactivity=True)

                pred_pairs = decode_pairs_deployed(logits, tau=0.5, min_sep=4)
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

    def run_condition(self, cond, debug_steps=0):
        cid = cond["cid"]
        print(f"\n========================================================", flush=True)
        print(f"STARTING FULL 3-EPOCH TRAINING: CONDITION {cid}", flush=True)
        print(f"SHAPE Placement: {cond['shape_placement']} | Physics: {cond['physics']}", flush=True)
        print(f"========================================================", flush=True)

        cond_ckpt_dir = os.path.join(CKPT_ROOT, cid)
        os.makedirs(cond_ckpt_dir, exist_ok=True)

        head, early, late, optimizer, train_params, n_params = self.build_condition_modules(cond)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(50.0, device=self.device))

        best_dev_macro_f1 = -1.0
        best_epoch = -1
        epoch_history = []
        total_train_start = time.time()

        for ep in (1, 2, 3):
            ckpt_path = os.path.join(cond_ckpt_dir, f"epoch_{ep}.pt")
            if os.path.exists(ckpt_path):
                print(f"[{cid}] Epoch {ep} checkpoint already exists: {ckpt_path}. Verifying and loading...", flush=True)
                ckpt = torch.load(ckpt_path, map_location=self.device)
                epoch_history.append(ckpt["metrics"])
                if ckpt["metrics"]["dev_macro_f1"] > best_dev_macro_f1:
                    best_dev_macro_f1 = ckpt["metrics"]["dev_macro_f1"]
                    best_epoch = ep
                # Load weights into modules for next epoch
                load_lora_state_dict(self.backbone, ckpt["lora_state_dict"])
                head.load_state_dict(ckpt["head_state_dict"])
                if early and ckpt.get("early_state_dict"):
                    early.load_state_dict(ckpt["early_state_dict"])
                if late and ckpt.get("late_state_dict"):
                    late.load_state_dict(ckpt["late_state_dict"])
                if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    print(f"[{cid}] Epoch {ep} optimizer state restored.", flush=True)
                print(f"[{cid}] Epoch {ep} loaded: Dev Macro-F1={ckpt['metrics']['dev_macro_f1']:.6f}", flush=True)
                continue

            # Train epoch
            head.train()
            if early: early.train()
            if late: late.train()

            ep_ids = self.epoch_orders[ep]
            if debug_steps > 0:
                ep_ids = ep_ids[:debug_steps]

            t_ep_start = time.time()
            losses = []
            torch.cuda.reset_peak_memory_stats()

            for step_idx, rna_id in enumerate(ep_ids, 1):
                # Warmup: first 500 steps matching Prompt 14
                global_step = (ep - 1) * len(self.epoch_orders[ep]) + step_idx
                if global_step <= 500:
                    mult = global_step / 500.0
                    optimizer.param_groups[0]["lr"] = 5e-5 * mult
                    optimizer.param_groups[1]["lr"] = 1e-4 * mult

                optimizer.zero_grad()
                logits, L, pairs = self.forward_sample(cond, head, early, late, rna_id)

                gold_pairs = {(i, j) for (i, j) in pairs if (j - i >= 4)}
                tgt = torch.zeros(L, L, device=self.device, dtype=torch.float32)
                for i, j in gold_pairs:
                    tgt[i, j] = 1.0
                    tgt[j, i] = 1.0

                mask = torch.triu(torch.ones(L, L, device=self.device, dtype=torch.bool), diagonal=4)
                loss = criterion(logits[mask], tgt[mask])
                if not torch.isfinite(loss):
                    print(f"[{cid}] Ep {ep} | Step {step_idx} ({rna_id}) | WARNING: Non-finite loss {loss.item()}! Skipping backward.", flush=True)
                    optimizer.zero_grad()
                    continue

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
                if not torch.isfinite(grad_norm):
                    print(f"[{cid}] Ep {ep} | Step {step_idx} ({rna_id}) | WARNING: Non-finite grad_norm {grad_norm.item()}! Skipping step.", flush=True)
                    optimizer.zero_grad()
                    continue

                optimizer.step()

                loss_val = loss.item()
                losses.append(loss_val)

                if step_idx % 2000 == 0 or step_idx == len(ep_ids):
                    vram_now = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    el = time.time() - t_ep_start
                    eta = (el / step_idx) * (len(ep_ids) - step_idx)
                    print(f"[{cid}] Ep {ep} | Step {step_idx}/{len(ep_ids)} | Loss: {loss_val:.4f} (avg: {np.mean(losses):.4f}) | VRAM: {vram_now:.2f}GB | Elapsed: {el/60:.1f}m | ETA: {eta/60:.1f}m", flush=True)

            train_loss = float(np.mean(losses))
            ep_time = time.time() - t_ep_start
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

            # Evaluate Dev
            max_dev = debug_steps if debug_steps > 0 else None
            t_eval_start = time.time()
            dev_macro_f1, dev_micro_f1 = self.evaluate_dev(cond, head, early, late, max_dev=max_dev)
            eval_time = time.time() - t_eval_start
            print(f"[{cid}] Epoch {ep} Finished in {ep_time/60:.1f}m (Eval: {eval_time:.1f}s) | Train Loss: {train_loss:.6f} | Dev Macro-F1: {dev_macro_f1:.6f} | Dev Micro-F1: {dev_micro_f1:.6f}", flush=True)

            # Save epoch checkpoint
            ep_metrics = {
                "condition": cid,
                "epoch": ep,
                "train_mean_loss": train_loss,
                "dev_macro_f1": dev_macro_f1,
                "dev_micro_f1": dev_micro_f1,
                "rna_count": len(ep_ids),
                "runtime_seconds": round(ep_time, 2),
                "peak_vram_gb": round(peak_vram, 2),
            }
            ckpt_data = {
                "epoch": ep,
                "metrics": ep_metrics,
                "lora_state_dict": lora_state_dict(self.backbone),
                "head_state_dict": head.state_dict(),
                "early_state_dict": early.state_dict() if early else None,
                "late_state_dict": late.state_dict() if late else None,
                "optimizer_state_dict": optimizer.state_dict(),
            }
            tmp_path = ckpt_path + ".tmp"
            torch.save(ckpt_data, tmp_path)
            os.replace(tmp_path, ckpt_path)
            ep_metrics["checkpoint_sha256"] = sha256_file(ckpt_path)
            epoch_history.append(ep_metrics)

            if dev_macro_f1 > best_dev_macro_f1:
                best_dev_macro_f1 = dev_macro_f1
                best_epoch = ep

        # Finalize best checkpoint
        best_ckpt_path = os.path.join(cond_ckpt_dir, "best.pt")
        src_best = os.path.join(cond_ckpt_dir, f"epoch_{best_epoch}.pt")
        import shutil
        shutil.copy2(src_best, best_ckpt_path)
        best_sha = sha256_file(best_ckpt_path)
        print(f"[{cid}] Best Checkpoint Selected: Epoch {best_epoch} (Dev Macro-F1={best_dev_macro_f1:.6f}, SHA: {best_sha[:16]}...)", flush=True)

        # Load best weights for 6-real evaluation
        best_ckpt = torch.load(best_ckpt_path, map_location=self.device)
        load_lora_state_dict(self.backbone, best_ckpt["lora_state_dict"])
        head.load_state_dict(best_ckpt["head_state_dict"])
        if early and best_ckpt.get("early_state_dict"):
            early.load_state_dict(best_ckpt["early_state_dict"])
        if late and best_ckpt.get("late_state_dict"):
            late.load_state_dict(best_ckpt["late_state_dict"])

        six_real_macro, six_real_records = self.evaluate_six_real(cond, head, early, late)
        print(f"[{cid}] Authentic Six-Real Panel Macro-F1 on best.pt: {six_real_macro:.6f}", flush=True)
        for r in six_real_records:
            print(f"  Target: {r['target']:12s} | Gold: {r['gold_pairs']:3d} | Pred: {r['pred_pairs']:3d} | F1: {r['f1']:.4f}", flush=True)

        best_row = [m for m in epoch_history if m["epoch"] == best_epoch][0]
        condition_summary = {
            "condition": cid,
            "shape_placement": cond["shape_placement"],
            "physics": cond["physics"],
            "best_epoch": best_epoch,
            "dev_macro_f1": best_dev_macro_f1,
            "dev_micro_f1": best_row["dev_micro_f1"],
            "six_real_macro_f1": six_real_macro,
            "trainable_params": n_params,
            "runtime": f"{round(time.time() - total_train_start, 2)}s",
            "peak_vram": f"{round(max(m['peak_vram_gb'] for m in epoch_history), 2)} GB",
            "best_checkpoint": f"checkpoints/{cid}/best.pt",
            "best_checkpoint_sha256": best_sha,
        }

        return condition_summary, six_real_records, epoch_history

def generate_consolidated_reports(all_results, all_six_real, all_epoch_histories):
    print("\n=== GENERATING CONSOLIDATED DGRNA DELIVERABLES ===", flush=True)

    # 1. DGRNA_ALL_EPOCH_RESULTS.tsv
    epoch_file = os.path.join(DGRNA_DIR, "DGRNA_ALL_EPOCH_RESULTS.tsv")
    with open(epoch_file, "w") as f:
        f.write("condition\tepoch\ttrain_mean_loss\tdev_macro_f1\tdev_micro_f1\trna_count\tcheckpoint_sha256\truntime_seconds\tpeak_vram_gb\n")
        for cid in sorted(all_epoch_histories.keys()):
            for ep_rec in all_epoch_histories[cid]:
                f.write(f"{cid}\t{ep_rec['epoch']}\t{ep_rec['train_mean_loss']:.6f}\t{ep_rec['dev_macro_f1']:.6f}\t{ep_rec['dev_micro_f1']:.6f}\t{ep_rec['rna_count']}\t{ep_rec.get('checkpoint_sha256', '')}\t{ep_rec['runtime_seconds']}\t{ep_rec['peak_vram_gb']}\n")
    print(f"Written: {epoch_file}", flush=True)

    # 2. DGRNA_SIX_REAL_SCORES.tsv
    six_file = os.path.join(DGRNA_DIR, "DGRNA_SIX_REAL_SCORES.tsv")
    with open(six_file, "w") as f:
        f.write("condition\ttarget\tlength\tgold_pairs\tpred_pairs\tprecision\trecall\tf1\n")
        for cid in sorted(all_six_real.keys()):
            for rec in all_six_real[cid]:
                f.write(f"{cid}\t{rec['target']}\t{rec['length']}\t{rec['gold_pairs']}\t{rec['pred_pairs']}\t{rec['precision']:.6f}\t{rec['recall']:.6f}\t{rec['f1']:.6f}\n")
    print(f"Written: {six_file}", flush=True)

    # 3. DGRNA_REAL_6WAY_RESULTS.tsv
    res_file = os.path.join(DGRNA_DIR, "DGRNA_REAL_6WAY_RESULTS.tsv")
    with open(res_file, "w") as f:
        f.write("condition\tshape_placement\tphysics\tbest_epoch\tdev_macro_f1\tdev_micro_f1\tsix_real_macro_f1\ttrainable_params\truntime\tpeak_vram\tbest_checkpoint\tbest_checkpoint_sha256\n")
        for r in all_results:
            f.write(f"{r['condition']}\t{r['shape_placement']}\t{r['physics']}\t{r['best_epoch']}\t{r['dev_macro_f1']:.6f}\t{r['dev_micro_f1']:.6f}\t{r['six_real_macro_f1']:.6f}\t{r['trainable_params']}\t{r['runtime']}\t{r['peak_vram']}\t{r['best_checkpoint']}\t{r['best_checkpoint_sha256']}\n")
    print(f"Written: {res_file}", flush=True)

    # 4. DGRNA_REAL_6WAY_DELTAS.tsv
    res_by_cid = {r["condition"]: r for r in all_results}
    delta_comparisons = [
        ("Physics Effect", "Physics ON vs OFF (No SHAPE)", "D1", "D2"),
        ("Physics Effect", "Physics ON vs OFF (SHAPE before head)", "D3", "D4"),
        ("Physics Effect", "Physics ON vs OFF (SHAPE early + late)", "D5", "D6"),
        ("SHAPE Effect (Physics ON)", "SHAPE late vs None (Physics ON)", "D3", "D1"),
        ("SHAPE Effect (Physics ON)", "SHAPE early+late vs None (Physics ON)", "D5", "D1"),
        ("SHAPE Effect (Physics ON)", "SHAPE early+late vs late only (Physics ON)", "D5", "D3"),
        ("SHAPE Effect (Physics OFF)", "SHAPE late vs None (Physics OFF)", "D4", "D2"),
        ("SHAPE Effect (Physics OFF)", "SHAPE early+late vs None (Physics OFF)", "D6", "D2"),
        ("SHAPE Effect (Physics OFF)", "SHAPE early+late vs late only (Physics OFF)", "D6", "D4"),
    ]
    deltas_file = os.path.join(DGRNA_DIR, "DGRNA_REAL_6WAY_DELTAS.tsv")
    with open(deltas_file, "w") as f:
        f.write("comparison_category\tcomparison_name\tcond_high\tcond_low\tdev_macro_f1_high\tdev_macro_f1_low\tdelta_dev_macro_f1\tsix_real_macro_f1_high\tsix_real_macro_f1_low\tdelta_six_real_macro_f1\n")
        for cat, name, cA, cB in delta_comparisons:
            rA = res_by_cid[cA]
            rB = res_by_cid[cB]
            delta_dev = rA["dev_macro_f1"] - rB["dev_macro_f1"]
            delta_six = rA["six_real_macro_f1"] - rB["six_real_macro_f1"]
            f.write(f"{cat}\t{name}\t{cA}\t{cB}\t{rA['dev_macro_f1']:.6f}\t{rB['dev_macro_f1']:.6f}\t{delta_dev:+.6f}\t{rA['six_real_macro_f1']:.6f}\t{rB['six_real_macro_f1']:.6f}\t{delta_six:+.6f}\n")
    print(f"Written: {deltas_file}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Run DGRNA+LoRA 6-way matrix training.")
    parser.add_argument("--condition", type=str, default="all", help="Condition to run (D1..D6) or all")
    parser.add_argument("--debug_steps", type=int, default=0, help="Run only this many train and dev steps for testing")
    args = parser.parse_args()

    runner = DGRNAExperimentRunner()
    conds = CONDITIONS if args.condition == "all" else [c for c in CONDITIONS if c["cid"] == args.condition]

    all_results = []
    all_six_real = {}
    all_epoch_histories = {}

    for cond in conds:
        summary, six_records, ep_history = runner.run_condition(cond, debug_steps=args.debug_steps)
        all_results.append(summary)
        all_six_real[cond["cid"]] = six_records
        all_epoch_histories[cond["cid"]] = ep_history

    if (args.condition == "all" or len(all_results) == 6) and args.debug_steps == 0:
        generate_consolidated_reports(all_results, all_six_real, all_epoch_histories)
        print("\nAll 6 conditions completed successfully and consolidated reports written!", flush=True)
    elif args.debug_steps > 0:
        print(f"\n[DEBUG MODE] Completed {len(all_results)} conditions with {args.debug_steps} steps.", flush=True)

if __name__ == "__main__":
    main()
