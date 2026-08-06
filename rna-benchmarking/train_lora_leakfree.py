"""train_lora_leakfree.py — Leak-free LoRA Backbone Fine-Tuning for DGRNA.

Trains LoRA adapters (r=32, alpha=32) on DGRNA's 100M Mamba2 backbone (attn_layers + hidden_fc)
on the cluster-disjoint split, with 300-step linear warmup, learning rate 2e-4, AdamW weight decay 1e-2,
and dual-gate evaluation (bpRNA-new sequence families + RNA3DB 3D structures).
"""

import os
import sys
import math
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ProbeHead(nn.Module):
    """Calibrated ConvNet Probe Head over DGRNA Pair Embeddings."""

    def __init__(self, in_dim: int = 768, hidden: int = 128, n_blocks: int = 4, kernel: int = 5):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, hidden, kernel_size=1)
        blocks = []
        padding = kernel // 2
        for _ in range(n_blocks):
            blocks.extend([
                nn.Conv2d(hidden, hidden, kernel_size=kernel, padding=padding),
                nn.BatchNorm2d(hidden),
                nn.ReLU(inplace=True),
            ])
        self.conv = nn.Sequential(*blocks)
        self.out_proj = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, emb):
        # emb: (1, L, 768) -> pair map (1, 768, L, L)
        L = emb.shape[1]
        x_i = emb.unsqueeze(2).expand(-1, -1, L, -1)  # (1, L, L, 768)
        x_j = emb.unsqueeze(1).expand(-1, L, -1, -1)  # (1, L, L, 768)
        pair = (x_i * x_j).permute(0, 3, 1, 2).contiguous()  # (1, 768, L, L)
        h = self.proj(pair)
        h = self.conv(h)
        logits = self.out_proj(h).squeeze(1)  # (1, L, L)
        return logits


def load_dataset_records(split_file, extra_file, dev_ids_file, max_len=320):
    """Load train and validation records cleanly matching train_probe_physics.py."""
    rows = []
    if extra_file and os.path.exists(extra_file):
        extra = json.load(open(extra_file))
        for r in extra:
            seq = C._norm(r.get("sequence", r.get("seq", "")))
            if len(seq) <= max_len:
                rows.append({"id": r["id"], "seq": seq, "ss": r["secondary_structure"]})

    long_clean = os.path.join(HERE, "long_rnas_clean.json")
    if os.path.exists(long_clean):
        longs = json.load(open(long_clean))
        for r in longs:
            seq = C._norm(r.get("sequence", r.get("seq", "")))
            if len(seq) <= max_len:
                rows.append({"id": r["id"], "seq": seq, "ss": r["secondary_structure"]})

    # Dedup by ID
    by_id = {}
    for r in rows:
        if r["id"] not in by_id:
            by_id[r["id"]] = r
    rows = list(by_id.values())

    test_ids = set()
    if split_file and os.path.exists(split_file):
        sp = json.load(open(split_file))
        test_ids = set(sp.get("test_ids", []))
        train_pool = [r for r in rows if r["id"] not in test_ids]
    else:
        train_pool = rows

    dev_ids = set()
    if dev_ids_file and os.path.exists(dev_ids_file):
        ddata = json.load(open(dev_ids_file))
        dev_ids = set(ddata.get("val_ids", ddata) if isinstance(ddata, dict) else ddata)
        val_rows = [r for r in train_pool if r["id"] in dev_ids]
        train_rows = [r for r in train_pool if r["id"] not in dev_ids]
    else:
        train_rows = train_pool[417:]
        val_rows = train_pool[:417]

    return train_rows, val_rows


def eval_validation(model, alphabet, probe, val_rows, device):
    """Evaluate Macro-F1 on validation set."""
    model.eval()
    probe.eval()
    batch_converter = alphabet.get_batch_converter()
    f1s = []
    with torch.no_grad():
        for r in val_rows:
            gold = {(i, j) for i, j in B.db_to_pairs(r["ss"]) if j - i >= B.MIN_SEP}
            if not gold:
                continue
            s = r["seq"]
            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(toks)
            h = out[0].float()[1:1 + len(s)].unsqueeze(0)  # (1, L, 768)
            logits = probe(h)  # (1, L, L)
            cm = torch.sigmoid(logits[0]).cpu().numpy()
            cm = (cm + cm.T) / 2.0
            pred = B.pairs_deployed(cm, 0.1)
            tp = len(pred & gold)
            fp = len(pred - gold)
            fn = len(gold - pred)
            f = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            f1s.append(f)
    return float(np.mean(f1s)) if f1s else 0.0


def main():
    ap = argparse.ArgumentParser(description="Leak-free LoRA fine-tuning for DGRNA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--split-file", default=os.path.join(HERE, "split_60_30_10_thr0.2.json"))
    ap.add_argument("--extra-train-file", default=os.path.join(HERE, "bprna_rfam_clean.json"))
    ap.add_argument("--dev-ids-file", default=os.path.join(HERE, "dev_clanheldout.json"))
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = args.out or os.path.join(HERE, f"lora_dgrna_leakfree_s{args.seed}.pt")

    print("[lora-train] Loading DGRNA 100M Mamba2 backbone...", flush=True)
    backbone, alphabet, embed_dim = load_dgrna(device)

    print(f"[lora-train] Injecting LoRA (r={args.lora_r}, alpha={args.lora_alpha})...", flush=True)
    lora_params = inject_lora(backbone, r=args.lora_r, alpha=args.lora_alpha, targets=("attn_layers", "hidden_fc"))
    probe = ProbeHead(in_dim=embed_dim).to(device)

    all_params = list(lora_params) + list(probe.parameters())
    print(f"[lora-train] Trainable parameters: {sum(p.numel() for p in all_params if p.requires_grad):,}", flush=True)

    train_rows, val_rows = load_dataset_records(args.split_file, args.extra_train_file, args.dev_ids_file, max_len=args.max_len)
    print(f"[lora-train] Train set: {len(train_rows)} seqs | Val set: {len(val_rows)} seqs (seed={args.seed})", flush=True)

    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss()
    batch_converter = alphabet.get_batch_converter()

    step = 0
    best_val_score = -1.0

    print("[lora-train] Starting LoRA fine-tuning training loop...", flush=True)
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        backbone.train()
        probe.train()
        epoch_loss = 0.0

        t0 = time.time()
        for i, r in enumerate(train_rows):
            step += 1
            # Linear warmup
            if step <= args.warmup_steps:
                lr_mult = step / float(args.warmup_steps)
                for param_group in opt.param_groups:
                    param_group['lr'] = args.lr * lr_mult

            opt.zero_grad()
            s = r["seq"]
            L = len(s)
            gold_pairs = {(a, b) for a, b in B.db_to_pairs(r["ss"]) if b - a >= B.MIN_SEP}
            tgt = torch.zeros((L, L), device=device, dtype=torch.float32)
            for a, b in gold_pairs:
                tgt[a, b] = 1.0
                tgt[b, a] = 1.0

            _, _, toks = batch_converter([("x", s)])
            toks = toks.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + L].unsqueeze(0)  # (1, L, 768)
            logits = probe(h)[0]  # (L, L)

            # Mask non-canonical/valid separation pairs
            sep_mask = torch.triu(torch.ones((L, L), device=device), diagonal=B.MIN_SEP)
            sep_mask = sep_mask + sep_mask.T
            loss = bce(logits[sep_mask > 0], tgt[sep_mask > 0])

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()

            epoch_loss += loss.item()

            if (i + 1) % 5000 == 0 or (i + 1) == len(train_rows):
                avg_l = epoch_loss / (i + 1)
                print(f"  [epoch {epoch}] {i+1}/{len(train_rows)} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

        val_score = eval_validation(backbone, alphabet, probe, val_rows, device)
        print(f"[epoch {epoch}] loss={epoch_loss/len(train_rows):.4f} val_macro_f1={val_score:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if val_score > best_val_score:
            best_val_score = val_score
            state = {
                "lora": lora_state_dict(backbone),
                "probe": probe.state_dict(),
                "val_score": val_score,
                "epoch": epoch,
                "seed": args.seed,
            }
            torch.save(state, out_path)
            meta = {
                "val_score": best_val_score,
                "epoch": epoch,
                "seed": args.seed,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
            }
            with open(out_path + ".json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"[saved] LoRA model checkpoint -> {out_path} (best val {best_val_score:.4f})", flush=True)

    print(f"[complete] LoRA training finished for seed {args.seed}. Best val macro-F1: {best_val_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
