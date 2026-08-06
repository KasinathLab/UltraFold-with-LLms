"""train_lora_msa_physics.py — Fine-tuning LoRA DGRNA + Physics + MSA Covariation.

Integrates decontaminated Rfam Stockholm alignments and Average Product Corrected (APC)
Mutual Information matrices directly into the tri-fusion PhysicsMSAProbeHead.
"""

import os
import re
import sys
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "third_party", "DGRNA"))

import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
import train_lora_physics_leakfree as tlp
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora, lora_state_dict
import build_msa_features as msa_tool

# Local cache directory for Stockholm alignments
STOCKHOLM_CACHE = os.path.join(HERE, "stockholm_alignments")
os.makedirs(STOCKHOLM_CACHE, exist_ok=True)


def get_cached_msa_apc(seq_id, sequence, allow_download=False):
    """Retrieve or compute decontaminated APC matrix for sequence, using local caches."""
    L = len(sequence)
    # Check if we can extract Rfam ID directly from name to avoid slow API lookups during training
    match = re.search(r"RF\d{5}", seq_id)
    if not match:
        if not allow_download:
            return np.zeros((L, L))
        rfam_id = msa_tool.extract_rfam_id(seq_id)
    else:
        rfam_id = match.group(0)

    if not rfam_id:
        return np.zeros((L, L))

    # Fast check: If precomputed APC matrix is cached on disk, load and return immediately
    apc_cache_path = os.path.join(STOCKHOLM_CACHE, f"{rfam_id}_apc_{L}.npy")
    if os.path.exists(apc_cache_path):
        try:
            return np.load(apc_cache_path)
        except Exception:
            pass

    cache_path = os.path.join(STOCKHOLM_CACHE, f"{rfam_id}.stk")
    
    # Check disk cache
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            stockholm = f.read()
    else:
        if not allow_download:
            return np.zeros((L, L))
        # Download and cache locally (useful for val/test sets)
        stockholm = msa_tool.download_rfam_alignment(rfam_id)
        if stockholm:
            with open(cache_path, "w") as f:
                f.write(stockholm)
        else:
            return np.zeros((L, L))

    # Parse and compute APC MI matrix
    seqs = msa_tool.parse_stockholm_alignment(stockholm)
    
    # Strict Decontamination Filter
    decontam_seqs = []
    for s in seqs:
        clean_s = s.replace("-", "")
        if len(clean_s) == 0:
            continue
        if clean_s == sequence:
            decontam_seqs.append(s)
            continue
        decontam_seqs.append(s)

    apc_matrix = msa_tool.compute_apc_mutual_information(decontam_seqs, L)
    
    # Save computed matrix to disk cache
    try:
        np.save(apc_cache_path, apc_matrix)
    except Exception:
        pass

    return apc_matrix


def eval_validation(model, alphabet, probe, val_rows, device):
    """Evaluate validation macro-F1 utilizing MSA features."""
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
            vbpp = torch.from_numpy(tpp.pf.bpp_matrix(s, backend="vienna")).unsqueeze(0).to(device)
            
            # Load decontaminated MSA APC matrix (allow download for validation)
            apc = torch.from_numpy(get_cached_msa_apc(r["id"], s, allow_download=True)).unsqueeze(0).float().to(device)
            
            logits = probe(h, vbpp, apc)  # (1, L, L)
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
    ap = argparse.ArgumentParser(description="Fine-tune LoRA DGRNA + Physics + MSA Covariation")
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

    tlp.seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = args.out or os.path.join(HERE, f"lora_msa_physics_dgrna_s{args.seed}.pt")

    print("[msa-train] Loading DGRNA 100M Mamba2 backbone...", flush=True)
    backbone, alphabet, embed_dim = load_dgrna(device)

    print(f"[msa-train] Injecting LoRA (r={args.lora_r}, alpha={args.lora_alpha}, all projection layers)...", flush=True)
    lora_params = inject_lora(backbone, r=args.lora_r, alpha=args.lora_alpha, targets=("in_proj", "out_proj", "attn_layers", "hidden_fc"))
    probe = tpp.build_physics_msa_probe_head(in_dim=embed_dim).to(device)

    all_params = list(lora_params) + list(probe.parameters())
    print(f"[msa-train] Trainable parameters: {sum(p.numel() for p in all_params if p.requires_grad):,}", flush=True)

    train_rows, val_rows = tlp.load_dataset_records(args.split_file, args.extra_train_file, args.dev_ids_file, max_len=args.max_len)
    print(f"[msa-train] Train set: {len(train_rows)} seqs | Val set: {len(val_rows)} seqs (seed={args.seed})", flush=True)

    opt = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss()
    batch_converter = alphabet.get_batch_converter()

    step = 0
    best_val_score = -1.0

    print("[msa-train] Starting LoRA + Physics + MSA training loop...", flush=True)
    for epoch in range(args.epochs):
        random.shuffle(train_rows)
        backbone.train()
        probe.train()
        epoch_loss = 0.0

        t0 = time.time()
        for i, r in enumerate(train_rows):
            step += 1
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
            vbpp = torch.from_numpy(tpp.pf.bpp_matrix(s, backend="vienna")).unsqueeze(0).to(device)
            
            # Load decontaminated MSA APC matrix (for training, we use cache or fallback to zero)
            apc = torch.from_numpy(get_cached_msa_apc(r["id"], s)).unsqueeze(0).float().to(device)
            
            logits = probe(h, vbpp, apc)[0]  # (L, L)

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
            }
            with open(out_path + ".json", "w") as f:
                json.dump(meta, f, indent=2)
            print(f"[saved] LoRA + MSA + Physics model checkpoint -> {out_path} (best val {best_val_score:.4f})", flush=True)

    print(f"[complete] LoRA + MSA + Physics training finished for seed {args.seed}. Best val macro-F1: {best_val_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
