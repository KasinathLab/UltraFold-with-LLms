#!/usr/bin/env python3
"""
run_quick_benchmark.py — Run a quick benchmark on all 4 engines
(Nussinov/RNAstructure MFE, RNA-FM 100M, RiNALMo 650M, and DGRNA)
on the mock dataset.
"""
import os
import sys
import time
import contextlib
import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef

# Ensure we can import modules from rna-benchmarking
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Ensure we can import from src/ultrafold/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "ultrafold"))

from mock_dataset import get_mock_dataset
import dgrna_backbone as DG
from compare_backbones import build_probe_head
import evaluate_models as EM
import Ultrafold as uf

MIN_SEP = 4

# ---- decoders from benchmark_real.py ----
def pairs_greedy(cm, tau=0.1, min_sep=MIN_SEP):
    L = cm.shape[0]
    iu = np.triu_indices(L, k=min_sep)
    probs = cm[iu]
    keep = probs >= tau
    cand = [(float(probs[t]), int(iu[0][t]), int(iu[1][t])) for t in np.nonzero(keep)[0]]
    cand.sort(reverse=True)
    used = np.zeros(L, dtype=bool)
    out = set()
    for _, i, j in cand:
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            out.add((i, j))
    return out

def pairs_nested_dp(cm, tau=0.1, min_sep=MIN_SEP):
    L = cm.shape[0]
    cand = [[] for _ in range(L)]
    for i in range(L):
        row = cm[i]
        for k in range(i + min_sep, L):
            if row[k] >= tau:
                cand[i].append(k)
    dp = [[0.0] * L for _ in range(L)]
    bk = [[-1] * L for _ in range(L)]
    for span in range(1, L):
        for i in range(0, L - span):
            j = i + span
            best = dp[i + 1][j] if i + 1 <= j else 0.0
            choice = -1
            dpi1 = dp[i + 1]
            for k in cand[i]:
                if k > j:
                    break
                left = dpi1[k - 1] if (i + 1 <= k - 1) else 0.0
                right = dp[k + 1][j] if (k + 1 <= j) else 0.0
                val = float(cm[i, k]) + left + right
                if val > best:
                    best = val
                    choice = k
            dp[i][j] = best
            bk[i][j] = choice
    pairs = set()
    stack = [(0, L - 1)]
    while stack:
        i, j = stack.pop()
        if i >= j:
            continue
        c = bk[i][j]
        if c == -1:
            stack.append((i + 1, j))
        else:
            pairs.add((i, c))
            stack.append((i + 1, c - 1))
            stack.append((c + 1, j))
    return pairs

def pairs_deployed(cm, tau=0.1, dp_maxlen=600, min_sep=MIN_SEP):
    if cm.shape[0] <= dp_maxlen:
        return pairs_nested_dp(cm, tau, min_sep)
    else:
        return pairs_greedy(cm, tau, min_sep)

def matrix_from_pairs(pairs, L):
    matrix = np.zeros((L, L), dtype=np.int32)
    for i, j in pairs:
        matrix[i, j] = 1
        matrix[j, i] = 1
    return matrix

_DGRNA_EMBED_FN_CACHE = {}
_DGRNA_HEADS_CACHE = {}

def get_dgrna_head(dim, is_short, device):
    cache_key = (is_short, str(device))
    if cache_key in _DGRNA_HEADS_CACHE:
        return _DGRNA_HEADS_CACHE[cache_key]
    
    if is_short:
        ckpt_name = "probe_dgrna.pt"
        norm = "instance"
    else:
        ckpt_name = "probe_dgrna_tiled_partD.pt"
        norm = "channel"
        
    head_ckpt = os.path.join(os.path.dirname(os.path.abspath(__file__)), ckpt_name)
    head = build_probe_head(dim, hidden=128, n_blocks=4, norm=norm).to(device).eval()
    head.load_state_dict(torch.load(head_ckpt, map_location=device))
    _DGRNA_HEADS_CACHE[cache_key] = head
    return head

def run_dgrna_deployed(sequence: str, device: torch.device, threshold: float = 0.1) -> np.ndarray:
    L = len(sequence)
    # 1. Load DGRNA Backbone
    dev_str = str(device)
    if dev_str not in _DGRNA_EMBED_FN_CACHE:
        embed_fn, dim = DG.make_dgrna_embedder(device)
        _DGRNA_EMBED_FN_CACHE[dev_str] = (embed_fn, dim)
    else:
        embed_fn, dim = _DGRNA_EMBED_FN_CACHE[dev_str]
        
    # 2. Load the correct head based on length (short <= 150 gets probe_dgrna.pt)
    is_short = (L <= 150)
    head = get_dgrna_head(dim, is_short, device)
    
    # 3. Embed Sequence
    emb = embed_fn(sequence).to(device).unsqueeze(0)
    
    # 4. Probe Head forward
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = head(emb)[0]
    cm = torch.sigmoid(logits).float().cpu().numpy()
    cm = (cm + cm.T) / 2.0
    
    # 5. Decode
    pairs = pairs_deployed(cm, tau=threshold, dp_maxlen=600, min_sep=MIN_SEP)
    return matrix_from_pairs(pairs, L)


def get_device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def evaluate_engine(
    model_name: str,
    sequence: str,
    gt_matrix: np.ndarray,
    device: torch.device,
    threshold: float = 0.5
) -> dict:
    t0 = time.time()
    gpu_mem_start = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        gpu_mem_start = torch.cuda.memory_allocated()

    if model_name == "RNAstructure":
        pred_matrix = EM.run_rnastructure(sequence)
    elif model_name == "DGRNA":
        pred_matrix = run_dgrna_deployed(sequence, device, threshold=threshold)
    else:
        # RNA-FM or RiNALMo
        res = EM.evaluate_model(model_name, sequence, gt_matrix, device, threshold)
        return res

    gpu_mem_used = 0
    if device.type == "cuda":
        gpu_mem_peak = torch.cuda.max_memory_allocated()
        gpu_mem_used = (gpu_mem_peak - gpu_mem_start) / (1024 ** 2)

    elapsed_time = time.time() - t0
    y_true, y_pred = EM.get_eval_vectors(gt_matrix, pred_matrix, min_dist=MIN_SEP)
    
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    if np.isnan(mcc):
        mcc = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mcc": mcc,
        "time_seconds": elapsed_time,
        "gpu_mem_mb": gpu_mem_used
    }

def print_results(results: dict):
    print("=" * 115)
    print(f"{'RNA SEQUENCE-TO-STRUCTURE 4-ENGINE BENCHMARK RESULTS':^115}")
    print("=" * 115)
    print(f"{'Tier':<10} | {'Model':<25} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'MCC':<10} | {'Time (s)':<10} | {'VRAM (MB)':<12}")
    print("-" * 115)
    
    for tier, models_res in results.items():
        for model, res in models_res.items():
            print(f"{tier.capitalize():<10} | "
                  f"{model:<25} | "
                  f"{res['precision']:<10.4f} | "
                  f"{res['recall']:<10.4f} | "
                  f"{res['f1']:<10.4f} | "
                  f"{res['mcc']:<10.4f} | "
                  f"{res['time_seconds']:<10.3f} | "
                  f"{res['gpu_mem_mb']:<12.1f}")
        print("-" * 115)

def main():
    device = get_device()
    dataset = get_mock_dataset()
    
    models = {
        "RNAstructure": "RNAstructure",
        "RNA-FM (100M)": "multimolecule/rnafm-ss",
        "RiNALMo (650M)": "multimolecule/rinalmo-giga-ss",
        "DGRNA (Ours)": "DGRNA"
    }
    
    results = {}
    
    for tier, info in dataset.items():
        print(f"\n--- Benchmarking {info['name']} (Length: {len(info['sequence'])} nt) ---")
        results[tier] = {}
        
        for model_label, model_id in models.items():
            print(f"Running benchmark for: {model_label}...")
            # Use appropriate threshold (DGRNA/RiNALMo tuned use 0.1, others use 0.5)
            thresh = 0.1 if model_label in ("DGRNA (Ours)", "RiNALMo (650M)") else 0.5
            metrics = evaluate_engine(
                model_name=model_id,
                sequence=info['sequence'],
                gt_matrix=info['matrix'],
                device=device,
                threshold=thresh
            )
            results[tier][model_label] = metrics
            
    print("\n")
    print_results(results)

if __name__ == "__main__":
    main()
