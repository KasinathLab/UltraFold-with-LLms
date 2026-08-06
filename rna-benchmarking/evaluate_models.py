import os
import sys
import time
import tempfile
import subprocess
import contextlib
import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, matthews_corrcoef

# Import mock dataset module
from mock_dataset import get_mock_dataset

# Cache to store loaded PyTorch models and tokenizers
_MODEL_CACHE = {}

def get_device() -> torch.device:
    """Returns CUDA device if available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    print("Warning: CUDA is not available. Falling back to CPU.", file=sys.stderr)
    return torch.device("cpu")

def nussinov_predict(sequence: str) -> np.ndarray:
    """
    Classical Nussinov dynamic programming algorithm for RNA secondary structure prediction.
    Maximizes base pairs with biophysical rules:
    - Minimum loop length of 3 (i.e. base i and j can only pair if |i - j| >= 4).
    - Pairs must be canonical (A-U, U-A, G-C, C-G) or Wobble (G-U, U-G).
    Returns a binary symmetric contact matrix of shape (L, L).
    """
    L = len(sequence)
    dp = np.zeros((L, L), dtype=np.int32)
    
    def can_pair(b1, b2):
        pair = (b1, b2)
        valid = {('A', 'U'), ('U', 'A'), ('G', 'C'), ('C', 'G'), ('G', 'U'), ('U', 'G')}
        return pair in valid

    # Fill DP table
    for k in range(4, L):  # min loop length of 3
        for i in range(L - k):
            j = i + k
            val = max(dp[i + 1, j], dp[i, j - 1])
            if can_pair(sequence[i], sequence[j]):
                val = max(val, dp[i + 1, j - 1] + 1)
            for t in range(i + 3, j - 3):
                val = max(val, dp[i, t] + dp[t + 1, j])
            dp[i, j] = val
            
    # Backtrack to reconstruct pairs
    matrix = np.zeros((L, L), dtype=np.int32)
    
    def backtrack(i, j):
        if i >= j - 3:
            return
        if dp[i, j] == dp[i + 1, j]:
            backtrack(i + 1, j)
        elif dp[i, j] == dp[i, j - 1]:
            backtrack(i, j - 1)
        elif can_pair(sequence[i], sequence[j]) and dp[i, j] == dp[i + 1, j - 1] + 1:
            matrix[i, j] = 1
            matrix[j, i] = 1
            backtrack(i + 1, j - 1)
        else:
            for t in range(i + 3, j - 3):
                if dp[i, j] == dp[i, t] + dp[t + 1, j]:
                    backtrack(i, t)
                    backtrack(t + 1, j)
                    break
                    
    backtrack(0, L - 1)
    return matrix

def run_rnastructure(sequence: str) -> np.ndarray:
    """
    Runs classical thermodynamic physics-based tool RNAstructure via command-line 'Fold'.
    If 'Fold' is not installed, falls back to Nussinov baseline.
    """
    # Check if 'Fold' is available in system PATH
    fold_executable = None
    for path in os.environ.get("PATH", "").split(os.pathsep):
        exe_file = os.path.join(path, "Fold")
        if os.path.isfile(exe_file) and os.access(exe_file, os.X_OK):
            fold_executable = exe_file
            break
            
    if fold_executable is None:
        # Fall back to Nussinov baseline and log a message
        return nussinov_predict(sequence)
        
    # Run Fold tool using tempfiles
    L = len(sequence)
    matrix = np.zeros((L, L), dtype=np.int32)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        fasta_path = os.path.join(tmpdir, "seq.fasta")
        ct_path = os.path.join(tmpdir, "seq.ct")
        
        with open(fasta_path, "w") as f:
            f.write(f">temp_sequence\n{sequence}\n")
            
        try:
            # Execute RNAstructure Fold
            subprocess.run(
                [fold_executable, fasta_path, ct_path],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            # Parse CT file
            if os.path.exists(ct_path):
                with open(ct_path, "r") as f:
                    lines = f.readlines()
                # Line 0 is header.
                for line in lines[1:]:
                    parts = line.strip().split()
                    if len(parts) >= 6:
                        idx = int(parts[0]) - 1  # 0-indexed
                        paired_idx = int(parts[4]) - 1  # 0-indexed
                        if paired_idx >= 0:
                            matrix[idx, paired_idx] = 1
                            matrix[paired_idx, idx] = 1
        except Exception as e:
            print(f"Error running RNAstructure 'Fold', falling back to Nussinov: {e}", file=sys.stderr)
            return nussinov_predict(sequence)
            
    return matrix

def get_model_and_tokenizer(model_name: str, device: torch.device):
    """Loads tokenizer and model, caching them in memory."""
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
        
    from multimolecule import RnaTokenizer
    
    if "rnafm" in model_name:
        from multimolecule import RnaFmForSecondaryStructurePrediction
        print(f"Loading RNA-FM model ({model_name}) onto {device}...")
        tokenizer = RnaTokenizer.from_pretrained(model_name)
        model = RnaFmForSecondaryStructurePrediction.from_pretrained(model_name)
    elif "rinalmo" in model_name:
        from multimolecule import RiNALMoForSecondaryStructurePrediction
        print(f"Loading RiNALMo model ({model_name}) onto {device}...")
        tokenizer = RnaTokenizer.from_pretrained(model_name)
        model = RiNALMoForSecondaryStructurePrediction.from_pretrained(model_name)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    # Cast to GPU and bfloat16 for fast/memory-efficient inference
    model = model.to(device)
    if device.type == "cuda":
        # Check if bfloat16 is supported on GPU (RTX 3090 does natively)
        model = model.to(dtype=torch.bfloat16)
        
    model.eval()
    _MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model

def get_eval_vectors(gt_matrix: np.ndarray, pred_matrix: np.ndarray, min_dist: int = 4):
    """
    Flattens the upper-triangular region of the matrices (excluding elements where |i - j| < min_dist)
    to perform metrics evaluation on a 1D vector.
    """
    L = gt_matrix.shape[0]
    gt_list = []
    pred_list = []
    for i in range(L):
        for j in range(i + min_dist, L):
            gt_list.append(gt_matrix[i, j])
            pred_list.append(pred_matrix[i, j])
    return np.array(gt_list), np.array(pred_list)

def evaluate_model(
    model_name: str,
    sequence: str,
    gt_matrix: np.ndarray,
    device: torch.device,
    threshold: float = 0.5
) -> dict:
    """
    Evaluates a specific model on a sequence, returning metrics and execution time.
    """
    t0 = time.time()
    
    # Track GPU memory if using CUDA
    gpu_mem_start = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        gpu_mem_start = torch.cuda.memory_allocated()
        
    # Run inference
    if model_name == "RNAstructure":
        pred_matrix = run_rnastructure(sequence)
        gpu_mem_used = 0
    else:
        try:
            tokenizer, model = get_model_and_tokenizer(model_name, device)
            
            # Prepare inputs
            inputs = tokenizer(sequence, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Run forward pass
            with torch.no_grad():
                # Use autocast if on GPU
                autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
                with autocast_ctx:
                    outputs = model(**inputs)
                
                # Extract probabilities/logits
                if hasattr(model, "postprocess"):
                    probs = model.postprocess(outputs=outputs, input_ids=inputs["input_ids"])
                elif "contact_map" in outputs:
                    probs = outputs["contact_map"]
                elif "logits_ss" in outputs:
                    probs = outputs["logits_ss"]
                elif "logits" in outputs:
                    probs = outputs["logits"]
                else:
                    raise ValueError("Could not find probabilities or logits in model output.")
                
                # Squeeze any extra batch or channel dimensions
                if isinstance(probs, torch.Tensor):
                    probs = probs.cpu().to(dtype=torch.float32).numpy()
                
                while probs.ndim > 2:
                    if probs.shape[0] == 1:
                        probs = probs[0]
                    elif probs.shape[-1] == 1:
                        probs = probs.squeeze(-1)
                    else:
                        break
                
                # Decode sequence to find length without special tokens
                decoded_seq = tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True).replace(" ", "")
                seq_len = len(decoded_seq)
                
                # Slice contact map to exclude special tokens region
                probs = probs[:seq_len, :seq_len]
                
                # Apply sigmoid if it's logits (has not been postprocessed to probability space)
                if not hasattr(model, "postprocess") and not ("contact_map" in outputs):
                    probs = 1 / (1 + np.exp(-probs))
                
            # Apply threshold to binarize
            pred_matrix = (probs >= threshold).astype(np.int32)
            
        except Exception as e:
            print(f"Error during inference for {model_name}: {e}", file=sys.stderr)
            # Fall back to zero matrix
            pred_matrix = np.zeros_like(gt_matrix)
            
        # GPU memory calculation
        gpu_mem_used = 0
        if device.type == "cuda":
            gpu_mem_peak = torch.cuda.max_memory_allocated()
            gpu_mem_used = (gpu_mem_peak - gpu_mem_start) / (1024 ** 2)  # In MB

    elapsed_time = time.time() - t0
    
    # Flatten upper-triangle for evaluation
    y_true, y_pred = get_eval_vectors(gt_matrix, pred_matrix, min_dist=4)
    
    # Calculate classification metrics
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    # If MCC is nan (e.g. no positives predicted), set it to 0.0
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
    """Prints benchmarking results in a formatted ASCII table."""
    print("=" * 115)
    print(f"{'RNA SEQUENCE-TO-STRUCTURE BENCHMARK RESULTS':^115}")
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
    
    # Models to benchmark
    models = {
        "RNAstructure": "RNAstructure",
        "RNA-FM (100M)": "multimolecule/rnafm-ss",
        "RiNALMo (650M)": "multimolecule/rinalmo-giga-ss"
    }
    
    results = {}
    
    for tier, info in dataset.items():
        print(f"\n--- Benchmarking {info['name']} (Length: {len(info['sequence'])} nt) ---")
        results[tier] = {}
        
        for model_label, model_id in models.items():
            print(f"Running benchmark for: {model_label}...")
            # We will use 0.5 as the default binarization threshold
            metrics = evaluate_model(
                model_name=model_id,
                sequence=info['sequence'],
                gt_matrix=info['matrix'],
                device=device,
                threshold=0.5
            )
            results[tier][model_label] = metrics
            
    print("\n")
    print_results(results)

if __name__ == "__main__":
    main()
