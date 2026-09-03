"""
ordinal_reactivity.py — Coarse 4-Level Ordinal Reactivity Preprocessing and Feature Extraction.

Guarantees:
1. Pure ordinal rank quantization: raw floating-point pseudo-reactivity is purged immediately.
2. Monotonic scale invariance: strictly increasing transforms (e.g., a*r + b, exp(r)) produce bit-identical quantiles.
3. Validity masking: invalid/missing positions contribute zero to rankings and are masked out.
4. 3-Channel Ordinal Features: [q, masked_5pt_avg(q), masked_1d_grad(q)].
"""

import numpy as np
import torch
from scipy.stats import rankdata


def quantize_ordinal_reactivity(react_vec):
    """
    Convert 1D raw reactivity array to 4-level discrete quantile bins {0.0, 1/3, 2/3, 1.0} + valid mask.
    
    Args:
        react_vec: 1D array-like of floats (may contain NaNs, Infs, or negative values).
        
    Returns:
        q: np.ndarray of shape (L,), dtype float32, entries in {0.0, 1/3, 2/3, 1.0}.
        v: np.ndarray of shape (L,), dtype int32, entries in {0, 1}.
    """
    if react_vec is None:
        return None, None
        
    r = np.asarray(react_vec, dtype=np.float64)
    L = len(r)
    
    # Step 1: Valid mask
    valid_mask = np.isfinite(r) & (r > -900.0) # filters NaNs, infs, and missing placeholders
    v = valid_mask.astype(np.int32)
    q = np.zeros(L, dtype=np.float32)
    
    valid_indices = np.where(valid_mask)[0]
    n_valid = len(valid_indices)
    
    if n_valid == 0:
        return q, v
    elif n_valid == 1:
        q[valid_indices[0]] = 0.0
        return q, v
        
    # Step 2: Average-rank tie-breaking across valid positions only
    valid_r = r[valid_indices]
    ranks = rankdata(valid_r, method='average') # 1-indexed ranks [1.0, ..., n_valid]
    
    # Normalize to percentile rank in [0, 1]
    p = (ranks - 1.0) / (n_valid - 1.0)
    
    # Step 3: Coarse 4-level quantile quantization
    # Q0: [0.00, 0.25) -> 0.0
    # Q1: [0.25, 0.50) -> 1/3
    # Q2: [0.50, 0.75) -> 2/3
    # Q3: [0.75, 1.00] -> 1.0
    q_valid = np.zeros(n_valid, dtype=np.float32)
    q_valid[p < 0.25] = 0.0
    q_valid[(p >= 0.25) & (p < 0.50)] = 1.0 / 3.0
    q_valid[(p >= 0.50) & (p < 0.75)] = 2.0 / 3.0
    q_valid[p >= 0.75] = 1.0
    
    q[valid_indices] = q_valid
    return q, v


def extract_3channel_ordinal_features(q_tensor, v_tensor):
    """
    Extract 3-channel biophysical features from ordinal q and valid mask v.
    
    Channels:
    1. Base ordinal reactivity: q * v
    2. Validity-aware 5-position moving average of q
    3. Validity-aware 1D central spatial gradient of q
    
    Args:
        q_tensor: torch.Tensor of shape (B, L)
        v_tensor: torch.Tensor of shape (B, L)
        
    Returns:
        feats: torch.Tensor of shape (B, L, 3)
    """
    # Ensure float tensors on same device
    q = q_tensor.float()
    v = v_tensor.float()
    B, L = q.shape
    device = q.device
    
    # Channel 1: Base ordinal signal (masked)
    f1 = q * v # (B, L)
    
    # Channel 2: Masked 5-point moving average
    # Pad q and v by 2 on both sides
    q_pad = torch.nn.functional.pad(f1, (2, 2), mode='constant', value=0.0) # (B, L+4)
    v_pad = torch.nn.functional.pad(v, (2, 2), mode='constant', value=0.0)   # (B, L+4)
    
    # 1D box convolution with kernel size 5
    kernel = torch.ones(1, 1, 5, device=device, dtype=torch.float32)
    q_sum = torch.nn.functional.conv1d(q_pad.unsqueeze(1), kernel).squeeze(1) # (B, L)
    v_sum = torch.nn.functional.conv1d(v_pad.unsqueeze(1), kernel).squeeze(1) # (B, L)
    
    # Safe division where v_sum > 0
    f2 = torch.where(v_sum > 0, q_sum / torch.clamp(v_sum, min=1.0), torch.zeros_like(q_sum))
    f2 = f2 * v # zero out invalid center positions
    
    # Channel 3: Masked central 1D gradient (|q_{i+1} - q_{i-1}| / 2.0)
    q_pad_1 = torch.nn.functional.pad(f1, (1, 1), mode='constant', value=0.0)
    v_pad_1 = torch.nn.functional.pad(v, (1, 1), mode='constant', value=0.0)
    
    grad_val = torch.abs(q_pad_1[:, 2:] - q_pad_1[:, :-2]) / 2.0 # (B, L)
    grad_valid = (v_pad_1[:, 2:] > 0) & (v_pad_1[:, :-2] > 0) & (v > 0)
    f3 = torch.where(grad_valid, grad_val, torch.zeros_like(grad_val))
    
    # Stack into (B, L, 3)
    feats = torch.stack([f1, f2, f3], dim=-1)
    return feats
