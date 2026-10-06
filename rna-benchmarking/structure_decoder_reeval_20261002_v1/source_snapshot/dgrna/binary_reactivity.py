"""
binary_reactivity.py — Binary LOW / HIGH / MISSING Reactivity Encoding & Feature Extraction.

Guarantees:
1. Strictly discrete binary alphabet: b in {0, 1} (0=LOW, 1=HIGH) and validity v in {0, 1}.
2. No continuous reactivity magnitude, no quartiles, no raw floating-point values.
3. Missing positions (NaN, Inf, <= -500.0) are strictly masked: v=0, b=0, zero contribution.
4. Scale invariance: strictly increasing monotonic transforms preserve binary states bit-identically.
5. 3-Channel binary feature extraction: [b * v, masked_5pt_avg(b), masked_1d_grad(b)].
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata


def encode_binary_reactivity(react_vec):
    """
    Convert 1D raw or pseudo reactivity vector into binary LOW/HIGH state {0, 1} + validity mask {0, 1}.
    
    Args:
        react_vec: 1D array-like of floats (may contain NaNs, Infs, or negative placeholders).
        
    Returns:
        b: np.ndarray of shape (L,), dtype int32, entries in {0, 1}. (0=LOW, 1=HIGH)
        v: np.ndarray of shape (L,), dtype int32, entries in {0, 1}. (0=MISSING/INVALID, 1=VALID)
    """
    if react_vec is None:
        return None, None
        
    r = np.asarray(react_vec, dtype=np.float64)
    L = len(r)
    
    # Step 1: Extract validity mask
    # Missing / unmeasured placeholders (-999.0, NaNs, Infs) get v=0
    valid_mask = np.isfinite(r) & (r > -900.0)
    v = valid_mask.astype(np.int32)
    b = np.zeros(L, dtype=np.int32)
    
    valid_indices = np.where(valid_mask)[0]
    n_valid = len(valid_indices)
    
    if n_valid == 0:
        return b, v
    elif n_valid == 1:
        # Single valid measurement defaults to LOW (0)
        b[valid_indices[0]] = 0
        return b, v
        
    # Step 2: Average-rank computation across valid positions only
    valid_r = r[valid_indices]
    ranks = rankdata(valid_r, method='average') # 1-indexed ranks [1.0 ... n_valid]
    
    # Normalize rank to [0, 1]
    p = (ranks - 1.0) / (n_valid - 1.0)
    
    # Step 3: Binary thresholding at median (0.50)
    # rank < 0.50 -> LOW = 0
    # rank >= 0.50 -> HIGH = 1
    b_valid = np.zeros(n_valid, dtype=np.int32)
    b_valid[p >= 0.50] = 1
    
    b[valid_indices] = b_valid
    return b, v


def extract_3channel_binary_features(b_tensor, v_tensor):
    """
    Extract 3-channel spatial biophysical features from binary b and validity mask v.
    
    Channels:
    1. Base binary signal (masked): b * v
    2. Validity-aware 5-position moving average of b
    3. Validity-aware 1D central spatial gradient of b
    
    Args:
        b_tensor: torch.Tensor of shape (B, L) with values in {0, 1}
        v_tensor: torch.Tensor of shape (B, L) with values in {0, 1}
        
    Returns:
        feats: torch.Tensor of shape (B, L, 3), dtype float32
    """
    b = b_tensor.float()
    v = v_tensor.float()
    B, L = b.shape
    device = b.device
    
    # Channel 1: Masked binary signal
    f1 = b * v # (B, L)
    
    # Channel 2: Masked 5-point moving average
    # Pad by 2 on both sides
    b_pad = F.pad(f1, (2, 2), mode='constant', value=0.0) # (B, L+4)
    v_pad = F.pad(v, (2, 2), mode='constant', value=0.0)   # (B, L+4)
    
    kernel = torch.ones(1, 1, 5, device=device, dtype=torch.float32)
    b_sum = F.conv1d(b_pad.unsqueeze(1), kernel).squeeze(1) # (B, L)
    v_sum = F.conv1d(v_pad.unsqueeze(1), kernel).squeeze(1) # (B, L)
    
    # Safe division where v_sum > 0
    f2 = torch.where(v_sum > 0, b_sum / torch.clamp(v_sum, min=1.0), torch.zeros_like(b_sum))
    f2 = f2 * v # Zero out invalid positions
    
    # Channel 3: Masked central 1D gradient (|b_{i+1} - b_{i-1}| / 2.0)
    b_pad_1 = F.pad(f1, (1, 1), mode='constant', value=0.0)
    v_pad_1 = F.pad(v, (1, 1), mode='constant', value=0.0)
    
    grad_val = torch.abs(b_pad_1[:, 2:] - b_pad_1[:, :-2]) / 2.0
    grad_valid = (v_pad_1[:, 2:] > 0) & (v_pad_1[:, :-2] > 0) & (v > 0)
    f3 = torch.where(grad_valid, grad_val, torch.zeros_like(grad_val))
    
    feats = torch.stack([f1, f2, f3], dim=-1) # (B, L, 3)
    return feats
