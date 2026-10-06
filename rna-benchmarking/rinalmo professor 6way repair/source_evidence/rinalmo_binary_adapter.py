"""
rinalmo_binary_adapter.py — Zero-Initialized Early and Late Binary SHAPE Residual Adapters for RiNALMo.

Specifications:
1. Strict discrete binary alphabet: b in {0, 1} and validity mask v in {0, 1}.
2. Zero continuous, quartile, or raw floating-point values enter any module.
3. Early Adapter outputs react_delta to token embeddings (dim=1280); final projection is ZERO-INITIALIZED.
4. Late Adapter outputs late_delta to pair logits; final projection is BIAS-FREE and ZERO-INITIALIZED.
5. Exact Step-0 Identity: at step 0, both react_delta and late_delta are identically 0.0.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import rankdata


def encode_binary_reactivity(react_vec):
    """
    Convert 1D raw reactivity vector into binary LOW/HIGH state {0, 1} and validity mask {0, 1}.
    Preserves authentic missingness: missing is not LOW. Missing => validity=0.
    Valid LOW/HIGH => validity=1.
    """
    if react_vec is None:
        return None, None
        
    r = np.asarray(react_vec, dtype=np.float64)
    L = len(r)
    
    # Missing / unmeasured placeholders (-999.0, NaNs, Infs, <= -500.0) get v=0
    valid_mask = np.isfinite(r) & (r > -500.0)
    v = valid_mask.astype(np.int32)
    b = np.zeros(L, dtype=np.int32)
    
    valid_indices = np.where(valid_mask)[0]
    n_valid = len(valid_indices)
    
    if n_valid == 0:
        return b, v
    elif n_valid == 1:
        b[valid_indices[0]] = 0
        return b, v
        
    # Rank computation across valid positions only
    valid_r = r[valid_indices]
    ranks = rankdata(valid_r, method='average')
    p = (ranks - 1.0) / (n_valid - 1.0)
    
    # Binary thresholding at median (0.50): rank < 0.5 -> LOW (0), rank >= 0.5 -> HIGH (1)
    b_valid = np.zeros(n_valid, dtype=np.int32)
    b_valid[p >= 0.50] = 1
    b[valid_indices] = b_valid
    return b, v


def extract_3channel_binary_features(b_tensor, v_tensor):
    """
    Extract 3-channel spatial biophysical features from binary b and validity mask v:
    1. Base masked binary signal: b * v
    2. Validity-aware 5-position moving average of b
    3. Validity-aware 1D central spatial gradient of b
    """
    b = b_tensor.float()
    v = v_tensor.float()
    device = b.device
    
    # Channel 1: Masked binary signal
    f1 = b * v
    
    # Channel 2: Masked 5-point moving average
    b_pad = F.pad(f1, (2, 2), mode='constant', value=0.0)
    v_pad = F.pad(v, (2, 2), mode='constant', value=0.0)
    kernel = torch.ones(1, 1, 5, device=device, dtype=torch.float32)
    b_sum = F.conv1d(b_pad.unsqueeze(1), kernel).squeeze(1)
    v_sum = F.conv1d(v_pad.unsqueeze(1), kernel).squeeze(1)
    f2 = b_sum / torch.clamp(v_sum, min=1.0)
    f2 = f2 * v
    
    # Channel 3: Masked central difference gradient
    b_pad1 = F.pad(f1, (1, 1), mode='constant', value=0.0)
    v_pad1 = F.pad(v, (1, 1), mode='constant', value=0.0)
    grad_kernel = torch.tensor([[[-0.5, 0.0, 0.5]]], device=device, dtype=torch.float32)
    b_diff = F.conv1d(b_pad1.unsqueeze(1), grad_kernel).squeeze(1)
    v_both = v_pad1[:, :-2] * v_pad1[:, 2:]
    f3 = b_diff * v_both * v
    
    feats = torch.stack([f1, f2, f3], dim=-1) # (B, L, 3)
    return feats


class RiNALMoBinaryEarlyAdapter(nn.Module):
    """
    Early-fusion residual adapter injecting binary reactivity into RiNALMo token embeddings (dim=1280).
    Input: 3 spatial channels [b*v, avg5, grad1d]
    Conv1D(3 -> 128, kernel=5) -> GELU -> Conv1D(128 -> 1280, kernel=1, bias=False) [ZERO INITIALIZED]
    """
    def __init__(self, embed_dim=1280, hidden_dim=128, kernel_size=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        
        self.conv1 = nn.Conv1d(3, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden_dim, embed_dim, kernel_size=1, bias=False)
        
        # Mandatory: ZERO-INITIALIZE the final projection
        nn.init.zeros_(self.conv2.weight)
        
    def forward(self, tok_emb, b=None, v=None, enabled=True):
        if (not enabled) or (b is None) or (v is None):
            react_delta = torch.zeros_like(tok_emb)
            return tok_emb, react_delta
            
        b_t = b.to(tok_emb.device).long()
        v_t = v.to(tok_emb.device).long()
        
        feats = extract_3channel_binary_features(b_t, v_t)
        x = feats.transpose(1, 2)
        h = self.act(self.conv1(x))
        delta_t = self.conv2(h).transpose(1, 2) # (B, L, embed_dim)
        
        react_delta = delta_t * v_t.float().unsqueeze(-1)
        fused_emb = tok_emb + react_delta
        return fused_emb, react_delta


class RiNALMoBinaryLateAdapter(nn.Module):
    """
    Late-fusion residual adapter injecting symmetric binary pair constraints into base pair logits.
    Symmetric pair features: [min(b_i, b_j), max(b_i, b_j)] in {0, 1}^2
    Pair validity mask: v_i * v_j in {0, 1}
    Linear(2 -> 32, bias=True) -> GELU -> Linear(32 -> 1, bias=False) [ZERO INITIALIZED]
    """
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(2, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)
        
        # Mandatory: ZERO-INITIALIZE the final projection
        nn.init.zeros_(self.fc2.weight)
        
    def forward(self, base_logits, b=None, v=None, enabled=True):
        if (not enabled) or (b is None) or (v is None):
            late_delta = torch.zeros_like(base_logits)
            return base_logits, late_delta
            
        is_2d = (base_logits.dim() == 2)
        logits_t = base_logits.unsqueeze(0) if is_2d else base_logits
        b_t = b.unsqueeze(0) if b.dim() == 1 else b
        v_t = v.unsqueeze(0) if v.dim() == 1 else v
        
        B_sz, L_len = b_t.shape
        device = base_logits.device
        
        b_f = b_t.float().to(device)
        v_f = v_t.float().to(device)
        
        b_row = b_f.unsqueeze(2).expand(B_sz, L_len, L_len)
        b_col = b_f.unsqueeze(1).expand(B_sz, L_len, L_len)
        pair_min = torch.minimum(b_row, b_col)
        pair_max = torch.maximum(b_row, b_col)
        pair_feats = torch.stack([pair_min, pair_max], dim=-1)
        
        v_row = v_f.unsqueeze(2).expand(B_sz, L_len, L_len)
        v_col = v_f.unsqueeze(1).expand(B_sz, L_len, L_len)
        pair_valid = v_row * v_col
        
        h = self.act(self.fc1(pair_feats))
        delta_raw = self.fc2(h).squeeze(-1)
        late_delta = delta_raw * pair_valid
        late_delta = (late_delta + late_delta.transpose(1, 2)) / 2.0
        
        final_logits = logits_t + late_delta
        if is_2d:
            return final_logits.squeeze(0), late_delta.squeeze(0)
        return final_logits, late_delta
