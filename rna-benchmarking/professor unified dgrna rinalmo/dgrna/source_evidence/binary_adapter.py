"""
binary_adapter.py — Zero-Initialized Early and Late Binary SHAPE Residual Adapters.

Guarantees:
1. Pure binary reactivity input: b in {0, 1} and validity mask v in {0, 1}.
2. Zero continuous or quartile values enter any module.
3. Early Adapter outputs react_delta to token embeddings; final projection is ZERO-INITIALIZED.
4. Late Adapter outputs late_delta to pair logits; final projection is BIAS-FREE and ZERO-INITIALIZED.
5. Exact Step-0 Identity: at step 0, both react_delta and late_delta are identically 0.0.
   Outputs bit-identically equal frozen SpyderFold 3.0.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from binary_reactivity import extract_3channel_binary_features


class BinaryEarlyAdapter(nn.Module):
    """
    Early-fusion residual adapter injecting binary reactivity into token embeddings.
    
    Architecture:
    Input: 3-channel spatial features [b * v, 5pt_avg(b), 1d_grad(b)] (B, L, 3)
    Conv1D(3 -> hidden_dim, kernel=kernel_size, padding=kernel_size//2) -> GELU ->
    Conv1D(hidden_dim -> embed_dim, kernel=1, bias=False) [ZERO INITIALIZED]
    """
    def __init__(self, embed_dim=768, hidden_dim=128, kernel_size=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        
        self.conv1 = nn.Conv1d(3, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(hidden_dim, embed_dim, kernel_size=1, bias=False)
        
        # Mandatory: ZERO-INITIALIZE the final projection
        nn.init.zeros_(self.conv2.weight)
        
    def forward(self, tok_emb, b=None, v=None, use_reactivity=True):
        """
        Args:
            tok_emb: (B, L_tokens, embed_dim) token embeddings (e.g. including BOS/EOS, length L+2)
            b: (B, L_tokens) binary reactivity in {0, 1} (padded with 0 for BOS/EOS)
            v: (B, L_tokens) validity mask in {0, 1} (padded with 0 for BOS/EOS)
            use_reactivity: bool
            
        Returns:
            fused_emb: (B, L_tokens, embed_dim)
            react_delta: (B, L_tokens, embed_dim)
        """
        if (not use_reactivity) or (b is None) or (v is None):
            react_delta = torch.zeros_like(tok_emb)
            return tok_emb, react_delta
            
        # Ensure correct device and type
        b_t = b.to(tok_emb.device).long()
        v_t = v.to(tok_emb.device).long()
        
        # 3-channel binary features: (B, L_tokens, 3)
        feats = extract_3channel_binary_features(b_t, v_t)
        
        # Conv1D expects (B, channels, L)
        x = feats.transpose(1, 2)
        h = self.act(self.conv1(x))
        delta_t = self.conv2(h).transpose(1, 2) # (B, L_tokens, embed_dim)
        
        # Ensure invalid positions contribute exactly zero
        react_delta = delta_t * v_t.float().unsqueeze(-1)
        fused_emb = tok_emb + react_delta
        return fused_emb, react_delta


class BinaryLateAdapter(nn.Module):
    """
    Late-fusion residual adapter injecting symmetric binary pair constraints into base pair logits.
    
    Symmetric pair features: [min(b_i, b_j), max(b_i, b_j)] in {0, 1}^2
    Pair validity mask: v_i * v_j in {0, 1}
    
    Architecture:
    Linear(2 -> hidden_dim, bias=True) -> GELU ->
    Linear(hidden_dim -> 1, bias=False) [ZERO INITIALIZED]
    """
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.fc1 = nn.Linear(2, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False) # Bias-free final projection
        
        # Mandatory: ZERO-INITIALIZE the final projection
        nn.init.zeros_(self.fc2.weight)
        
    def forward(self, base_logits, b=None, v=None, use_reactivity=True):
        """
        Args:
            base_logits: (B, L, L) or (L, L) base logits from frozen SpyderFold pair head
            b: (B, L) or (L,) binary reactivity in {0, 1}
            v: (B, L) or (L,) validity mask in {0, 1}
            use_reactivity: bool
            
        Returns:
            final_logits: same shape as base_logits
            late_delta: same shape as base_logits
        """
        if (not use_reactivity) or (b is None) or (v is None):
            late_delta = torch.zeros_like(base_logits)
            return base_logits, late_delta
            
        is_2d = (base_logits.dim() == 2)
        if is_2d:
            logits_t = base_logits.unsqueeze(0)
            b_t = b.unsqueeze(0) if b.dim() == 1 else b
            v_t = v.unsqueeze(0) if v.dim() == 1 else v
        else:
            logits_t = base_logits
            b_t = b
            v_t = v
            
        B_sz, L_len = b_t.shape
        device = base_logits.device
        
        b_f = b_t.float().to(device)
        v_f = v_t.float().to(device)
        
        # Construct symmetric pairwise features: (B, L, L, 2)
        b_row = b_f.unsqueeze(2).expand(B_sz, L_len, L_len)
        b_col = b_f.unsqueeze(1).expand(B_sz, L_len, L_len)
        
        pair_min = torch.minimum(b_row, b_col)
        pair_max = torch.maximum(b_row, b_col)
        pair_feats = torch.stack([pair_min, pair_max], dim=-1) # (B, L, L, 2)
        
        # Pair validity mask: (B, L, L)
        v_row = v_f.unsqueeze(2).expand(B_sz, L_len, L_len)
        v_col = v_f.unsqueeze(1).expand(B_sz, L_len, L_len)
        pair_valid = v_row * v_col # (B, L, L)
        
        # Project through adapter
        h = self.act(self.fc1(pair_feats))
        delta_raw = self.fc2(h).squeeze(-1) # (B, L, L)
        
        # Multiply contribution by pair validity mask
        late_delta = delta_raw * pair_valid
        
        # Symmetrize delta: delta_ij = (delta_ij + delta_ji) / 2
        late_delta = (late_delta + late_delta.transpose(1, 2)) / 2.0
        
        final_logits = logits_t + late_delta
        
        if is_2d:
            return final_logits.squeeze(0), late_delta.squeeze(0)
        return final_logits, late_delta
