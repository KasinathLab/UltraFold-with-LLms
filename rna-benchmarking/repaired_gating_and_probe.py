"""
repaired_gating_and_probe.py — Repaired Multi-Scale Gating and Physics Probe Head with Pure Reactivity Constraints.

Contains:
1. CorrectedMultiScaleReactivityGate: Exact 1,974,528 parameter multi-scale gate with 3 ordinal channels and clean identity bypass.
2. RepairedPhysicsProbeHead: 2D CNN pair head with sequence outer-product, thermodynamic BPP, and 2-channel symmetric late reactivity.
"""

import torch
import torch.nn as nn
from ordinal_reactivity import extract_3channel_ordinal_features


class CorrectedMultiScaleReactivityGate(nn.Module):
    def __init__(self, embed_dim=768, hidden_dim=256, kernel_size=5):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        
        # 1. 3-channel input projection (1,024 params)
        self.feature_proj = nn.Linear(3, hidden_dim)
        
        # 2. Depthwise Conv1D (1,536 params)
        self.conv1d = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=hidden_dim
        )
        self.conv_norm = nn.LayerNorm(hidden_dim) # 512 params
        self.conv_act = nn.GELU()
        
        # 3. Projection to embed_dim (197,376 params)
        self.react_proj = nn.Linear(hidden_dim, embed_dim)
        
        # 4. Gated Residual Network (1,772,544 params)
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 5. Output LayerNorm for reactivity branch (1,536 params)
        self.out_norm = nn.LayerNorm(embed_dim)
        
        # Calibrated initial bias = -2.5 (initially closed gate ~0.0758)
        nn.init.constant_(self.gate_mlp[-1].bias, -2.5)
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)

    def forward(self, tok_emb, q=None, v=None, use_reactivity=True):
        """
        Fuse token embeddings with ordinal reactivity residual.
        
        When use_reactivity is False, returns tok_emb with exact identity reduction.
        """
        if (not use_reactivity) or (q is None) or (v is None) or (v.sum() == 0):
            return tok_emb, None
            
        param_dtype = self.feature_proj.weight.dtype
        feats = extract_3channel_ordinal_features(q, v).to(device=tok_emb.device, dtype=param_dtype) # (B, L, 3)
        
        h_feat = self.feature_proj(feats) # (B, L, hidden_dim)
        h_conv = self.conv1d(h_feat.transpose(1, 2)).transpose(1, 2) # (B, L, hidden_dim)
        h_conv = self.conv_act(self.conv_norm(h_conv)) # (B, L, hidden_dim)
        r_emb = self.out_norm(self.react_proj(h_conv)) # (B, L, embed_dim)
        
        cat_emb = torch.cat([tok_emb.to(dtype=param_dtype), r_emb], dim=-1) # (B, L, 2*embed_dim)
        gate = torch.sigmoid(self.gate_mlp(cat_emb)) # (B, L, embed_dim)
        
        v_mask = v.unsqueeze(-1).to(device=tok_emb.device, dtype=param_dtype) # (B, L, 1)
        react_delta = (gate * r_emb * v_mask).to(dtype=tok_emb.dtype)
        fused = tok_emb + react_delta
        return fused, gate


class ConvBlock(nn.Module):
    def __init__(self, channels, k):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 1)
        self.n1 = nn.InstanceNorm2d(channels, affine=False)
        self.c2 = nn.Conv2d(channels, channels, k, padding="same")
        self.n2 = nn.InstanceNorm2d(channels, affine=False)
        self.act = nn.ReLU()

    def forward(self, x):
        r = x
        x = self.act(self.n1(self.c1(x)))
        x = self.act(self.n2(self.c2(x)))
        return x + r


class RepairedPhysicsProbeHead(nn.Module):
    def __init__(self, in_dim=768, hidden=128, n_blocks=4, kernel=5):
        super().__init__()
        # Sequence outer-product projection: 2*768 -> 128 (bias=False, 196,608 params)
        self.proj_seq = nn.Linear(2 * in_dim, hidden, bias=False)
        # Physics BPP projection: 1 -> 128 (bias=False, 128 params)
        self.proj_bpp = nn.Linear(1, hidden, bias=False)
        # Late Reactivity projection: 2 -> 128 (bias=False, 256 params)
        self.proj_react = nn.Linear(2, hidden, bias=False)
        # Shared bias (128 params)
        self.bias = nn.Parameter(torch.zeros(hidden))
        
        # 2D Residual CNN blocks
        self.blocks = nn.ModuleList([ConvBlock(hidden, kernel) for _ in range(n_blocks)])
        self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

    def forward(self, emb, bpp, q=None, v=None, use_reactivity=True):
        # emb: (B, L, D), bpp: (B, L, L), q: (B, L), v: (B, L)
        B, L, D = emb.shape
        
        # 1. Factored sequence outer-product
        w_left = self.proj_seq.weight[:, :D]
        w_right = self.proj_seq.weight[:, D:2*D]
        p_left = torch.matmul(emb, w_left.t())   # (B, L, hidden)
        p_right = torch.matmul(emb, w_right.t()) # (B, L, hidden)
        feat_seq = p_left.unsqueeze(2) + p_right.unsqueeze(1) # (B, L, L, hidden)
        
        # 2. Physics BPP channel (bias=False)
        feat_bpp = bpp.to(dtype=emb.dtype).unsqueeze(-1) * self.proj_bpp.weight.view(1, 1, 1, -1) # (B, L, L, hidden)
        
        # 3. Late Reactivity Channel (Symmetric & Zeroable)
        if use_reactivity and (q is not None) and (v is not None) and (v.sum() > 0):
            q_i = q.unsqueeze(2).expand(B, L, L)
            q_j = q.unsqueeze(1).expand(B, L, L)
            v_i = v.unsqueeze(2).expand(B, L, L).to(dtype=emb.dtype)
            v_j = v.unsqueeze(1).expand(B, L, L).to(dtype=emb.dtype)
            
            f_min = torch.minimum(q_i, q_j)
            f_max = torch.maximum(q_i, q_j)
            f_pair = torch.stack([f_min, f_max], dim=-1).to(dtype=emb.dtype) # (B, L, L, 2)
            
            v_pair_mask = (v_i * v_j).unsqueeze(-1) # (B, L, L, 1)
            feat_react = self.proj_react(f_pair) * v_pair_mask # (B, L, L, hidden)
        else:
            feat_react = 0.0
            
        # Combine all features into 2D channel representation
        x_proj = feat_seq + feat_bpp + feat_react + self.bias.view(1, 1, 1, -1)
        x = x_proj.permute(0, 3, 1, 2) # (B, hidden, L, L)
        
        for blk in self.blocks:
            if self.training and x.shape[-1] > 400:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        logits = self.out(x).squeeze(1) # (B, L, L)
        
        # Guarantee logit symmetry
        logits = (logits + logits.transpose(1, 2)) / 2.0
        return logits
