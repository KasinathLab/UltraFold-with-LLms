#!/usr/bin/env python3
"""
dgrna_probe_head.py — DGRNA Pair Probe Head with Canonical Physics Bypass.

Architecture:
1. Factored sequence outer-product: Linear(2 * 768 -> 128)
2. Physics BPP channel: Linear(1 -> 128, bias=False) when use_physics=True, exactly 0.0 when use_physics=False
3. Shared bias: Parameter(128)
4. 4 ConvBlocks (Conv2d(128, 128, 1) -> IN -> ReLU -> Conv2d(128, 128, 5, same) -> IN -> ReLU + residual)
5. Out projection: Conv2d(128, 1, 5, same)
6. Symmetrized upper-triangle logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, channels=128, kernel_size=5):
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, 1)
        self.n1 = nn.InstanceNorm2d(channels, affine=False)
        self.c2 = nn.Conv2d(channels, channels, kernel_size, padding="same")
        self.n2 = nn.InstanceNorm2d(channels, affine=False)
        self.act = nn.ReLU()

    def forward(self, x):
        r = x
        x = self.act(self.n1(self.c1(x)))
        x = self.act(self.n2(self.c2(x)))
        return x + r


class DGRNAProbeHead(nn.Module):
    def __init__(self, in_dim=768, hidden=128, n_blocks=4, kernel=5, use_physics=True):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.use_physics = use_physics

        # Factored sequence projection
        self.proj_seq = nn.Linear(2 * in_dim, hidden)

        # Physics projection (only if use_physics is True)
        if self.use_physics:
            self.proj_bpp = nn.Linear(1, hidden, bias=False)
        else:
            self.proj_bpp = None

        # Shared bias
        self.bias = nn.Parameter(torch.zeros(hidden))

        # 2D Residual CNN blocks
        self.blocks = nn.ModuleList([ConvBlock(hidden, kernel) for _ in range(n_blocks)])
        self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

    def forward(self, emb, bpp=None):
        """
        Args:
            emb: (B, L, in_dim) or (L, in_dim) residue representations
            bpp: (B, L, L) or (L, L) base-pairing probabilities (required if use_physics=True)
        Returns:
            logits: (B, L, L) upper-triangular symmetrized pair logits
        """
        is_2d = (emb.dim() == 2)
        if is_2d:
            emb = emb.unsqueeze(0)
            if bpp is not None and bpp.dim() == 2:
                bpp = bpp.unsqueeze(0)

        # Ensure matching dtype with probe weights (float32)
        target_dtype = self.proj_seq.weight.dtype
        emb = emb.to(dtype=target_dtype)
        if bpp is not None:
            bpp = bpp.to(dtype=target_dtype)

        B, L, D = emb.shape

        # 1. Factored sequence outer-product
        w_left = self.proj_seq.weight[:, :D]
        w_right = self.proj_seq.weight[:, D:2*D]
        p_left = torch.matmul(emb, w_left.t())   # (B, L, hidden)
        p_right = torch.matmul(emb, w_right.t()) # (B, L, hidden)
        feat_seq = p_left.unsqueeze(2) + p_right.unsqueeze(1) # (B, L, L, hidden)

        # 2. Physics channel
        if self.use_physics:
            if bpp is None:
                raise ValueError("Physics is ON but bpp is None!")
            feat_bpp = bpp.to(dtype=emb.dtype).unsqueeze(-1) * self.proj_bpp.weight.view(1, 1, 1, -1)
        else:
            feat_bpp = 0.0

        # Combine channels: (B, L, L, hidden) -> (B, hidden, L, L)
        x = (feat_seq + feat_bpp + self.bias.view(1, 1, 1, -1)).permute(0, 3, 1, 2)

        for blk in self.blocks:
            x = blk(x)
        logits = self.out(x).squeeze(1) # (B, L, L)

        # Symmetrize
        logits = (logits + logits.transpose(1, 2)) / 2.0

        if is_2d:
            return logits.squeeze(0)
        return logits
