"""
rinalmo_probe_head.py — RiNALMo Probe Head with Physics ON / Physics OFF (Bypass).

When physics is ON:
  proj = Linear(2 * in_dim + 1, hidden)
  Feeds concatenated [left_emb, right_emb, bpp] into 4-block ConvNet.

When physics is OFF:
  proj = Linear(2 * in_dim, hidden)
  True bypass: no BPP is fed, BPP is completely ignored and has mathematically zero effect on logits.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, channels, k=3):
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


class RiNALMoProbeHead(nn.Module):
    def __init__(self, in_dim=1280, hidden=128, n_blocks=4, kernel=3, physics=True):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.physics = physics
        
        proj_in = (2 * in_dim + 1) if physics else (2 * in_dim)
        self.proj = nn.Linear(proj_in, hidden)
        self.blocks = nn.ModuleList([ConvBlock(hidden, kernel) for _ in range(n_blocks)])
        self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

    def forward(self, emb, bpp=None):
        """
        Args:
            emb: (B, L, in_dim)
            bpp: (B, L, L) or None if physics is OFF
        Returns:
            logits: (B, L, L) upper-triangle symmetrized logits
        """
        b, L, D = emb.shape
        w_left = self.proj.weight[:, :D]
        w_right = self.proj.weight[:, D:2*D]
        bias = self.proj.bias
        
        p_left = torch.matmul(emb, w_left.t())   # (B, L, hidden)
        p_right = torch.matmul(emb, w_right.t()) # (B, L, hidden)
        
        if self.physics:
            if bpp is None:
                raise ValueError("BPP matrix required when physics is ON")
            w_phys = self.proj.weight[:, 2*D:]
            p_phys = bpp.unsqueeze(-1) * w_phys.view(1, 1, 1, -1) # (B, L, L, hidden)
            feat_proj = p_left.unsqueeze(2) + p_right.unsqueeze(1) + p_phys + bias.view(1, 1, 1, -1)
        else:
            # True bypass: BPP is completely absent
            feat_proj = p_left.unsqueeze(2) + p_right.unsqueeze(1) + bias.view(1, 1, 1, -1)
            
        x = feat_proj.permute(0, 3, 1, 2) # (B, hidden, L, L)
        for blk in self.blocks:
            x = blk(x)
        x = self.out(x)
        x = x.squeeze(1) # (B, L, L)
        
        # Upper triangle candidate pairs + symmetrize
        x = x.triu(1)
        x = x + x.transpose(-1, -2)
        return x
