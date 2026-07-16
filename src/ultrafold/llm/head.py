"""head.py — the small trained probe head that reads a base-pair map off frozen
DGRNA embeddings.

Architecture (the only trained component of the system; ~0.85M params):
  per-token embeddings (L, D=768)
    -> outer-concat pair representation (L, L, 2D)
    -> Linear(2D -> hidden=128)
    -> `n_blocks` conv-residual blocks
    -> Conv2d(hidden -> 1)  == raw pair logits
    -> symmetrize.

Two norm variants matter:
  * norm="instance" (nn.InstanceNorm2d): the "short" band head (probe_dgrna.pt).
  * norm="channel"  (per-cell ChannelNorm): the tiled long-range head
    (probe_dgrna_tiled_partD.pt). ChannelNorm normalizes over channels at each
    (h, w) cell independently, so a tile computed in isolation is numerically
    identical to the same cells of a full-map forward — this is what makes the
    tiled long-range inference exact.

Extracted verbatim (behavior-preserving) from compare_backbones.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each (h, w) cell (param-free, matching the
    InstanceNorm convention). Per-cell, hence block-tile composable."""

    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.eps = eps

    def forward(self, x):  # (B, C, H, W)
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(var + self.eps)


def _make_norm(c, norm):
    return ChannelNorm(c) if norm == "channel" else nn.InstanceNorm2d(c)


class ConvBlock(nn.Module):
    def __init__(self, c, k, norm):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 1)
        self.n1 = _make_norm(c, norm)
        self.c2 = nn.Conv2d(c, c, k, padding="same")
        self.n2 = _make_norm(c, norm)
        self.act = nn.ReLU()

    def forward(self, x):
        r = x
        x = self.act(self.n1(self.c1(x)))
        x = self.act(self.n2(self.c2(x)))
        return x + r


class ProbeHead(nn.Module):
    def __init__(self, in_dim=768, hidden=128, n_blocks=4, kernel=3, norm="instance"):
        super().__init__()
        self.proj = nn.Linear(2 * in_dim, hidden)
        self.blocks = nn.ModuleList([ConvBlock(hidden, kernel, norm) for _ in range(n_blocks)])
        self.out = nn.Conv2d(hidden, 1, kernel, padding="same")

    def forward(self, emb):  # emb: (B, L, D) -> (B, L, L) symmetric logits
        b, L, D = emb.shape
        left = emb.unsqueeze(2).expand(b, L, L, D)
        right = emb.unsqueeze(1).expand(b, L, L, D)
        x = self.proj(torch.cat([left, right], -1)).permute(0, 3, 1, 2)
        for blk in self.blocks:
            x = blk(x)
        x = self.out(x)
        x = x.triu(1)
        x = x + x.transpose(-1, -2)
        return x.squeeze(1)


def build_probe_head(in_dim=768, hidden=128, n_blocks=4, kernel=3, norm="instance"):
    """Factory for a probe head. Set ``norm`` per head: "instance" for the short band
    head (probe_dgrna.pt), "channel" for the tiled long-range head
    (probe_dgrna_tiled_partD.pt). predict.py always passes it explicitly."""
    return ProbeHead(in_dim=in_dim, hidden=hidden, n_blocks=n_blocks, kernel=kernel, norm=norm)


def tile_logits(head, emb_rows, emb_cols):
    """RAW (un-symmetrized) pair logits for two token ranges, reusing the trained
    head's proj/blocks/out exactly — for memory-bounded tiled inference on very long
    sequences. Bypasses ProbeHead.forward's internal triu+transpose so symmetrization
    is done once at the full-map level (averaging per-tile would halve off-diagonal
    long-range cells). Row index = first range (i), col index = second (j).

    With norm="channel" (ChannelNorm) this is numerically identical to the
    corresponding block of a full-map forward (max err ~1e-3)."""
    Tr, D = emb_rows.shape
    Tc = emb_cols.shape[0]
    left = emb_rows[:, None, :].expand(Tr, Tc, D)
    right = emb_cols[None, :, :].expand(Tr, Tc, D)
    x = head.proj(torch.cat([left, right], -1)).permute(2, 0, 1).unsqueeze(0)
    for blk in head.blocks:
        x = blk(x)
    x = head.out(x)
    return x[0, 0]  # (Tr, Tc) raw logits
