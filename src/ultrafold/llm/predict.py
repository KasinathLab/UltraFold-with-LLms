"""predict.py — end-to-end sequence -> secondary structure with the frozen-DGRNA
probe system.

Pipeline (see README.md and docs/llm_dgrna_head.md):
  sequence
    -> frozen DGRNA embeddings (L, 768)                       [backbone.py]
    -> length-routed probe head -> L×L logits -> sigmoid      [head.py]
    -> symmetrize -> nested-DP / greedy decode                [decode.py]
    -> pairs + dot-bracket + contact matrix.

Length routing (matches the deployed benchmark):
  * L <= 150  : general band head          (probe_dgrna.pt,            InstanceNorm)
  * L  > 150  : tiled long-range "Part D"   (probe_dgrna_tiled_partD.pt, ChannelNorm)

The short head was not trained on long RNAs and vice-versa; a single unified head is
feasible but deferred (see docs/llm_dgrna_head.md §"Two-head deployment").
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import backbone as _bk
from .decode import MIN_SEP, matrix_from_pairs, pairs_deployed, pairs_to_dotbracket
from .head import build_probe_head

_WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
SHORT_MAXLEN = 150
_HEAD_SPECS = {
    "short": {"ckpt": "probe_dgrna.pt", "norm": "instance"},
    "long": {"ckpt": "probe_dgrna_tiled_partD.pt", "norm": "channel"},
}


class DGRNAFolder:
    """Loads the frozen backbone + probe heads once and folds sequences. Reuse one
    instance across many sequences to amortize model loading."""

    def __init__(self, device=None, tau=0.1, dp_maxlen=600):
        self.device = torch.device(device) if device is not None else _default_device()
        self.tau = tau
        self.dp_maxlen = dp_maxlen
        self._embed_fn = None
        self._dim = None
        self._heads = {}

    def _embedder(self):
        if self._embed_fn is None:
            self._embed_fn, self._dim = _bk.make_dgrna_embedder(self.device)
        return self._embed_fn, self._dim

    def _head(self, key, dim):
        if key not in self._heads:
            spec = _HEAD_SPECS[key]
            head = build_probe_head(dim, hidden=128, n_blocks=4, norm=spec["norm"])
            head = head.to(self.device).eval()
            state = torch.load(os.path.join(_WEIGHTS_DIR, spec["ckpt"]),
                               map_location=self.device)
            head.load_state_dict(state)
            self._heads[key] = head
        return self._heads[key]

    def contact_map(self, sequence):
        """Return the symmetric L×L base-pair probability map (NumPy, float)."""
        embed_fn, dim = self._embedder()
        key = "short" if len(sequence) <= SHORT_MAXLEN else "long"
        head = self._head(key, dim)
        emb = embed_fn(sequence).to(self.device).unsqueeze(0)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = head(emb)[0]
        cm = torch.sigmoid(logits).float().cpu().numpy()
        return (cm + cm.T) / 2.0

    def fold(self, sequence):
        """Fold one sequence. Returns a dict with keys:
          'pairs'      : sorted list of 0-indexed (i, j) base pairs,
          'dotbracket' : dot-bracket string (nested pairs only; see decode.py),
          'matrix'     : symmetric L×L 0/1 contact matrix (NumPy),
          'length'     : sequence length,
          'head'       : which head was used ('short' | 'long')."""
        L = len(sequence)
        cm = self.contact_map(sequence)
        pairs = pairs_deployed(cm, tau=self.tau, dp_maxlen=self.dp_maxlen, min_sep=MIN_SEP)
        pairs = sorted(pairs)
        return {
            "pairs": pairs,
            "dotbracket": pairs_to_dotbracket(pairs, L),
            "matrix": matrix_from_pairs(pairs, L),
            "length": L,
            "head": "short" if L <= SHORT_MAXLEN else "long",
        }


def _default_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def fold(sequence, device=None, tau=0.1, dp_maxlen=600):
    """Convenience one-shot fold. For many sequences, build a DGRNAFolder once and
    call .fold() repeatedly (avoids reloading the backbone each time)."""
    return DGRNAFolder(device=device, tau=tau, dp_maxlen=dp_maxlen).fold(sequence)
