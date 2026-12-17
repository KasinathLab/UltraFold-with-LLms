"""Optional pair-logit correction for the matched RiNALMo pilot."""

import torch
from torch import nn


class AlignmentCorrection(nn.Module):
    """Correct pair logits using screened alignment features.

    Features are APC mutual information, pairwise coverage, and effective
    depth, in that order. The boolean mask marks supported pair positions.
    Upstream feature generation owns normalization and provenance.
    """

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 1)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, logits, features=None, supported=None):
        if features is None and supported is None:
            return logits
        if (
            features is None
            or supported is None
            or features.shape != logits.shape + (3,)
            or supported.shape != logits.shape
            or supported.dtype != torch.bool
        ):
            raise ValueError("Expected three alignment features and a boolean mask per pair")

        supported_features = torch.where(supported.unsqueeze(-1), features, 0)
        delta = self.projection(supported_features.to(self.projection.weight)).squeeze(-1)
        return torch.where(supported, logits + delta.to(logits), logits)
