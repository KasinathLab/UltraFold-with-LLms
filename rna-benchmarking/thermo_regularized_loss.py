#!/usr/bin/env python3
"""thermo_regularized_loss.py — Drop-in loss module combining BCE + Thermodynamic Regularization.

Adds a secondary loss term that penalizes predicted base-pair probabilities that diverge
from physics-based (EternaFold/Vienna) base-pair probability matrices. This keeps the
neural network grounded in thermodynamic reality and prevents overfitting to training families.

USAGE:
    from thermo_regularized_loss import ThermoRegularizedLoss

    loss_fn = ThermoRegularizedLoss(lambda_thermo=0.1)
    loss = loss_fn(predicted_logits, gold_target, physics_bpp)

BACKBONE-AGNOSTIC: This is a pure loss function — works with any model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermoRegularizedLoss(nn.Module):
    """Combined BCE + Thermodynamic Regularization Loss.

    total_loss = BCE(predicted, gold) + lambda * ThermodynamicPenalty(predicted, physics_bpp)

    The thermodynamic penalty can be one of:
      - 'mse':  Mean Squared Error between predicted probs and physics BPP
      - 'kl':   KL divergence between predicted probs and physics BPP
      - 'soft': Soft constraint — penalize predictions that are confident (>0.5)
                 where physics says probability is low (<0.1)

    Args:
        lambda_thermo: Weight of the thermodynamic regularization term (default: 0.1)
        mode: Type of regularization ('mse', 'kl', or 'soft')
        min_sep: Minimum separation between paired bases (default: 4)
    """

    def __init__(self, lambda_thermo=0.1, mode="mse", min_sep=4):
        super().__init__()
        self.lambda_thermo = lambda_thermo
        self.mode = mode
        self.min_sep = min_sep
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predicted_logits, gold_target, physics_bpp):
        """Compute combined loss.

        Args:
            predicted_logits: (L, L) raw logits from probe head (before sigmoid)
            gold_target: (L, L) binary target matrix (1 = paired, 0 = unpaired)
            physics_bpp: (L, L) physics-based base-pair probability matrix (0-1 values)

        Returns:
            total_loss: scalar tensor
        """
        L = predicted_logits.shape[0]

        # Create separation mask (only compute loss on positions >= min_sep apart)
        sep_mask = torch.triu(torch.ones((L, L), device=predicted_logits.device), diagonal=self.min_sep)
        sep_mask = sep_mask + sep_mask.T
        valid = sep_mask > 0

        # Primary loss: BCE against gold-standard base pairs
        bce_loss = self.bce(predicted_logits[valid], gold_target[valid])

        # Thermodynamic regularization
        if self.lambda_thermo <= 0:
            return bce_loss

        pred_probs = torch.sigmoid(predicted_logits)

        if self.mode == "mse":
            # MSE between predicted probabilities and physics BPP
            thermo_loss = F.mse_loss(pred_probs[valid], physics_bpp[valid])

        elif self.mode == "kl":
            # KL divergence: penalize predicted distribution diverging from physics
            # Clip to avoid log(0)
            p = pred_probs[valid].clamp(1e-7, 1 - 1e-7)
            q = physics_bpp[valid].clamp(1e-7, 1 - 1e-7)
            thermo_loss = (p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())).mean()

        elif self.mode == "soft":
            # Soft constraint: penalize high-confidence predictions where physics says "unlikely"
            # If physics_bpp < 0.1 but predicted > 0.5, apply penalty
            physics_unlikely = (physics_bpp[valid] < 0.1).float()
            pred_confident = torch.relu(pred_probs[valid] - 0.5)
            thermo_loss = (physics_unlikely * pred_confident ** 2).mean()

        else:
            raise ValueError(f"Unknown regularization mode: {self.mode}")

        total_loss = bce_loss + self.lambda_thermo * thermo_loss
        return total_loss


class ThermoRegularizedTrainer:
    """Drop-in replacement for the training loop that uses ThermoRegularizedLoss.

    USAGE EXAMPLE (backbone-agnostic):

        trainer = ThermoRegularizedTrainer(
            lambda_thermo=0.1,
            mode='mse'
        )

        # Inside your training loop:
        for seq, gold_pairs, physics_bpp in dataset:
            # Get backbone embeddings (replace with YOUR backbone)
            h = YOUR_BACKBONE(seq)

            # Get probe predictions
            logits = probe(h, physics_bpp)  # (1, L, L)

            # Build gold target matrix
            L = len(seq)
            target = torch.zeros((L, L), device=device)
            for i, j in gold_pairs:
                target[i, j] = 1.0
                target[j, i] = 1.0

            # Compute regularized loss
            loss = trainer.compute_loss(logits[0], target, physics_bpp[0])
            loss.backward()
            optimizer.step()
    """

    def __init__(self, lambda_thermo=0.1, mode="mse"):
        self.loss_fn = ThermoRegularizedLoss(
            lambda_thermo=lambda_thermo,
            mode=mode
        )

    def compute_loss(self, predicted_logits, gold_target, physics_bpp):
        """Compute the combined BCE + thermodynamic regularization loss.

        Args:
            predicted_logits: (L, L) raw logits
            gold_target: (L, L) binary gold-standard pairs
            physics_bpp: (L, L) EternaFold/Vienna BPP matrix

        Returns:
            loss: scalar tensor (backpropagation-ready)
        """
        return self.loss_fn(predicted_logits, gold_target, physics_bpp)


# ============================================================
# Standalone test / demonstration
# ============================================================

def demo():
    """Quick demonstration of the thermodynamic regularized loss."""
    L = 50
    device = torch.device("cpu")

    # Simulated data
    predicted_logits = torch.randn(L, L, device=device)
    gold_target = torch.zeros(L, L, device=device)
    gold_target[5, 45] = 1.0; gold_target[45, 5] = 1.0
    gold_target[10, 40] = 1.0; gold_target[40, 10] = 1.0
    physics_bpp = torch.rand(L, L, device=device) * 0.3  # Low physics probabilities

    print("=== Thermodynamic Regularization Loss Demo ===\n")

    for mode in ["mse", "kl", "soft"]:
        for lam in [0.0, 0.1, 0.5, 1.0]:
            loss_fn = ThermoRegularizedLoss(lambda_thermo=lam, mode=mode)
            loss = loss_fn(predicted_logits, gold_target, physics_bpp)
            print(f"  mode={mode:4s}  lambda={lam:.1f}  loss={loss.item():.4f}")
        print()

    print("All modes working correctly!")


if __name__ == "__main__":
    demo()
