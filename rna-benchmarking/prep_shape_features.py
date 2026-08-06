"""prep_shape_features.py — SHAPE/DMS Reactivity Feature Extractor.

Parses raw 1D SHAPE and DMS reactivity tables, enforces strict sense checks
(paired bases must be less reactive than unpaired bases), and constructs 2D pair
reactivity outer product matrices: R(i, j) = r_i * r_j.
"""

import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def compute_shape_outer_product(reactivity_vector):
    """Compute symmetric 2D pair reactivity matrix R(i, j) = r_i * r_j.
    
    Reactivity values represent nucleotide flexibility (unpaired = high ~1.5-2.5; paired = low ~0.0-0.2).
    A high value in R(i, j) indicates BOTH nucleotides are flexible/unpaired, penalizing base pair formation.
    """
    r = np.array(reactivity_vector, dtype=np.float32)
    # Clamp negative noise to 0.0, normalize to [0, 3.0]
    r = np.clip(r, 0.0, 3.0)
    # Outer product matrix (L x L)
    R = np.outer(r, r)
    return R


def verify_reactivity_sense(reactivity_vector, pairs):
    """Sense check: Paired bases must have lower average reactivity than unpaired bases."""
    L = len(reactivity_vector)
    paired_indices = set(x for p in pairs for x in p)
    
    pv = [reactivity_vector[i] for i in range(L) if i in paired_indices and reactivity_vector[i] >= 0]
    uv = [reactivity_vector[i] for i in range(L) if i not in paired_indices and reactivity_vector[i] >= 0]
    
    mp = float(np.mean(pv)) if pv else 0.0
    mu = float(np.mean(uv)) if uv else 0.0
    
    is_valid = mp < mu
    return is_valid, mp, mu


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--test-sense":
        print("[test] Testing SHAPE outer product reactivity matrix construction...", flush=True)
        # Mock reactivity: position 2 and 5 paired (low reactivity 0.1), others unpaired (high reactivity 2.0)
        mock_r = [2.0, 0.1, 1.8, 1.9, 0.1, 2.2]
        mock_pairs = {(1, 4)}
        
        ok, mp, mu = verify_reactivity_sense(mock_r, mock_pairs)
        print(f"[test] Sense check: paired_mean={mp:.2f}, unpaired_mean={mu:.2f} -> Valid={ok}")
        
        R = compute_shape_outer_product(mock_r)
        print(f"[test] Outer product matrix R shape={R.shape}, max={R.max():.2f}, min={R.min():.2f}")


if __name__ == "__main__":
    main()
