import torch

def threshknot(prob_matrix: torch.Tensor, theta: float = 0.3, min_helix_length: int = 2) -> torch.Tensor:
    """
    Implements the ThreshKnot algorithm for RNA secondary structure prediction.
    ThreshKnot is a fast heuristic that allows for pseudoknot prediction.
    
    Args:
        prob_matrix: (N, N) symmetric tensor of base-pairing probabilities.
        theta: The probability threshold. Pairs below this are ignored.
        min_helix_length: Minimum number of stacked pairs to keep a helix.
        
    Returns:
        (N, N) binary tensor representing the predicted structure (1 for pair, 0 otherwise).
    """
    assert prob_matrix.ndim == 2, "prob_matrix must be 2D"
    assert prob_matrix.shape[0] == prob_matrix.shape[1], "prob_matrix must be square"
    
    N = prob_matrix.shape[0]
    pred_matrix = torch.zeros_like(prob_matrix)
    
    # 1. Apply threshold
    filtered_p = prob_matrix.clone()
    filtered_p[filtered_p < theta] = 0.0
    
    # 2. For each base i, find the partner j that maximizes P(i,j)
    # Get the max value and corresponding index along each row
    max_probs, max_indices = torch.max(filtered_p, dim=1)
    
    # 3. Keep pair (i, j) if j is the max for i AND i is the max for j
    # We iterate and build the initial set of pairs
    pairs = set()
    for i in range(N):
        if max_probs[i] > 0:
            j = max_indices[i].item()
            # Check if i is also the max for j
            if max_indices[j].item() == i:
                # Ensure i < j for canonical pairing
                u, v = min(i, j), max(i, j)
                pairs.add((u, v))
                
    # 4. Filter isolated pairs (helices shorter than min_helix_length)
    if min_helix_length > 1:
        # Group pairs into helices
        # A helix consists of nested pairs (i, j), (i+1, j-1), etc.
        helices = []
        visited = set()
        
        for (i, j) in sorted(pairs):
            if (i, j) in visited:
                continue
                
            current_helix = [(i, j)]
            visited.add((i, j))
            
            # Walk inward (i+1, j-1)
            u, v = i + 1, j - 1
            while u < v and (u, v) in pairs:
                current_helix.append((u, v))
                visited.add((u, v))
                u += 1
                v -= 1
                
            helices.append(current_helix)
            
        # Reconstruct pairs keeping only those in valid helices
        valid_pairs = []
        for h in helices:
            if len(h) >= min_helix_length:
                valid_pairs.extend(h)
    else:
        valid_pairs = list(pairs)
        
    # Build final binary matrix
    for (i, j) in valid_pairs:
        pred_matrix[i, j] = 1.0
        pred_matrix[j, i] = 1.0
        
    return pred_matrix


def batch_threshknot(prob_matrices: torch.Tensor, theta: float = 0.3, min_helix_length: int = 2) -> torch.Tensor:
    """
    Applies ThreshKnot to a batch of probability matrices.
    
    Args:
        prob_matrices: (B, N, N) symmetric tensors of base-pairing probabilities.
        theta: The probability threshold.
        min_helix_length: Minimum number of stacked pairs.
        
    Returns:
        (B, N, N) binary tensor of predicted structures.
    """
    B, N, _ = prob_matrices.shape
    preds = torch.zeros_like(prob_matrices)
    for b in range(B):
        preds[b] = threshknot(prob_matrices[b], theta, min_helix_length)
    return preds
