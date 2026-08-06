import numpy as np
import random

def dot_bracket_to_matrix(db_str: str) -> np.ndarray:
    """
    Converts a dot-bracket RNA secondary structure string into a binary contact matrix.
    Symmetric matrix of shape (L, L) where matrix[i, j] = 1 if base i and base j pair.
    """
    L = len(db_str)
    matrix = np.zeros((L, L), dtype=np.int32)
    stack = []
    for idx, char in enumerate(db_str):
        if char == '(':
            stack.append(idx)
        elif char == ')':
            if len(stack) > 0:
                start = stack.pop()
                matrix[start, idx] = 1
                matrix[idx, start] = 1
    return matrix

def generate_matching_sequence(structure: str, seed: int = 42) -> str:
    """
    Generates an RNA sequence (A, C, G, U) that is biophysically compatible with 
    the given dot-bracket structure. Paired positions will contain canonical 
    (A-U, G-C) or wobble (G-U) base pairs.
    """
    random.seed(seed)
    L = len(structure)
    seq = [None] * L
    stack = []
    
    # Possible base pairs (primary and wobble)
    pairs = [("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")]
    
    for idx, char in enumerate(structure):
        if char == '(':
            stack.append(idx)
        elif char == ')':
            if len(stack) > 0:
                start = stack.pop()
                pair = random.choice(pairs)
                seq[start] = pair[0]
                seq[idx] = pair[1]
                
    # Fill in unpaired bases
    for idx in range(L):
        if seq[idx] is None:
            seq[idx] = random.choice(["A", "C", "G", "U"])
            
    return "".join(seq)

def get_mock_dataset() -> dict:
    """
    Generates and returns the mock dataset grouped by sequence length tiers.
    """
    # 1. Short Tier (L = 40): a single hairpin-loop structure
    db_short = "(((((((((...((((......))))...))))))))).."
    seq_short = generate_matching_sequence(db_short, seed=10)
    
    # 2. Medium Tier (L = 120): sequential stem loops with single-stranded tails
    # 8 open, 4 dot, 8 open, 8 dot, 8 close, 4 dot, 8 open, 8 dot, 8 close, 4 dot, 8 close, 44 dot
    db_med = "((((((((....((((((((........))))))))....((((((((........))))))))....))))))))" + "." * 44
    seq_med = generate_matching_sequence(db_med, seed=20)
    
    # 3. Long Tier (L = 350): complex multi-stem loops
    # 10 open, 4 dot, repeating (8 open, 8 dot, 8 close, 4 dot) x 5, 10 close, 186 dot
    db_long = ("((((((((((...." + "((((((((........))))))))...." * 5 + "))))))))))") + "." * 186
    seq_long = generate_matching_sequence(db_long, seed=30)
    
    dataset = {
        "short": {
            "name": "Short Tier (tRNA/Hairpin loop)",
            "sequence": seq_short,
            "structure": db_short,
            "matrix": dot_bracket_to_matrix(db_short)
        },
        "medium": {
            "name": "Medium Tier (5S rRNA-like)",
            "sequence": seq_med,
            "structure": db_med,
            "matrix": dot_bracket_to_matrix(db_med)
        },
        "long": {
            "name": "Long Tier (Group I Intron-like)",
            "sequence": seq_long,
            "structure": db_long,
            "matrix": dot_bracket_to_matrix(db_long)
        }
    }
    return dataset

if __name__ == "__main__":
    # Self-test block to check generation logic
    data = get_mock_dataset()
    for tier, info in data.items():
        print(f"Tier: {info['name']}")
        print(f"Sequence ({len(info['sequence'])} nt): {info['sequence']}")
        print(f"Structure ({len(info['structure'])} nt): {info['structure']}")
        matrix = info['matrix']
        print(f"Contact Matrix Shape: {matrix.shape}, Total base pairs: {matrix.sum() // 2}\n")
