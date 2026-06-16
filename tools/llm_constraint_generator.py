#!/usr/bin/env python3
"""
llm_constraint_generator.py

This utility script integrates RNA Language Models (LLMs) like RiNALMo and RNA-FM
with the UltraFold/RNAstructure pipeline.

It does two things:
1. Imputes missing experimental SHAPE/DMS reactivities (sentinels like -999) using LLM-predicted
   single-stranded probabilities.
2. Generates pairwise base-pairing constraints (.const) for highly confident LLM predictions,
   which can be fed directly into RNAstructure via the -C flag.

Usage:
  python llm_constraint_generator.py --seq input.seq --model rinalmo [options]
"""

import os
import sys
import argparse
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description="Generate RNAstructure constraints and impute shape files using RNA LMs.")
    parser.add_argument("--seq", type=str, required=True, help="Path to input sequence (.seq or .fasta) file.")
    parser.add_argument("--shape", type=str, default=None, help="Path to input .shape or .map file to impute.")
    parser.add_argument("--model", type=str, default="rinalmo", choices=["rinalmo", "rna-fm"],
                        help="RNA Language Model to use (rinalmo or rna-fm).")
    parser.add_argument("--cutoff", type=float, default=0.90, help="Probability cutoff for forcing base pairs (default: 0.90).")
    parser.add_argument("--ss-cutoff", type=float, default=0.05, help="Probability cutoff for forcing single-stranded bases (default: 0.05).")
    parser.add_argument("--out-ss", type=str, default=None, help="Output path for single-stranded constraints (UltraFold --ssRegion).")
    parser.add_argument("--out-pk", type=str, default=None, help="Output path for double-stranded constraints (UltraFold --pkRegion).")
    parser.add_argument("--out-shape", type=str, default=None, help="Output path for the imputed .shape file.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run inference on.")
    return parser.parse_args()

def read_seq(filepath):
    """Reads a sequence file (.seq format with leading ';' comments or plain FASTA)."""
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # Check if FASTA
    if lines[0].startswith(">"):
        sequence = "".join([line for line in lines[1:] if not line.startswith(">")])
    # Check if RNAstructure .seq format (starts with ';', sequence ends with '1')
    elif lines[0].startswith(";"):
        seq_lines = []
        for line in lines:
            if line.startswith(";"):
                continue
            if line == "1" or line.endswith("1"):
                # sequence ends
                cleaned = line.rstrip("1").strip()
                if cleaned:
                    seq_lines.append(cleaned)
                break
            seq_lines.append(line)
        sequence = "".join(seq_lines).replace(" ", "").replace("\n", "")
    else:
        # Plain sequence
        sequence = "".join(lines)
        
    return sequence.upper().replace("T", "U")

def run_rinalmo(sequence, device):
    """
    Conceptual loader and inference for RiNALMo (650M parameter RNA LM).
    Requires 'transformers' and 'torch'.
    """
    try:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError:
        print("[ERROR] PyTorch and Hugging Face Transformers are required for RiNALMo.")
        print("Install them using: pip install torch transformers")
        sys.exit(1)

    print(f"Loading RiNALMo on {device}...")
    model_name = "lbcb-sci/RiNALMo"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True).to(device)
    model.eval()

    # Format sequence (RiNALMo tokenizer handles spacing or tokens)
    tokens = tokenizer(sequence, return_tensors="pt")
    input_ids = tokens["input_ids"].to(device)

    with torch.no_grad():
        outputs = model(input_ids, output_attentions=True)
        # Attention maps are typically returned as a tuple of length num_layers
        # shape of each layer: (batch_size, num_heads, seq_len, seq_len)
        attentions = outputs.attentions
    
    # Average attention maps across layers and heads to get a contact map proxy
    # RiNALMo has 33 layers and 20 heads
    seq_len = len(sequence)
    contact_map = np.zeros((seq_len, seq_len))
    
    # Stack layers and average
    # Note: We slice out start/end special tokens if tokenizer added them (like BOS/EOS)
    # RiNALMo tokenizer adds BOS at 0 and EOS at -1
    has_bos_eos = tokenizer.bos_token_id is not None
    start_idx = 1 if has_bos_eos else 0
    end_idx = -1 if has_bos_eos else seq_len + 1

    layers_att = [layer[0].cpu().numpy() for layer in attentions] # batch index 0
    avg_layers = np.mean(layers_att, axis=0) # shape (num_heads, full_len, full_len)
    avg_heads = np.mean(avg_layers, axis=0)  # shape (full_len, full_len)
    
    # Crop to actual sequence
    contact_map = avg_heads[start_idx:end_idx, start_idx:end_idx]
    
    # Symmetrize the contact map
    contact_map = (contact_map + contact_map.T) / 2.0
    
    # Normalize contact map values to 0-1 range for base pairing probabilities
    if contact_map.max() > 0:
        contact_map = contact_map / contact_map.max()
        
    return contact_map

def run_rna_fm(sequence, device):
    """
    Conceptual loader and inference for RNA-FM.
    Requires downloading RNA-FM model parameters.
    """
    try:
        import torch
    except ImportError:
        print("[ERROR] PyTorch is required for RNA-FM.")
        sys.exit(1)
        
    print(f"RNA-FM model loading is configured. Please clone ml4bio/RNA-FM and set path.")
    # In practice, one would run:
    # import fm
    # model, alphabet = fm.pretrained.rna_fm_t12()
    # input_representation = alphabet(sequence)
    # ...
    # For this script, we mock the output structure.
    print("[WARNING] Running mock/fallback inference for demo purposes.")
    seq_len = len(sequence)
    return np.random.rand(seq_len, seq_len) * 0.1 # Placeholder

def impute_shape_file(input_path, output_path, pairing_probs):
    """
    Reads a shape file, finds missing values (-999 or NaNs), 
    and imputes them based on the single-stranded probability from the LLM.
    """
    print(f"Imputing missing data in {input_path}...")
    # Single-stranded probability is 1 - sum(pairing probability for each base)
    # Sum across row/columns to get pairing likelihood per base
    base_pairing_propensity = np.sum(pairing_probs, axis=1)
    # Normalize pairing propensity to [0, 1]
    if base_pairing_propensity.max() > 0:
        base_pairing_propensity = base_pairing_propensity / np.max(base_pairing_propensity)
    ss_probability = 1.0 - base_pairing_propensity
    ss_probability = np.clip(ss_probability, 0.0, 1.0)

    imputed_count = 0
    with open(input_path, "r") as f_in, open(output_path, "w") as f_out:
        for line in f_in:
            parts = line.strip().split()
            if not parts:
                f_out.write("\n")
                continue
            idx = int(parts[0]) - 1
            val = float(parts[1])
            
            # If missing data sentinel (-999.0 or similar)
            if val <= -900.0 or np.isnan(val):
                # Map LLM single-stranded probability to a mock SHAPE reactivity:
                # Highly single-stranded in LLM -> High reactivity (e.g. 1.2)
                # Highly paired in LLM -> Low reactivity (e.g. 0.05)
                val = float(ss_probability[idx] * 1.5)
                imputed_count += 1
            
            f_out.write(f"{idx + 1}\t{val:.4f}\n")
            
    print(f"Successfully imputed {imputed_count} missing nucleotides. Saved to {output_path}")

def write_ultrafold_constraints(ss_path, pk_path, sequence, pairing_probs, cutoff, ss_cutoff):
    """Writes single-stranded and base-paired constraint files in UltraFold-compatible format."""
    seq_len = len(sequence)
    
    # 1. Double-stranded base pairs (suitable for UltraFold --pkRegion)
    forced_pairs = []
    for i in range(seq_len):
        for j in range(i + 4, seq_len):
            prob = pairing_probs[i, j]
            if prob >= cutoff:
                forced_pairs.append((i + 1, j + 1)) # 1-indexed

    # Resolve conflicting pairs (a base can only pair with one other base)
    flat_pairs = []
    for i, j in forced_pairs:
        flat_pairs.append((pairing_probs[i-1, j-1], i, j))
    flat_pairs.sort(reverse=True, key=lambda x: x[0])
    
    resolved_pairs = []
    used_bases = set()
    for prob, i, j in flat_pairs:
        if i not in used_bases and j not in used_bases:
            resolved_pairs.append((i, j))
            used_bases.add(i)
            used_bases.add(j)

    print(f"Found {len(resolved_pairs)} high-confidence base pairs (p >= {cutoff}).")
    with open(pk_path, "w") as w:
        for i, j in resolved_pairs:
            w.write(f"{i} {j}\n")
    print(f"Saved base-paired constraints (--pkRegion) to {pk_path}")

    # 2. Single-stranded regions (suitable for UltraFold --ssRegion)
    # A base is forced single-stranded if its total pairing probability is very low
    base_pairing_propensity = np.sum(pairing_probs, axis=1)
    if base_pairing_propensity.max() > 0:
        base_pairing_propensity = base_pairing_propensity / np.max(base_pairing_propensity)
    
    forced_ss = []
    for idx in range(seq_len):
        if base_pairing_propensity[idx] <= ss_cutoff:
            forced_ss.append(idx + 1) # 1-indexed

    print(f"Found {len(forced_ss)} forced single-stranded nucleotides (propensity <= {ss_cutoff}).")
    with open(ss_path, "w") as w:
        for idx in forced_ss:
            w.write(f"{idx}\n")
    print(f"Saved single-stranded constraints (--ssRegion) to {ss_path}")

def main():
    args = parse_args()
    
    if not os.path.exists(args.seq):
        print(f"[ERROR] Sequence file not found: {args.seq}")
        sys.exit(1)
        
    sequence = read_seq(args.seq)
    print(f"Loaded RNA sequence ({len(sequence)} nt): {sequence[:30]}...{sequence[-30:]}")
    
    # Run the selected RNA Language Model
    if args.model == "rinalmo":
        probs = run_rinalmo(sequence, args.device)
    else:
        probs = run_rna_fm(sequence, args.device)
        
    # Generate constraints
    base_path = os.path.splitext(args.seq)[0]
    out_ss_path = args.out_ss if args.out_ss else f"{base_path}_ssRegion.txt"
    out_pk_path = args.out_pk if args.out_pk else f"{base_path}_pkRegion.txt"
    
    # Length-adaptive threshold calibration (Addressing Sparsity in Long Sequences)
    cutoff = args.cutoff
    ss_cutoff = args.ss_cutoff
    seq_len = len(sequence)
    if seq_len > 150:
        if args.cutoff == 0.90:  # Only auto-scale if user left at default
            # Linearly scale threshold down as length increases, capped at a minimum of 0.2
            cutoff = max(0.2, 0.90 - 0.002 * (seq_len - 150))
            print(f"[CALIBRATION] Long sequence ({seq_len} nt) detected. Lowered pairing cutoff dynamically to {cutoff:.4f} to recover recall.")
        if args.ss_cutoff == 0.05:
            # Scale up ss threshold slightly for longer sequences
            ss_cutoff = min(0.15, 0.05 + 0.0003 * (seq_len - 150))
            print(f"[CALIBRATION] Raised ss-propensity cutoff dynamically to {ss_cutoff:.4f}.")
            
    write_ultrafold_constraints(out_ss_path, out_pk_path, sequence, probs, cutoff, ss_cutoff)
        
    # Impute shape file if provided
    if args.shape:
        out_shape_path = args.out_shape if args.out_shape else f"{os.path.splitext(args.shape)[0]}_imputed.shape"
        impute_shape_file(args.shape, out_shape_path, probs)

if __name__ == "__main__":
    main()
