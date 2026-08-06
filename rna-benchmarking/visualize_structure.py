"""visualize_structure.py — RNA Secondary Structure Comparison Visualizer.

Generates color-coded terminal alignment comparisons and exports professional 2D Arc Diagram
SVG files comparing Predicted vs. Ground-Truth dot-bracket structures.
"""

import os
import argparse
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Unicode markers for base pairing status
TP_MARK = "✔"  # True Positive (correctly predicted pair)
FP_MARK = "✗"  # False Positive (incorrectly predicted pair)
FN_MARK = "⚠"  # False Negative (missed ground truth pair)
UN_MARK = "·"  # Correctly predicted unpaired


def db_to_pairs(db_string):
    """Convert dot-bracket string to set of 0-indexed base pairs."""
    pairs = set()
    stack = []
    for idx, char in enumerate(db_string):
        if char == "(":
            stack.append(idx)
        elif char == ")":
            if stack:
                left = stack.pop()
                pairs.add((left, idx))
    return pairs


def generate_ascii_comparison(sequence, gold_db, pred_db):
    """Generate color-coded terminal text alignment comparison."""
    L = len(sequence)
    gold_pairs = db_to_pairs(gold_db)
    pred_pairs = db_to_pairs(pred_db)

    # ANSI Colors
    GREEN = "\033[92m"  # TP
    RED = "\033[91m"    # FP
    BLUE = "\033[94m"   # FN
    RESET = "\033[0m"

    marks = []
    gold_flat = ["."] * L
    pred_flat = ["."] * L

    for i, j in gold_pairs:
        gold_flat[i] = "("
        gold_flat[j] = ")"
    for i, j in pred_pairs:
        pred_flat[i] = "("
        pred_flat[j] = ")"

    for idx in range(L):
        # Check if position is involved in TP, FP, or FN
        in_gold = any(idx in p for p in gold_pairs)
        in_pred = any(idx in p for p in pred_pairs)

        is_tp = False
        is_fn = False
        is_fp = False

        if in_gold and in_pred:
            # Check if paired with same partner
            gold_partner = next(other for p in gold_pairs for other in p if other != idx and idx in p)
            pred_partner = next(other for p in pred_pairs for other in p if other != idx and idx in p)
            if gold_partner == pred_partner:
                is_tp = True
            else:
                is_fp = True
                is_fn = True
        elif in_gold and not in_pred:
            is_fn = True
        elif in_pred and not in_gold:
            is_fp = True

        if is_tp:
            marks.append(f"{GREEN}{TP_MARK}{RESET}")
        elif is_fp:
            marks.append(f"{RED}{FP_MARK}{RESET}")
        elif is_fn:
            marks.append(f"{BLUE}{FN_MARK}{RESET}")
        else:
            marks.append(UN_MARK)

    print("\n--- Secondary Structure Alignment ---")
    print(f"Sequence:   {' '.join(list(sequence))}")
    print(f"Gold Structure: {' '.join(gold_flat)}")
    print(f"Pred Structure: {' '.join(pred_flat)}")
    print(f"Status:     {' '.join(marks)}")
    print(f"Legend:     {GREEN}{TP_MARK} Correct Pair{RESET} | {RED}{FP_MARK} Incorrect Pair{RESET} | {BLUE}{FN_MARK} Missed Pair{RESET} | {UN_MARK} Unpaired\n")


def generate_svg_arc_diagram(sequence, gold_db, pred_db, out_svg_path):
    """Export standard 2D Arc Diagram comparing predicted vs gold structures to SVG."""
    L = len(sequence)
    gold_pairs = db_to_pairs(gold_db)
    pred_pairs = db_to_pairs(pred_db)

    # SVG layout settings
    margin_x = 40
    spacing_x = 25
    width = L * spacing_x + margin_x * 2
    height = 300
    baseline_y = 200

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" style="background-color:#1a1a1a;">')

    # Draw title
    svg.append(f'<text x="20" y="30" fill="#ffffff" font-family="sans-serif" font-size="16" font-weight="bold">RNA Structure Comparison: Prediction vs. Gold</text>')
    # Draw legend
    svg.append(f'<circle cx="20" cy="55" r="5" fill="#4caf50"/>')
    svg.append(f'<text x="32" y="59" fill="#cccccc" font-family="sans-serif" font-size="12">Correct Pair (True Positive)</text>')
    svg.append(f'<circle cx="220" cy="55" r="5" fill="#f44336"/>')
    svg.append(f'<text x="232" y="59" fill="#cccccc" font-family="sans-serif" font-size="12">Incorrect Pair (False Positive)</text>')
    svg.append(f'<circle cx="440" cy="55" r="5" fill="#2196f3"/>')
    svg.append(f'<text x="452" y="59" fill="#cccccc" font-family="sans-serif" font-size="12">Missed Pair (False Negative)</text>')

    # Pre-calculate node positions
    xs = [margin_x + i * spacing_x for i in range(L)]

    # Draw base-pair arcs
    # Green = TP (pair is in both gold and pred)
    # Red = FP (pair is in pred but not gold)
    # Blue = FN (pair is in gold but not pred)
    all_pairs = gold_pairs | pred_pairs
    for i, j in sorted(all_pairs):
        is_in_gold = (i, j) in gold_pairs
        is_in_pred = (i, j) in pred_pairs

        if is_in_gold and is_in_pred:
            color = "#4caf50"  # Green
            stroke_w = 3
            dash = ""
        elif is_in_pred and not is_in_gold:
            color = "#f44336"  # Red
            stroke_w = 2.5
            dash = 'stroke-dasharray="4,4"'
        else:
            color = "#2196f3"  # Blue
            stroke_w = 2.5
            dash = 'stroke-dasharray="2,2"'

        # Draw semi-circular arc
        x1 = xs[i]
        x2 = xs[j]
        radius = (x2 - x1) / 2
        center_x = x1 + radius
        # SVG path for semi-circle arc pointing upwards
        path_d = f"M {x1} {baseline_y} A {radius} {radius} 0 0 1 {x2} {baseline_y}"
        svg.append(f'<path d="{path_d}" fill="none" stroke="{color}" stroke-width="{stroke_w}" {dash} opacity="0.8"/>')

    # Draw nucleotides
    for idx, base in enumerate(sequence):
        cx = xs[idx]
        svg.append(f'<circle cx="{cx}" cy="{baseline_y}" r="10" fill="#2d2d2d" stroke="#555555" stroke-width="1.5"/>')
        svg.append(f'<text x="{cx}" y="{baseline_y+4}" fill="#ffffff" font-family="sans-serif" font-size="11" font-weight="bold" text-anchor="middle">{base}</text>')
        svg.append(f'<text x="{cx}" y="{baseline_y+25}" fill="#888888" font-family="sans-serif" font-size="9" text-anchor="middle">{idx}</text>')

    svg.append('</svg>')

    os.makedirs(os.path.dirname(out_svg_path), exist_ok=True)
    with open(out_svg_path, "w") as f:
        f.write("\n".join(svg))
    print(f"Generated SVG Arc Diagram visualization -> {out_svg_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize RNA structures prediction vs gold")
    parser.add_argument("--sequence", required=True, help="Raw RNA sequence")
    parser.add_argument("--gold", required=True, help="Ground truth dot-bracket structure")
    parser.add_argument("--pred", required=True, help="Predicted dot-bracket structure")
    parser.add_argument("--svg", default=os.path.join(HERE, "visualizations", "arc_diagram.svg"), help="Output SVG filepath")
    args = parser.parse_args()

    # Align inputs length check
    L = len(args.sequence)
    if len(args.gold) != L or len(args.pred) != L:
        print(f"Error: Length mismatch! Sequence={L}, Gold={len(args.gold)}, Pred={len(args.pred)}")
        sys.exit(1)

    generate_ascii_comparison(args.sequence, args.gold, args.pred)
    generate_svg_arc_diagram(args.sequence, args.gold, args.pred, args.svg)


if __name__ == "__main__":
    main()
