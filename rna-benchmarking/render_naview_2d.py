"""render_naview_2d.py — Side-by-Side 2D NAVIEW RNA Planar Comparison Generator.

Renders side-by-side 2D NAVIEW planar structure diagrams (Actual Ground-Truth vs. Model Prediction)
in a single image matching VARNA / RNAplot visual aesthetics.
"""

import os
import argparse
import sys
import RNA

HERE = os.path.dirname(os.path.abspath(__file__))


def get_naview_coords(db_str):
    """Call ViennaRNA get_xy_coordinates to get exact 2D NAVIEW planar (x, y) coordinates."""
    vrna_coords = RNA.get_xy_coordinates(db_str)
    L = len(db_str)
    coords = []
    for i in range(1, L + 1):
        pt = vrna_coords.get(i)
        coords.append((pt.X, pt.Y))
    return coords


def db_to_pairs(db_string):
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


def render_single_panel(sequence, db_str, reference_db, title, offset_x, margin=80, scale=1.2):
    """Render a single 2D NAVIEW structure panel at offset_x."""
    L = len(sequence)
    pairs = db_to_pairs(db_str)
    ref_pairs = db_to_pairs(reference_db) if reference_db else pairs

    raw_coords = get_naview_coords(db_str)
    xs = [c[0] for c in raw_coords]
    ys = [c[1] for c in raw_coords]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    panel_w = int((max_x - min_x) * scale + margin * 2)
    panel_h = int((max_y - min_y) * scale + margin * 2)

    coords = {}
    for i in range(L):
        nx = offset_x + margin + (raw_coords[i][0] - min_x) * scale
        ny = margin + (raw_coords[i][1] - min_y) * scale
        coords[i] = (nx, ny)

    svg = []
    # Panel Title
    svg.append(f'<text x="{offset_x + 30}" y="40" fill="#111827" font-family="sans-serif" font-size="18" font-weight="bold">{title}</text>')

    # 1. Draw backbone connection lines (gray strand)
    for i in range(L - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#9ca3af" stroke-width="3.5" stroke-linecap="round"/>')

    # 2. Draw base pairing hydrogen bond rungs
    for i, j in sorted(pairs):
        x1, y1 = coords[i]
        x2, y2 = coords[j]
        
        if reference_db:
            is_in_ref = (i, j) in ref_pairs
            if is_in_ref:
                color = "#ef4444"  # Red bond for matching pairs
                stroke_w = 3.0
                dash = ""
            else:
                color = "#dc2626"  # False Positive
                stroke_w = 2.5
                dash = 'stroke-dasharray="4,4"'
        else:
            color = "#ef4444"      # Red bond for ground truth
            stroke_w = 3.0
            dash = ""

        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{stroke_w}" {dash}/>')

    # 3. Draw nucleotide base node circles
    for i, base in enumerate(sequence):
        x, y = coords[i]
        is_paired = any(i in p for p in pairs)

        if is_paired:
            bg_col = "#a7f3d0"  # Soft Green for stem paired bases
            border_col = "#059669"
        else:
            bg_col = "#bae6fd"   # Soft Blue for loop bases
            border_col = "#0284c7"

        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7.5" fill="{bg_col}" stroke="{border_col}" stroke-width="1.5"/>')
        svg.append(f'<text x="{x:.2f}" y="{y+3.0:.2f}" fill="#1f2937" font-family="sans-serif" font-size="8.5" font-weight="bold" text-anchor="middle">{base}</text>')

        if (i + 1) % 10 == 0:
            lbl_x = x + 14
            lbl_y = y - 8
            svg.append(f'<text x="{lbl_x:.2f}" y="{lbl_y:.2f}" fill="#4b5563" font-family="sans-serif" font-size="9" font-weight="bold">{i+1}</text>')

    return svg, panel_w, panel_h


def render_side_by_side_svg(sequence, gold_db, pred_db, out_svg_path):
    """Render a side-by-side SVG comparing Actual vs Predicted structures."""
    pred_db = pred_db if pred_db else gold_db

    # Calculate layout width from gold structure panel
    raw_coords = get_naview_coords(gold_db)
    xs = [c[0] for c in raw_coords]
    ys = [c[1] for c in raw_coords]
    margin = 80
    scale = 1.2
    panel_w = int((max(xs) - min(xs)) * scale + margin * 2)
    panel_h = int((max(ys) - min(ys)) * scale + margin * 2)

    total_w = panel_w * 2 + 40
    total_h = max(panel_h, 350)

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" style="background-color:#ffffff;">')

    # Panel 1: Actual Ground-Truth
    svg1, _, _ = render_single_panel(sequence, gold_db, reference_db=None, title="Actual Ground-Truth Structure", offset_x=0, margin=margin, scale=scale)
    svg.extend(svg1)

    # Panel Divider Line
    svg.append(f'<line x1="{panel_w + 20}" y1="30" x2="{panel_w + 20}" y2="{total_h - 30}" stroke="#e5e7eb" stroke-width="2" stroke-dasharray="6,6"/>')

    # Panel 2: Predicted Structure
    svg2, _, _ = render_single_panel(sequence, pred_db, reference_db=gold_db, title="Model Predicted Structure", offset_x=panel_w + 40, margin=margin, scale=scale)
    svg.extend(svg2)

    svg.append('</svg>')

    os.makedirs(os.path.dirname(out_svg_path), exist_ok=True)
    with open(out_svg_path, "w") as f:
        f.write("\n".join(svg))
    print(f"Generated Side-by-Side 2D NAVIEW Comparison -> {out_svg_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Side-by-Side NAVIEW 2D Comparison Diagram")
    parser.add_argument("--sequence", required=True, help="RNA sequence")
    parser.add_argument("--gold", required=True, help="Gold secondary structure")
    parser.add_argument("--pred", default=None, help="Predicted secondary structure")
    parser.add_argument("--svg", default=os.path.join(HERE, "visualizations", "side_by_side_comparison.svg"), help="Output SVG path")
    args = parser.parse_args()

    render_side_by_side_svg(args.sequence, args.gold, args.pred, args.svg)


if __name__ == "__main__":
    main()
