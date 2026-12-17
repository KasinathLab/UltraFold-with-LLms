"""Render side-by-side NAVIEW RNA secondary-structure PDFs with colored pseudoknot pairs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import render_structure_comparison as R  # noqa: E402


def _load_decode_module():
    path = HERE / "pseudoknot_decode_20261102_v1/decode.py"
    spec = importlib.util.spec_from_file_location("pk_decode_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load decode module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_DECODE = _load_decode_module()
crossing_events = _DECODE.crossing_events
crossed_pairs = _DECODE.crossed_pairs

BLUE = "#346cb0"
GREEN = "#00856a"
ORANGE = "#cf6500"
INK = "#18314a"
MUTED = "#52667a"


@dataclass
class PanelStructure:
    label: str
    pairs: tuple[tuple[int, int], ...]


@dataclass
class RNAComparison:
    rna_id: str
    sequence: str
    subtitle: str
    reference: PanelStructure
    predictions: list[PanelStructure]
    observed: set[int] | None = None


def score_pairs(
    pred: Iterable[tuple[int, int]],
    gold: Iterable[tuple[int, int]],
    min_separation: int = 4,
    observed: set[int] | None = None,
) -> dict:
    """Compute structure F1 and exact verified crossing-pair metrics."""
    def keep(pair: tuple[int, int]) -> bool:
        i, j = pair
        if j - i < min_separation:
            return False
        if observed is not None and (i not in observed or j not in observed):
            return False
        return True

    pred_set = {tuple(p) for p in pred if keep(tuple(p))}
    gold_set = {tuple(p) for p in gold if keep(tuple(p))}

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    denom_all = len(pred_set) + len(gold_set)
    structure_f1 = (2.0 * tp / denom_all) if denom_all else 1.0

    ge = crossing_events(gold_set)
    pe = crossing_events(pred_set)
    gold_pk = {pair for event in ge for pair in event}
    pred_pk = {pair for event in pe for pair in event}
    verified_pk = {pair for event in (pe & ge) for pair in event}
    extra_pk = pred_pk - verified_pk
    denom_pk = len(pred_pk) + len(gold_pk)
    verified_pk_f1 = (2.0 * len(verified_pk) / denom_pk) if gold_pk else None

    return {
        "structure_f1": structure_f1,
        "verified_pk_f1": verified_pk_f1,
        "gold_pk": gold_pk,
        "pred_pk": pred_pk,
        "verified_pk": verified_pk,
        "extra_pk": extra_pk,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def draw_panel(
    ax,
    sequence: str,
    pairs: tuple[tuple[int, int], ...],
    gold: tuple[tuple[int, int], ...],
    *,
    is_reference: bool = False,
    label_limit: int = 100,
    layout_cache: dict | None = None,
    min_separation: int = 4,
    observed: set[int] | None = None,
) -> dict:
    """Draw a single NAVIEW structure with gray ordinary pairs and colored crossing pairs."""
    if layout_cache is None:
        layout_cache = {}
    key = (len(sequence), pairs)
    if key not in layout_cache:
        layout_cache[key] = R.layout(pairs, len(sequence), "naview")
    coords, scaffold, _ = layout_cache[key]

    # Ordinary pairs remain slate-gray so crossing overlays have clear contrast.
    R.draw_structure(ax, sequence, pairs, None, coords, scaffold, label_limit)

    stats = score_pairs(pairs, gold, min_separation=min_separation, observed=observed)
    if is_reference:
        groups = [(stats["gold_pk"], BLUE, "dashed")]
    else:
        groups = [
            (stats["verified_pk"], GREEN, "solid"),
            (stats["extra_pk"], ORANGE, "dashed"),
        ]
    for selected, color, style in groups:
        if selected:
            segments = np.array([[coords[i], coords[j]] for i, j in sorted(selected)])
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=color,
                    linestyles=style,
                    linewidths=1.5,
                    zorder=3,
                )
            )
    return stats


def _extract_pairs(spec: dict, length: int, base_dir: Path, default_index_base: int) -> tuple[tuple[int, int], ...]:
    if "pairs" in spec:
        base = spec.get("pair_index_base", default_index_base)
        return R.validate_pairs(spec["pairs"], length, base)
    if "dot_bracket" in spec:
        return R.parse_dot_bracket(spec["dot_bracket"], length)
    if "ct_path" in spec:
        return R.parse_ct(base_dir / spec["ct_path"], spec["sequence"])
    raise ValueError("Structure entry must include 'pairs', 'dot_bracket', or 'ct_path'.")


def load_manifest(
    manifest_path: Path,
    rna_ids: list[str] | None = None,
    models: list[str] | None = None,
) -> list[RNAComparison]:
    """Load RNA structures from a comparison manifest JSON."""
    path = manifest_path.resolve()
    data = json.loads(path.read_text())
    default_base = data.get("pair_index_base", 0)
    rows = data["rnas"]
    wanted_rnas = set(rna_ids) if rna_ids else None
    wanted_models = set(models) if models else None

    comparisons: list[RNAComparison] = []
    seen_ids: set[str] = set()
    for row in rows:
        rna_id = row["id"]
        if rna_id in seen_ids:
            raise ValueError(f"Duplicate RNA id in manifest: {rna_id}")
        seen_ids.add(rna_id)
        if wanted_rnas is not None and rna_id not in wanted_rnas:
            continue
        sequence = R.validate_sequence(row["sequence"])
        length = len(sequence)
        ref_pairs = _extract_pairs(row["reference"], length, path.parent, default_base)
        reference = PanelStructure(label="Published reference", pairs=ref_pairs)

        observed = None
        if row.get("observed_positions") is not None:
            observed = {int(pos) for pos in row["observed_positions"]}
        elif row.get("label_mask") is not None:
            mask = row["label_mask"]
            if len(mask) != length:
                raise ValueError(f"label_mask length mismatch for {rna_id}")
            observed = {idx for idx, flag in enumerate(mask) if flag == "1"}

        by_model: dict[str, PanelStructure] = {}
        ordered_labels: list[str] = []
        for pred in row["predictions"]:
            label = pred["model"]
            if wanted_models is not None and label not in wanted_models:
                continue
            if label in by_model:
                raise ValueError(f"Duplicate model {label!r} for {rna_id}")
            pred_pairs = _extract_pairs(pred, length, path.parent, default_base)
            by_model[label] = PanelStructure(label=label, pairs=pred_pairs)
            ordered_labels.append(label)

        if models:
            missing = [m for m in models if m not in by_model]
            if missing:
                raise ValueError(f"Missing selected models for {rna_id}: {missing}")
            predictions = [by_model[m] for m in models]
        else:
            predictions = [by_model[m] for m in ordered_labels]

        if not predictions:
            raise ValueError(f"No predictions selected for {rna_id}")

        subtitle = row.get("subtitle") or row.get("condition") or ""
        comparisons.append(
            RNAComparison(
                rna_id=rna_id,
                sequence=sequence,
                subtitle=subtitle,
                reference=reference,
                predictions=predictions,
                observed=observed,
            )
        )

    if wanted_rnas is not None:
        missing_rnas = sorted(wanted_rnas - seen_ids)
        if missing_rnas:
            raise ValueError(f"Unknown RNA IDs: {missing_rnas}")
    return comparisons


def _load_panel_lookup(panel_path: Path | None) -> dict[str, dict]:
    if panel_path is None:
        return {}
    raw = json.loads(panel_path.read_text())
    records = raw["rnas"] if isinstance(raw, dict) and "rnas" in raw else raw
    if isinstance(records, dict):
        return {k: v for k, v in records.items()}
    return {row["id"]: row for row in records}


def load_scores_json(
    scores_path: Path,
    panel_path: Path | None = None,
    rna_ids: list[str] | None = None,
    models: list[str] | None = None,
) -> list[RNAComparison]:
    """Load RNA structures from a flat scores.json and optional panel JSON."""
    raw = json.loads(scores_path.read_text())
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else raw
    panel_lookup = _load_panel_lookup(panel_path)

    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    for row in rows:
        rna_id = row.get("target") or row.get("id") or row.get("rna_id")
        if not rna_id:
            raise ValueError("Row in scores JSON is missing target/id.")
        if rna_id not in grouped:
            grouped[rna_id] = []
            order.append(rna_id)
        grouped[rna_id].append(row)

    wanted_rnas = set(rna_ids) if rna_ids else None
    wanted_models = set(models) if models else None
    comparisons: list[RNAComparison] = []

    for rna_id in order:
        if wanted_rnas is not None and rna_id not in wanted_rnas:
            continue
        panel_row = panel_lookup.get(rna_id, {})
        group_rows = grouped[rna_id]
        seq = group_rows[0].get("sequence") or panel_row.get("sequence")
        if not seq:
            raise ValueError(
                f"Missing nucleotide sequence for {rna_id}; pass --panel-json with sequences."
            )
        sequence = R.validate_sequence(seq)
        length = len(sequence)

        ref_raw = group_rows[0].get("reference")
        if ref_raw is None:
            ref_raw = panel_row.get("pairs")
        if ref_raw is None:
            raise ValueError(f"Missing reference pairs for {rna_id}")
        ref_pairs = R.validate_pairs(ref_raw, length, 0)
        reference = PanelStructure(label="Published reference", pairs=ref_pairs)

        by_model: dict[str, PanelStructure] = {}
        ordered_labels: list[str] = []
        for row in group_rows:
            label = row["model"]
            if wanted_models is not None and label not in wanted_models:
                continue
            pred_raw = row.get("predicted")
            if pred_raw is None:
                pred_raw = row.get("predicted_pairs")
            if pred_raw is None:
                pred_raw = row.get("pairs")
            if pred_raw is None:
                raise ValueError(f"Missing predicted pairs for {rna_id} / {label}")
            pred_pairs = R.validate_pairs(pred_raw, length, 0)
            by_model[label] = PanelStructure(label=label, pairs=pred_pairs)
            ordered_labels.append(label)

        if models:
            missing = [m for m in models if m not in by_model]
            if missing:
                raise ValueError(f"Missing selected models for {rna_id}: {missing}")
            predictions = [by_model[m] for m in models]
        else:
            predictions = [by_model[m] for m in ordered_labels]

        if not predictions:
            continue

        comparisons.append(
            RNAComparison(
                rna_id=rna_id,
                sequence=sequence,
                subtitle=panel_row.get("subtitle", ""),
                reference=reference,
                predictions=predictions,
            )
        )

    if wanted_rnas is not None:
        missing_rnas = sorted(wanted_rnas - set(order))
        if missing_rnas:
            raise ValueError(f"Unknown RNA IDs: {missing_rnas}")
    return comparisons


def _create_page_axes(n_predictions: int):
    if n_predictions == 1:
        fig = plt.figure(figsize=(16, 10), facecolor="white")
        axes = [
            fig.add_axes([0.025, 0.145, 0.46, 0.68]),
            fig.add_axes([0.515, 0.145, 0.46, 0.68]),
        ]
        return fig, axes, 14

    if n_predictions in (2, 3):
        fig = plt.figure(figsize=(5.4 * (n_predictions + 1), 8.6), facecolor="white")
        grid = fig.add_gridspec(
            1,
            n_predictions + 1,
            left=0.025,
            right=0.975,
            bottom=0.14,
            top=0.80,
            wspace=0.10,
        )
        axes = [fig.add_subplot(grid[0, col]) for col in range(n_predictions + 1)]
        return fig, axes, 11

    cols = 2
    rows = math.ceil(n_predictions / cols)
    fig = plt.figure(figsize=(18, max(11.2, 4.8 * rows + 2.0)), facecolor="white")
    grid = fig.add_gridspec(
        rows,
        cols + 1,
        width_ratios=[1.15, 1.0, 1.0],
        left=0.025,
        right=0.975,
        bottom=0.11,
        top=0.83,
        wspace=0.12,
        hspace=0.28,
    )
    axes = [fig.add_subplot(grid[:, 0])]
    for idx in range(n_predictions):
        axes.append(fig.add_subplot(grid[idx // cols, 1 + (idx % cols)]))
    return fig, axes, 10.5


def render_page(
    comparison: RNAComparison,
    layout_cache: dict,
    min_separation: int,
    label_limit: int,
):
    """Build one side-by-side figure page for a single RNA."""
    fig, axes, title_size = _create_page_axes(len(comparison.predictions))
    header = comparison.rna_id.replace("_", " ")
    fig.text(0.035, 0.955, header, fontsize=20, weight="bold", color=INK)
    meta = f"{len(comparison.sequence):,} nt"
    if comparison.observed is not None and len(comparison.observed) != len(comparison.sequence):
        meta += f" | {len(comparison.observed):,} observed positions"
    if comparison.subtitle:
        meta += f" | {comparison.subtitle}"
    fig.text(0.035, 0.915, meta, fontsize=11.5, color=MUTED)

    ref_ax = axes[0]
    ref_stats = draw_panel(
        ref_ax,
        comparison.sequence,
        comparison.reference.pairs,
        comparison.reference.pairs,
        is_reference=True,
        label_limit=label_limit,
        layout_cache=layout_cache,
        min_separation=min_separation,
        observed=comparison.observed,
    )
    gold_pk_count = len(ref_stats["gold_pk"])
    ref_pair_count = len(comparison.reference.pairs)
    ref_ax.set_title(
        f"Published reference\n{ref_pair_count} pairs | {gold_pk_count} crossing pairs",
        fontsize=title_size,
        color=INK,
        pad=10,
    )

    for ax, pred in zip(axes[1:], comparison.predictions):
        stats = draw_panel(
            ax,
            comparison.sequence,
            pred.pairs,
            comparison.reference.pairs,
            is_reference=False,
            label_limit=label_limit,
            layout_cache=layout_cache,
            min_separation=min_separation,
            observed=comparison.observed,
        )
        ver_count = len(stats["verified_pk"])
        extra_count = len(stats["extra_pk"])
        if gold_pk_count > 0:
            pk_line = f"Verified PK {ver_count}/{gold_pk_count} ({extra_count} extra)"
        else:
            false_count = len(stats["pred_pk"])
            pk_line = f"Verified PK 0/0 ({false_count} false crossing pairs)"
        ax.set_title(
            f"{pred.label}\nStructure F1 {stats['structure_f1']:.4f} | {pk_line}",
            fontsize=title_size,
            color=INK,
            pad=10,
        )

    fig.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=2, ls="--", label="Reference crossing pair"),
            Line2D([0], [0], color=GREEN, lw=2, label="Verified crossing pair recovered"),
            Line2D([0], [0], color=ORANGE, lw=2, ls="--", label="Unverified / extra crossing pair"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.048),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.020,
        "Other base pairs are gray. Independent NAVIEW layouts retain all supplied pairs.",
        fontsize=9,
        color=MUTED,
    )
    return fig


def render_pdf(
    comparisons: list[RNAComparison],
    output: Path,
    min_separation: int = 4,
    label_limit: int = 100,
) -> Path:
    if not comparisons:
        raise ValueError("No RNA comparisons selected to render.")
    output = output.resolve()
    if output.suffix.lower() != ".pdf":
        raise ValueError("Output file must end with .pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".tmp.pdf")
    layout_cache: dict = {}
    try:
        with rc_context({"pdf.fonttype": 42, "text.usetex": False}), PdfPages(temporary) as pdf:
            pdf.infodict()["Title"] = "Side-by-side RNA structure comparisons"
            pdf.infodict()["Subject"] = "NAVIEW 2D structures with verified pseudoknot highlighting"
            for comp in comparisons:
                fig = render_page(comp, layout_cache, min_separation=min_separation, label_limit=label_limit)
                try:
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
                print(f"Rendered {comp.rna_id} ({len(comp.predictions)} predictions)", flush=True)
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Wrote {len(comparisons)} pages to {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="Comparison manifest JSON.")
    src.add_argument("--scores-json", type=Path, help="Row-based scores.json file.")
    parser.add_argument("--panel-json", type=Path, help="Panel JSON providing sequences for --scores-json.")
    parser.add_argument("--output", type=Path, required=True, help="Output PDF path.")
    parser.add_argument("--rna", nargs="+", help="Optional subset of RNA IDs.")
    parser.add_argument("--models", nargs="+", help="Optional subset and display order of model names.")
    parser.add_argument("--pk-only", action="store_true", help="Keep only RNAs with reference crossing pairs.")
    parser.add_argument("--max-rnas", type=int, help="Optional limit on number of pages rendered.")
    parser.add_argument("--label-limit", type=int, default=100, help="Show base letters when length <= limit.")
    parser.add_argument("--min-separation", type=int, default=4, help="Minimum separation for scoring pairs.")
    args = parser.parse_args()

    if args.min_separation < 1 or args.label_limit < 0:
        parser.error("--min-separation must be >= 1 and --label-limit must be >= 0.")

    if args.manifest:
        comparisons = load_manifest(args.manifest, rna_ids=args.rna, models=args.models)
    else:
        comparisons = load_scores_json(
            args.scores_json,
            panel_path=args.panel_json,
            rna_ids=args.rna,
            models=args.models,
        )

    if args.pk_only:
        comparisons = [
            c
            for c in comparisons
            if score_pairs(
                c.reference.pairs,
                c.reference.pairs,
                min_separation=args.min_separation,
                observed=c.observed,
            )["gold_pk"]
        ]
    if args.max_rnas is not None:
        comparisons = comparisons[: args.max_rnas]

    render_pdf(comparisons, args.output, min_separation=args.min_separation, label_limit=args.label_limit)


if __name__ == "__main__":
    main()
