"""Render saved RNA structures as vector PDF comparisons; never run a predictor."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import string
import sys

import numpy as np

METHODS = ('DGRNA', 'RiNALMo', 'SuperFold', 'UltraFold')
INPUT_LABELS = {'sequence': 'Sequence only', 'rnet': 'Sequence + predicted RNet',
                'measured': 'Sequence + measured SHAPE'}
COLORS = dict(reference='#334155', correct='#00856a', extra='#cf6500',
              missed='#386cb0', backbone='#b5bdc8')


@dataclass
class Structure:
    label: str
    pairs: tuple[tuple[int, int], ...]
    source: dict


@dataclass
class Comparison:
    rna_id: str
    sequence: str
    condition: str
    reference: Structure
    predictions: list[Structure]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def file_source(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path)}


def validate_sequence(sequence):
    if not isinstance(sequence, str) or not sequence:
        raise ValueError('A nonempty sequence is required.')
    if set(sequence.upper()) - set('ACGUTNRYKMSWBDHVX'):
        raise ValueError('Sequence contains unsupported symbols or whitespace.')
    return sequence  # Keep original symbols and positions, including T and ambiguities.


def validate_pairs(pairs, length, index_base=0):
    if type(index_base) is not int or index_base not in (0, 1):
        raise ValueError('pair_index_base must be 0 or 1.')
    if not isinstance(pairs, (list, tuple)):
        raise ValueError('Pairs must be a list of [left, right] integer positions.')
    answer, used = set(), set()
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(type(x) is not int for x in pair):
            raise ValueError(f'Invalid pair: {pair!r}')
        i, j = (x - index_base for x in pair)
        if not 0 <= i < j < length:
            raise ValueError(f'Pair {pair!r} is reversed, self-paired, or out of bounds.')
        if i in used or j in used:
            raise ValueError(f'Duplicate pair or more than one partner at {pair!r}.')
        used.update((i, j))
        answer.add((i, j))
    return tuple(sorted(answer))


def parse_dot_bracket(text, length):
    """Read (), [], {}, <>, and A/a through Z/z without discarding pseudoknots."""
    if not isinstance(text, str) or len(text) != length:
        raise ValueError('Dot-bracket length must equal sequence length.')
    opening = '([{<' + string.ascii_uppercase
    closing = ')]}>' + string.ascii_lowercase
    matching = dict(zip(closing, opening))
    stacks = {char: [] for char in opening}
    pairs = []
    for position, char in enumerate(text):
        if char in stacks:
            stacks[char].append(position)
        elif char in matching:
            stack = stacks[matching[char]]
            if not stack:
                raise ValueError(f'Unmatched {char!r} at nucleotide {position + 1}.')
            pairs.append([stack.pop(), position])
        elif char != '.':
            raise ValueError(f'Unsupported dot-bracket character {char!r}.')
    if any(stacks.values()):
        raise ValueError('Unmatched opening bracket in structure.')
    return validate_pairs(pairs, length)


def parse_ct(path, sequence):
    lines = Path(path).read_text().splitlines()
    n = len(sequence)
    if not lines or int(lines[0].split()[0]) != n or len(lines) != n + 1:
        raise ValueError('CT must contain exactly one structure with the sequence length.')
    partners = []
    for position, line in enumerate(lines[1:], 1):
        fields = line.split()
        if len(fields) < 6 or int(fields[0]) != position or int(fields[5]) != position:
            raise ValueError(f'Invalid CT numbering at nucleotide {position}.')
        if (int(fields[2]), int(fields[3])) != (position - 1, position + 1 if position < n else 0):
            raise ValueError(f'Invalid CT backbone at nucleotide {position}.')
        original = sequence[position - 1].upper().replace('T', 'U')
        native = fields[1].upper().replace('T', 'U')
        if native != original and not (original not in 'ACGU' and native in 'NX'):
            raise ValueError(f'CT sequence mismatch at nucleotide {position}.')
        partner = int(fields[4])
        if not 0 <= partner <= n or partner == position:
            raise ValueError(f'Invalid CT partner at nucleotide {position}.')
        partners.append(partner)
    for position, partner in enumerate(partners, 1):
        if partner and partners[partner - 1] != position:
            raise ValueError(f'Nonreciprocal CT pair at nucleotide {position}.')
    return validate_pairs([[i - 1, j - 1] for i, j in enumerate(partners, 1) if j > i], n)


def structure_from_spec(spec, sequence, label, base_dir, index_base):
    formats = [name for name in ('pairs', 'dot_bracket', 'ct_path') if name in spec]
    if len(formats) != 1:
        raise ValueError('Each structure needs exactly one of pairs, dot_bracket, ct_path.')
    source = {'format': formats[0]}
    if formats[0] == 'pairs':
        base = spec.get('pair_index_base', index_base)
        pairs = validate_pairs(spec['pairs'], len(sequence), base)
        source['original_pair_index_base'] = base
    elif formats[0] == 'dot_bracket':
        pairs = parse_dot_bracket(spec['dot_bracket'], len(sequence))
    else:
        path = base_dir / spec['ct_path']
        pairs = parse_ct(path, sequence)
        source.update(file_source(path))
    return Structure(label, pairs, source)


def metrics(predicted, reference, min_separation=4):
    predicted = {(i, j) for i, j in predicted if j - i >= min_separation}
    reference = {(i, j) for i, j in reference if j - i >= min_separation}
    tp, fp, fn = len(predicted & reference), len(predicted - reference), len(reference - predicted)
    return dict(tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else float(not reference),
                recall=tp / (tp + fn) if tp + fn else 1.,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.)


def load_run(run_dir, panel, conditions, models, rna_ids):
    run_dir = Path(run_dir).resolve()
    reference_path = run_dir / 'panels' / f'{panel}.json'
    rows = read_json(reference_path)
    reference_source = file_source(reference_path)
    ids = [row['id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate RNA IDs in reference panel.')
    if rna_ids and set(rna_ids) - set(ids):
        raise ValueError(f'Unknown RNA IDs: {sorted(set(rna_ids) - set(ids))}')
    output = []
    for condition in conditions:
        for row in rows:
            if rna_ids and row['id'] not in rna_ids:
                continue
            sequence = validate_sequence(row['sequence'])
            sequence_hash = hashlib.sha256(sequence.encode()).hexdigest()
            if row['length'] != len(sequence) or row['sequence_sha256'] != sequence_hash:
                raise ValueError(f'Reference sequence identity mismatch: {row["id"]}')
            reference = Structure('Published reference', validate_pairs(row['pairs'], len(sequence)),
                                  reference_source)
            predictions = []
            key = hashlib.sha256(row['id'].encode()).hexdigest()[:16]
            for model in models:
                path = run_dir / 'results' / panel / condition / model / f'{key}.json'
                saved = read_json(path)  # A missing result is an error, never a reference substitute.
                if (saved['status'], saved['panel'], saved['input'], saved['method'], saved['rna_id']) != (
                        'COMPLETE', panel, condition, model, row['id']):
                    raise ValueError(f'Result identity/status mismatch: {path}')
                if saved['length'] != len(sequence) or saved['sequence_sha256'] != sequence_hash:
                    raise ValueError(f'Result sequence mismatch: {path}')
                pairs = validate_pairs(saved['predicted_pairs'], len(sequence))
                computed = metrics(pairs, reference.pairs)
                if saved['metrics'] != computed:
                    raise ValueError(f'Saved metrics disagree with exact pairs: {path}')
                source = file_source(path)
                source['checkpoint_sha256'] = saved.get('checkpoint_sha256')
                predictions.append(Structure(model, pairs, source))
            output.append(Comparison(row['id'], sequence, condition, reference, predictions))
    return output


def load_manifest(path, conditions=None, models=None, rna_ids=None):
    """Load a portable manifest; all numeric pair lists explicitly use the declared base."""
    path = Path(path).resolve()
    manifest = read_json(path)
    manifest_source = file_source(path)
    index_base = manifest.get('pair_index_base', 0)
    if type(index_base) is not int or index_base not in (0, 1):
        raise ValueError('pair_index_base must be 0 or 1.')
    output, found_ids = [], set()
    for row in manifest['rnas']:
        rna_id = row['id']
        if not isinstance(rna_id, str) or not rna_id or rna_id in found_ids:
            raise ValueError('Each manifest RNA requires a unique nonempty string ID.')
        found_ids.add(rna_id)
        if rna_ids and rna_id not in rna_ids:
            continue
        sequence = validate_sequence(row['sequence'])
        reference = structure_from_spec(row['reference'], sequence, 'Published reference', path.parent, index_base)
        reference.source['manifest'] = manifest_source
        groups = {}
        for spec in row['predictions']:
            condition, model = spec['input'], spec['model']
            if not isinstance(condition, str) or not condition or not isinstance(model, str) or not model:
                raise ValueError('Prediction input and model must be nonempty strings.')
            if model == reference.label:
                raise ValueError('Prediction model label cannot equal the reference label.')
            if (conditions and condition not in conditions) or (models and model not in models):
                continue
            group = groups.setdefault(condition, {})
            if model in group:
                raise ValueError(f'Duplicate prediction for {rna_id}/{condition}/{model}.')
            group[model] = structure_from_spec(spec, sequence, model, path.parent, index_base)
            group[model].source['manifest'] = manifest_source
        for condition in conditions or groups:
            if condition not in groups or (models and set(models) - set(groups[condition])):
                raise ValueError(f'Missing selected prediction for {rna_id}/{condition}.')
            predictions = [groups[condition][model] for model in (models or groups[condition])]
            output.append(Comparison(rna_id, sequence, condition, reference, predictions))
        if not groups:
            raise ValueError(f'No selected predictions for {rna_id}.')
    if rna_ids and set(rna_ids) - found_ids:
        raise ValueError(f'Unknown RNA IDs: {sorted(set(rna_ids) - found_ids)}')
    return output


def nested_scaffold(pairs, length):
    """Maximum-size nested subset for layout only, using this structure's own pairs."""
    partners = np.full(length, -1, dtype=np.int32)
    for i, j in pairs:
        partners[i] = j
    # Each nucleotide has at most one partner, so interval DP has only two choices.
    best = np.zeros((length + 1, length + 1), dtype=np.int32)
    for i in range(length - 1, -1, -1):
        best[i, i:length] = best[i + 1, i:length]
        k = int(partners[i])
        if k > i:
            inside = int(best[i + 1, k - 1]) if k > i + 1 else 0
            best[i, k:length] = np.maximum(best[i, k:length], 1 + inside + best[k + 1, k:length])
    selected, intervals = [], [(0, length - 1)]
    while intervals:
        i, j = intervals.pop()
        if i >= j:
            continue
        if best[i, j] == best[i + 1, j]:
            intervals.append((i + 1, j))
        else:
            k = int(partners[i])
            if not i < k <= j:
                raise ValueError('Invalid nested-layout traceback.')
            selected.append((i, k))
            intervals.extend([(i + 1, k - 1), (k + 1, j)])
    return tuple(sorted(selected))


def layout(pairs, length, algorithm='naview'):
    scaffold = nested_scaffold(pairs, length) if algorithm == 'naview' else ()
    if algorithm == 'circle' or not scaffold or length < 3:
        theta = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi, length, endpoint=False)
        coords = np.column_stack((np.cos(theta), np.sin(theta)))
        return coords, scaffold, 'circle' if algorithm == 'circle' else 'circle_unpaired'
    import RNA
    text = ['.'] * length
    for i, j in scaffold:
        text[i], text[j] = '(', ')'
    native = RNA.naview_xy_coordinates(''.join(text))
    # ViennaRNA coordinates are zero-based; the final element is a sentinel.
    coords = np.array([(native[i].X, native[i].Y) for i in range(length)], dtype=float)
    if not np.isfinite(coords).all() or np.ptp(coords, axis=0).max() <= 0:
        raise ValueError('The structure layout returned invalid coordinates.')
    return coords, scaffold, 'naview'


def draw_structure(ax, sequence, pairs, reference, coords, scaffold, label_limit):
    from matplotlib.collections import LineCollection
    n = len(sequence)
    points = np.asarray(coords)
    ax.add_collection(LineCollection(np.stack((points[:-1], points[1:]), axis=1),
                                    colors=COLORS['backbone'], linewidths=.65, zorder=1))
    scaffold_set = set(scaffold)
    gold = set(reference) if reference is not None else None
    for dotted in (False, True):
        for category in ('reference',) if gold is None else ('correct', 'extra'):
            selected = [(i, j) for i, j in pairs
                        if (bool(scaffold_set) and (i, j) not in scaffold_set) == dotted
                        and (gold is None or ((i, j) in gold) == (category == 'correct'))]
            if selected:
                segments = np.array([[points[i], points[j]] for i, j in selected])
                ax.add_collection(LineCollection(segments, colors=COLORS[category], linewidths=.85,
                                                linestyles='dotted' if dotted else 'solid', zorder=2))
    ax.scatter(points[:, 0], points[:, 1], s=3 if n > label_limit else 13,
               color='#f5f7fa', edgecolor='#687787', linewidths=.3, zorder=3)
    if n <= label_limit:
        for i, base in enumerate(sequence):
            ax.text(*points[i], base, ha='center', va='center', fontsize=5, zorder=4)
    # Numbers grow sparser with length; the sequence has the same index system in all panels.
    step = 10 if n <= 160 else 50 if n <= 600 else 200
    center = points.mean(axis=0)
    span = max(float(np.ptp(points, axis=0).max()), 1.)
    for i in sorted({0, n - 1} | set(range(step - 1, n, step))):
        direction = points[i] - center
        norm = np.linalg.norm(direction)
        offset = direction / norm * span * .025 if norm else np.array([span * .025, 0.])
        ax.text(*(points[i] + offset), str(i + 1), fontsize=5, color='#576578', ha='center', va='center')
    ax.update_datalim(points)
    ax.autoscale_view()
    ax.margins(.12)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')


def draw_error_strip(ax, prediction, reference, length):
    """Aligned position arcs include every pair; missed reference pairs are below the strand."""
    from matplotlib.collections import LineCollection
    prediction, reference = set(prediction), set(reference)
    theta = np.linspace(0, math.pi, 25)
    for pairs, category, sign in [(prediction & reference, 'correct', 1),
                                  (prediction - reference, 'extra', 1),
                                  (reference - prediction, 'missed', -1)]:
        lines = []
        for i, j in sorted(pairs):
            center, radius = (i + j + 2) / 2, (j - i) / 2
            # Elliptical arcs keep the strip compact; horizontal positions remain exact.
            lines.append(np.column_stack((center + radius * np.cos(theta),
                                          sign * radius / max(length, 1) * np.sin(theta))))
        if lines:
            ax.add_collection(LineCollection(lines, colors=COLORS[category], linewidths=.4, alpha=.8))
    ax.axhline(0, color=COLORS['backbone'], linewidth=.5)
    ax.set_xlim(.5, length + .5)
    ax.set_ylim(-.52, .52)
    ax.set_yticks([])
    if length > 300:
        target = length / 5
        magnitude = 10 ** math.floor(math.log10(target))
        tick_step = int(next(factor * magnitude for factor in (1, 2, 5, 10) if factor * magnitude >= target))
    else:
        tick_step = 50
    ticks = sorted({1, length} | set(range(tick_step, length, tick_step)))
    # Avoid crowded endpoint labels when the last regular tick is near the end.
    if len(ticks) > 2 and length - ticks[-2] < tick_step * .3:
        ticks.pop(-2)
    ax.set_xticks(ticks)
    ax.tick_params(axis='x', labelsize=5, length=2, pad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_page(comparison, structures, layouts, min_separation, label_limit, detail=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f'{comparison.rna_id.replace("_", " ")} · {len(comparison.sequence):,} nt',
                 x=.04, y=.975, ha='left', fontsize=17, fontweight='bold')
    fig.text(.04, .935, INPUT_LABELS.get(comparison.condition, comparison.condition), fontsize=12)
    if detail:
        grid = fig.add_gridspec(1, 1, left=.04, right=.96, bottom=.13, top=.89)
        cells = [grid[0, 0]]
    else:
        count = len(structures) - 1
        columns = min(2, count)
        rows = math.ceil(count / columns)
        grid = fig.add_gridspec(rows, columns + 1, left=.03, right=.97, bottom=.14, top=.87,
                               wspace=.18, hspace=.27)
        cells = [grid[:, 0]] + [grid[i // columns, 1 + i % columns] for i in range(count)]
    for structure, cell in zip(structures, cells):
        is_reference = structure is comparison.reference
        subgrid = cell.subgridspec(2, 1, height_ratios=[6, 1], hspace=.03)
        ax = fig.add_subplot(subgrid[0, 0])
        coords, scaffold, engine = layouts[structure.label]
        excluded = len(structure.pairs) - len(scaffold) if engine == 'naview' else 0
        if is_reference:
            title = f'Published reference\n{len(structure.pairs)} pairs'
        else:
            score = metrics(structure.pairs, comparison.reference.pairs, min_separation)
            title = (f'{structure.label}\nF1 {score["f1"]:.4f} · P {score["precision"]:.4f} · R {score["recall"]:.4f}'
                     f'\nTP {score["tp"]} · extra {score["fp"]} · missed {score["fn"]}')
        if excluded:
            title += f'\n{excluded} pairs outside layout scaffold (dotted)'
        ax.set_title(title, fontsize=10, pad=8)
        draw_structure(ax, comparison.sequence, structure.pairs,
                       None if is_reference else comparison.reference.pairs,
                       coords, scaffold, label_limit)
        if not is_reference:
            strip = fig.add_subplot(subgrid[1, 0])
            draw_error_strip(strip, structure.pairs, comparison.reference.pairs, len(comparison.sequence))
    legend = [Line2D([0], [0], color=COLORS[key], lw=2, label=label)
              for key, label in [('reference', 'Reference pair'), ('correct', 'Correct predicted pair'),
                                 ('extra', 'Extra predicted pair'), ('missed', 'Missed pair (lower arc strip)')]]
    fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .065), ncol=4, frameon=False, fontsize=9)
    fig.text(.04, .045, 'Each fold has its own layout. All supplied pairs are drawn; a nested subset sets NAVIEW positions only. '
             'Arc strips share nucleotide numbering.', fontsize=8)
    fig.text(.04, .025, f'Metrics use exact pairs with separation ≥{min_separation} nt. '
             'Dotted connections retain pairs outside the nested layout scaffold. '
             'These are redrawings of supplied structures, not original paper images.', fontsize=8)
    return fig


def render(comparisons, output, svg_dir, algorithm, min_separation, label_limit, detail_pages, overwrite):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import rc_context
    if not comparisons:
        raise ValueError('No RNA comparisons selected.')
    output = Path(output).resolve()
    if output.suffix.lower() != '.pdf':
        raise ValueError('Output must end in .pdf.')
    audit_path = output.with_suffix('.manifest.json')
    scores_path = output.with_suffix('.scores.tsv')
    source_paths = set()
    for comparison in comparisons:
        for structure in [comparison.reference] + comparison.predictions:
            for source in [structure.source, structure.source.get('manifest', {})]:
                if source.get('path'):
                    source_paths.add(Path(source['path']).resolve())
    if source_paths & {output, audit_path, scores_path}:
        raise ValueError('An output path would overwrite a source file.')
    if not overwrite and any(path.exists() for path in (output, audit_path, scores_path)):
        raise ValueError('Output exists; choose another path or pass --overwrite.')
    output.parent.mkdir(parents=True, exist_ok=True)
    svg_dir = Path(svg_dir).resolve() if svg_dir else None
    if svg_dir:
        svg_dir.mkdir(parents=True, exist_ok=True)
    audit = dict(schema_version=1, renderer=file_source(__file__), created_utc=datetime.now(timezone.utc).isoformat(),
                 evaluation_only=True, pair_index_base=0, nucleotide_labels_index_base=1,
                 min_separation=min_separation, layout=algorithm, matplotlib_version=matplotlib.__version__,
                 pages=[], comparisons=[])
    if algorithm == 'naview':
        import RNA
        audit['viennarna_version'] = RNA.__version__
    # No reference coordinates enter any prediction's layout.
    cache = {}
    score_lines = ['rna_id\tlength\tinput\tmodel\tf1\tprecision\trecall\ttp\tfp\tfn']
    temporary = output.with_name(output.stem + '.tmp.pdf')
    try:
        with rc_context({'pdf.fonttype': 42, 'svg.fonttype': 'none', 'text.usetex': False}), PdfPages(temporary) as pdf:
            pdf.infodict()['Title'] = 'RNA reference and predicted secondary structures'
            pdf.infodict()['Subject'] = 'Exact saved pairs; layouts preserve pseudoknots; no inference or training'
            for comparison in comparisons:
                structures = [comparison.reference] + comparison.predictions
                layouts = {}
                entry = dict(rna_id=comparison.rna_id, sequence=comparison.sequence, input=comparison.condition,
                             sequence_sha256=hashlib.sha256(comparison.sequence.encode()).hexdigest(), structures=[])
                for structure in structures:
                    key = (len(comparison.sequence), structure.pairs, algorithm)
                    if key not in cache:
                        cache[key] = layout(structure.pairs, len(comparison.sequence), algorithm)
                    coords, scaffold, engine = layouts[structure.label] = cache[key]
                    record = dict(label=structure.label, pairs=structure.pairs, pair_count=len(structure.pairs),
                                  source=structure.source, layout_engine=engine, layout_scaffold_pairs=scaffold)
                    if structure is not comparison.reference:
                        score = metrics(structure.pairs, comparison.reference.pairs, min_separation)
                        record['metrics'] = score
                        score_lines.append('\t'.join(map(str, [comparison.rna_id, len(comparison.sequence),
                                           comparison.condition, structure.label] + [score[k] for k in
                                           ['f1', 'precision', 'recall', 'tp', 'fp', 'fn']])))
                    entry['structures'].append(record)
                audit['comparisons'].append(entry)
                pages = [(structures, False)]
                if detail_pages:
                    pages += [([structure], True) for structure in structures]
                for selected, detail in pages:
                    number = len(audit['pages']) + 1
                    page = dict(page=number, rna_id=comparison.rna_id, input=comparison.condition,
                                type='detail' if detail else 'comparison', structures=[s.label for s in selected])
                    fig = draw_page(comparison, selected, layouts, min_separation, label_limit, detail)
                    try:
                        pdf.savefig(fig)
                        if svg_dir:
                            safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', comparison.rna_id + '_' + comparison.condition)
                            svg = svg_dir / f'{number:03d}_{safe}_{page["type"]}.svg'
                            if svg.exists() and not overwrite:
                                raise ValueError(f'SVG exists: {svg}')
                            fig.savefig(svg, format='svg')
                            page['svg'] = file_source(svg)
                    finally:
                        plt.close(fig)
                    audit['pages'].append(page)
                print(f'Rendered {comparison.rna_id} / {comparison.condition}', flush=True)
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    audit['pdf'] = file_source(output)
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    scores_path.write_text('\n'.join(score_lines) + '\n')
    print(f'Wrote {len(audit["pages"])} pages: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run-dir', type=Path, help='Existing four-method comparison run directory.')
    source.add_argument('--manifest', type=Path, help='Portable JSON manifest; see STRUCTURE_RENDERER.md.')
    parser.add_argument('--panel', default='weeks', choices=['weeks', 'dev'])
    parser.add_argument('--inputs', nargs='+', help='Selected conditions, e.g. measured, sequence, rnet.')
    parser.add_argument('--models', nargs='+', help='Models in display order; run-dir defaults to all four.')
    parser.add_argument('--rna', nargs='+', help='Exact RNA IDs; defaults to all selected records.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--svg-dir', type=Path, help='Also write one vector SVG per page.')
    parser.add_argument('--layout', choices=['naview', 'circle'], default='naview')
    parser.add_argument('--min-separation', type=int, default=4, help='Metric filter only; no pairs removed from drawings.')
    parser.add_argument('--base-label-limit', type=int, default=160, help='Show letters only at/below this RNA length.')
    parser.add_argument('--detail-pages', action='store_true', help='Add a full-page view of every structure.')
    parser.add_argument('--overwrite', action='store_true', help='Replace previously rendered outputs.')
    args = parser.parse_args()
    if args.min_separation < 1 or args.base_label_limit < 0:
        parser.error('Minimum separation must be positive; label limit must be nonnegative.')
    for values in [args.inputs, args.models, args.rna]:
        if values and len(values) != len(set(values)):
            parser.error('Selections cannot contain duplicates.')
    try:
        if args.run_dir:
            if not args.inputs:
                parser.error('--run-dir requires --inputs; no input condition is selected implicitly.')
            models = args.models or list(METHODS)
            if set(models) - set(METHODS):
                parser.error('Unknown run-dir model.')
            if args.min_separation != 4:
                parser.error('Saved run scores require --min-separation 4; use a portable manifest to change scoring.')
            comparisons = load_run(args.run_dir, args.panel, args.inputs, models, args.rna)
        else:
            comparisons = load_manifest(args.manifest, args.inputs, args.models, args.rna)
        render(comparisons, args.output, args.svg_dir, args.layout, args.min_separation,
               args.base_label_limit, args.detail_pages, args.overwrite)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
