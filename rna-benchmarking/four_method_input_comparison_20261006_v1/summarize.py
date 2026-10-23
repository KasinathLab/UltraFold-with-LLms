"""Build the requested side-by-side tables and verify complete saved predictions."""
import argparse
import collections
import csv
import html
import math
from pathlib import Path
import common as C

LABELS = {'sequence': 'Sequence only', 'rnet': 'Sequence + RNet', 'measured': 'Sequence + measured SHAPE'}


def collect():
    summaries, missing = [], []
    panels = {p: C.read(C.OUT / 'panels' / (p + '.json')) for p in C.INPUTS}
    for panel, modes in C.INPUTS.items():
        rows = panels[panel]
        tiers = [t for t in ['S', 'M', 'L', 'XL'] if any(C.tier(r['length']) == t for r in rows)]
        for mode in modes:
            for method in C.METHODS:
                records = []
                for row in rows:
                    path = C.result_path(panel, mode, method, row)
                    if not path.exists():
                        missing.append(dict(panel=panel, input=mode, method=method, rna_id=row['id']))
                        continue
                    result = C.read(path)
                    assert result['status'] == 'COMPLETE'
                    assert (result['panel'], result['input'], result['method'], result['rna_id']) == (panel, mode, method, row['id'])
                    assert result['sequence_sha256'] == row['sequence_sha256']
                    expected = C.score(result['predicted_pairs'], row)
                    assert result['metrics'] == expected
                    records.append(result)
                complete = len(records) == len(rows)
                summaries.append(dict(panel=panel, input=mode, method=method,
                                      status='COMPLETE' if complete else 'PENDING',
                                      evaluated=len(records), expected=len(rows),
                                      all=C.aggregate(records) if complete else None,
                                      tier_coverage={t: dict(evaluated=sum(r['tier'] == t for r in records),
                                                             expected=sum(C.tier(r['length']) == t for r in rows))
                                                     for t in tiers},
                                      tiers={t: C.aggregate([r for r in records if r['tier'] == t])
                                             if sum(r['tier'] == t for r in records) == sum(C.tier(r['length']) == t for r in rows)
                                             else None for t in tiers}))
    return panels, summaries, missing


def table(panel, rows, summaries, kind):
    tiers = [t for t in ['S', 'M', 'L', 'XL'] if any(C.tier(r['length']) == t for r in rows)]
    counts = collections.Counter(C.tier(r['length']) for r in rows)
    headers = ['Input', 'Model', f'All (n={len(rows)})'] + [f'{t} (n={counts[t]})' for t in tiers]
    cells = []
    for s in summaries:
        if s['panel'] != panel:
            continue
        values = [s['all']] + [s['tiers'][t] for t in tiers]
        coverage = [dict(evaluated=s['evaluated'], expected=s['expected'])] + [s['tier_coverage'][t] for t in tiers]
        cells.append([LABELS[s['input']], s['method']] +
                     [f"{x['macro_f1']:.4f}" if x else f"Pending {n['evaluated']}/{n['expected']}" for x, n in zip(values, coverage)])
    if kind == 'markdown':
        return '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(headers)) + '|\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in cells)
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(x) + '</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + html.escape(x) + '</td>' for x in row) + '</tr>' for row in cells) + '</tbody></table>'


def render(panels, summaries, missing):
    status = 'COMPLETE' if not missing else ('AWAITING SUPERFOLD INPUT-ENCODING CHOICE'
             if len(missing) == 16 and all(x['panel'] == 'dev' and x['method'] == 'SuperFold' for x in missing)
             else 'IN PROGRESS')
    text = f'''# Fixed-model comparison: dev1756 and Weeks22

Status: **{status}**. Structural macro-F1; higher is better. No training or checkpoint reselection.

## Validation: 1,756 RNAs

{table('dev', panels['dev'], summaries, 'markdown')}

## Weeks: all 22 RNAs

{table('weeks', panels['weeks'], summaries, 'markdown')}

## Reading these tables

- Length tiers: S ≤300 nt, M 301–600, L 601–1,000, XL >1,000. Empty tiers are omitted independently for each panel.
- Each RNA has equal weight in each macro-F1 average. Dev has no confirmed measured-SHAPE input condition.
- DGRNA uses the saved binary LoRA + physics ON checkpoint (03); RiNALMo uses the continuous LoRA + physics ON checkpoint (11). The same weights are used across every input condition. Sequence-only marks the whole SHAPE profile MISSING; the sequence-derived BPP input remains active.
- RNet means the official sequence-predicted 2A3/SHAPE channel. It is not experimentally measured or derived from a known structure. Dev reuses the locked RNet cache; Weeks profiles are computed from each complete original sequence, including the four long RNAs.
- All measured Weeks values are authentic published inputs. No fitting, normalization to the reference, or checkpoint selection is done on this panel. Previously verified learned-model scores are reused when checkpoint, input, and scoring identities agree.
- All four long Weeks RNAs use the same 1,000-nt/stride512 windows for the learned models, with whole-RNA binary ranks and covered-pair averaging. Entire original references, including pseudoknots, are scored. The short nested decoder cannot predict crossing pairs. For ecoli_23S, 13 reference pairs fall outside every neural window and remain in the scoring reference.
- SuperFold denotes this repository's Python3 implementation of SuperFold assembly with the RNAstructure engine, not the unmodified upstream Python2 executable. UltraFold uses the genuine EternaFold engine and PLUS_POTENTIALS parameters. Both retain native energy/assembly settings. Benchmark copies skip downstream plotting; UltraFold also fixes two execution failures: no-evidence constraints use native BPSEQ, and assembly recognizes the engine's existing unknown-base encoding. These fixes do not fabricate reactivity or fit parameters. Exact source versions are recorded per result.
- Native input preprocessing differs by method: RNAstructure applies its SHAPE pseudoenergy; EternaFold treats negative reactivities as missing. Raw profiles and exact commands are saved. The unused map-format error column is a placeholder, not an experimental uncertainty measurement.
- With user approval, SuperFold encodes unsupported ambiguity symbols as N (unknown) for eight dev RNAs in both input conditions. Original sequences and profiles are preserved; every changed position is recorded. No ambiguous position is assigned a specific A/C/G/U base.
- The datasets are internal dev and a previously inspected public transfer panel. The Weeks short panel includes one exact training match and four containment matches; neither panel is proven family/pretraining independent. The starting RiNALMo checkpoint already had structure fine-tuning. Scores describe these particular checkpoints and panels, not a controlled comparison of pretraining or architecture alone.
- Missing or failed runs are never scored as empty predictions or dropped to inflate an average. A cell has no reported average until all expected RNAs in that column are complete.

## Evidence

See `protocol.json`, `input_lock.json`, per-RNA `results/`, native input/log/CT files in `native/`, `comparison.tsv`, `verification.json`, and worker logs. Original training checkpoints and earlier evaluations are preserved.
'''
    (C.OUT / 'COMPARISON_REPORT.md').write_text(text)
    notes = text.split('## Reading these tables\n\n', 1)[1].split('\n## Evidence', 1)[0]
    sections = ''.join('<section><h2>' + title + '</h2>' + table(panel, panels[panel], summaries, 'html') + '</section>'
                       for panel, title in [('dev', 'Validation — 1,756 RNAs'), ('weeks', 'Weeks — 22 RNAs')])
    page = '''<!doctype html><html><head><meta charset="utf-8"><title>RNA model comparison</title><style>
body{font-family:system-ui,sans-serif;color:#18212b;background:#f5f7fa;margin:0;padding:28px}h1{font-size:24px}h2{font-size:19px}.tables{display:grid;grid-template-columns:1fr 1fr;gap:22px}section{background:white;border:1px solid #dce2e8;border-radius:10px;padding:18px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:10px 7px;border-bottom:1px solid #e2e7ed;text-align:right}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}thead{background:#eaf0f7}tbody tr:nth-child(4n+1){border-top:2px solid #7b8da0}.notes{margin-top:22px;background:white;padding:20px;border-radius:10px;white-space:pre-wrap;line-height:1.5;font-size:13px}.status{color:#40556b}@media(max-width:1000px){.tables{grid-template-columns:1fr}}@media print{body{padding:0;background:white}.tables{grid-template-columns:1fr 1fr}th,td{font-size:9px;padding:6px 3px}}
</style></head><body><h1>RNA secondary-structure comparison</h1><p class="status">''' + status + ' · Structural macro-F1 · Fixed checkpoints · No retraining</p><div class="tables">' + sections + '</div><div class="notes">' + html.escape(notes) + '</div></body></html>'
    (C.OUT / 'comparison.html').write_text(page)
    with (C.OUT / 'comparison.tsv').open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['panel', 'input', 'method', 'status', 'evaluated', 'expected', 'macro_f1', 'S_f1', 'M_f1', 'L_f1', 'XL_f1'])
        for s in summaries:
            writer.writerow([s[k] for k in ['panel', 'input', 'method', 'status', 'evaluated', 'expected']] +
                            [s['all']['macro_f1'] if s['all'] else ''] +
                            [s['tiers'].get(t, {}).get('macro_f1', '') if s['tiers'].get(t) else '' for t in ['S', 'M', 'L', 'XL']])
    C.save(C.OUT / 'summary.json', dict(status=status, conditions=summaries, missing=len(missing), utc=C.utc()))


def figure(panels, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, panel, title in zip(axes, ['dev', 'weeks'], ['Validation: 1,756 RNAs', 'Weeks: 22 RNAs']):
        ax.axis('off')
        tiers = [t for t in ['S', 'M', 'L', 'XL'] if any(C.tier(r['length']) == t for r in panels[panel])]
        counts = collections.Counter(C.tier(r['length']) for r in panels[panel])
        labels = ['Input', 'Model', 'All'] + [f'{t}\n(n={counts[t]})' for t in tiers]
        cells = []
        for s in summaries:
            if s['panel'] != panel:
                continue
            values = [s['all']] + [s['tiers'][t] for t in tiers]
            cells.append([{'sequence': 'Sequence', 'rnet': 'Seq + RNet', 'measured': 'Seq + measured'}[s['input']], s['method']] + [f"{v['macro_f1']:.4f}" if v else 'Pending' for v in values])
        tab = ax.table(cellText=cells, colLabels=labels, loc='upper center', cellLoc='center', bbox=[0, .15, 1, .76])
        tab.auto_set_font_size(False)
        tab.set_fontsize(10)
        for (row, col), cell in tab.get_celld().items():
            cell.set_edgecolor('#c8d2dd')
            if row == 0:
                cell.set_facecolor('#dce8f5')
                cell.set_text_props(weight='bold')
            else:
                cell.set_facecolor('#f1f5fa' if ((row - 1) // 4) % 2 == 0 else 'white')
        ax.set_title(title, fontsize=15, fontweight='bold', pad=18)
    suffix = ' — incomplete cells marked Pending' if any(s['status'] != 'COMPLETE' for s in summaries) else ''
    fig.suptitle('Fixed-model RNA comparison — structural macro-F1' + suffix, fontsize=17, y=.98)
    fig.text(.5, .08, 'S ≤300 nt · M 301–600 · L 601–1,000 · XL >1,000; empty tiers omitted. Same selected neural weights across input conditions.\nWeeks includes four long RNAs with common neural windows. Internal dev/public transfer diagnostics; no independent-test claim.', ha='center', fontsize=11)
    fig.tight_layout(rect=[0, .1, 1, .95])
    fig.savefig(C.OUT / 'side_by_side_tables.png', dpi=180, bbox_inches='tight')
    fig.savefig(C.OUT / 'side_by_side_tables.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--figure', action='store_true')
    args = parser.parse_args()
    panels, summaries, missing = collect()
    render(panels, summaries, missing)
    if args.figure:
        figure(panels, summaries)
    if args.verify:
        assert not missing, f'{len(missing)} model/RNA predictions still missing'
        C.verify_sources()
        encoded_predictions = 0
        encoded_rnas = set()
        for job in C.expected_jobs():
            panel, mode, method, row = job
            saved = C.read(C.result_path(*job))
            if method in C.MODELS:
                path = C.TRAIN / 'conditions' / C.MODELS[method] / 'best.pt'
                assert saved['checkpoint_sha256'] == C.read(C.OUT / 'input_lock.json')['files'][str(path)]
            else:
                assert C.sha(saved['ct_path']) == saved['ct_sha256']
                assert C.score(C.ct_pairs(saved['ct_path'], row), row) == saved['metrics']
                assert C.sha(saved['command'][2]) == saved['input_profile_sha256']
                encoded = saved.get('encoded_ambiguous_positions', [])
                if encoded:
                    assert method == 'SuperFold' and panel == 'dev'
                    assert C.read(C.OUT / 'protocol.json')['superfold_ambiguity_encoding'] == 'N_UNKNOWN_USER_APPROVED'
                    native_profile = Path(saved['command'][2])
                    original_profile = native_profile.with_name('original_input.map')
                    assert C.sha(original_profile) == saved['original_input_profile_sha256']
                    assert C.sha(original_profile) == C.sha(C.profile_path(panel, mode, row))
                    original_lines = [line.split() for line in original_profile.read_text().splitlines()]
                    native_lines = [line.split() for line in native_profile.read_text().splitlines()]
                    assert len(original_lines) == len(native_lines) == row['length']
                    expected_encoding = []
                    for position, (original, native) in enumerate(zip(original_lines, native_lines), 1):
                        assert len(original) == len(native) == 4
                        assert original[:3] == native[:3]
                        assert int(original[0]) == position and original[3] == row['sequence'][position - 1]
                        if original[3] not in 'ACGUN':
                            assert native[3] == 'N'
                            expected_encoding.append(dict(position1=position, original=original[3], native='N'))
                        else:
                            assert native[3] == original[3]
                    assert encoded == expected_encoding
                    encoded_predictions += 1
                    encoded_rnas.add(row['id'])
        if C.read(C.OUT / 'protocol.json').get('superfold_ambiguity_encoding') == 'N_UNKNOWN_USER_APPROVED':
            assert encoded_predictions == 16 and len(encoded_rnas) == 8
        missing_profile_rows = 0
        for row in panels['dev']:
            import numpy as np
            if not np.load(row['rnet_validity_path']).any():
                missing_profile_rows += 1
                for method in C.MODELS:
                    a = C.read(C.result_path('dev', 'sequence', method, row))
                    b = C.read(C.result_path('dev', 'rnet', method, row))
                    assert a['predicted_pairs'] == b['predicted_pairs'], 'MISSING profile bypass changed predictions'
        assert missing_profile_rows == 9
        figure(panels, summaries)
        C.save(C.OUT / 'verification.json', dict(status='PASS', conditions=len(summaries),
                                                model_rna_predictions=len(C.expected_jobs()),
                                                missing=0, failed_scored_as_empty=0,
                                                checkpoint_and_input_hashes_unchanged=True,
                                                native_ct_structures_reparsed=True,
                                                all_metrics_recomputed=True,
                                                ambiguous_missing_profile_bypass_verified=9,
                                                superfold_unknown_encoding_predictions_verified=encoded_predictions,
                                                superfold_original_ambiguous_rnas_preserved=len(encoded_rnas),
                                                dev_tiers=dict(collections.Counter(C.tier(r['length']) for r in panels['dev'])),
                                                weeks_tiers=dict(collections.Counter(C.tier(r['length']) for r in panels['weeks'])),
                                                utc=C.utc()))
    print('TABLES', 'COMPLETE' if not missing else 'PARTIAL', 'MISSING', len(missing), flush=True)


if __name__ == '__main__':
    main()
