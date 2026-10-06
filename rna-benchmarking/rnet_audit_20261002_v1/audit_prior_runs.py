"""Audit historical matched runs without modifying their inputs or outputs."""
import ast
import collections as co
import csv
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
D = ROOT / 'professor unified dgrna rinalmo/dgrna'
R = ROOT / 'rinalmo professor 6way repair'
P14 = ROOT / 'prompt fourteen/run_20260827_071151/full_run'

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''):
            h.update(part)
    return h.hexdigest()

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))

def save(name, obj):
    p = OUT / name
    if p.exists():
        raise RuntimeError(f'Preserving existing audit artifact: {p}')
    p.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def ids(p):
    return p.read_text().splitlines()

data_path = ROOT / 'dataset_35374_plus_22_WITH_SHAPE.json'
data = json.loads(data_path.read_text())
indexed = {r['id']: r for r in data}
train_path, dev_path = R / 'RINALMO_MATCHED_TRAIN_IDS.txt', R / 'RINALMO_MATCHED_DEV_IDS.txt'
train, dev = ids(train_path), ids(dev_path)
train_set, dev_set = set(train), set(dev)
matched = train + dev
checks = {}
checks['dataset'] = {
    'path': str(data_path), 'sha256': sha(data_path),
    'matches_historical_sha256': sha(data_path) == '3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899',
    'records': len(data), 'unique_ids': len(indexed),
    'split_description': json.loads((P14 / 'split_manifest.json').read_text()),
}
checks['splits'] = {
    'train_count': len(train), 'dev_count': len(dev),
    'train_duplicate_ids': len(train) - len(train_set),
    'dev_duplicate_ids': len(dev) - len(dev_set),
    'id_overlap': sorted(train_set & dev_set),
    'missing_from_dataset': sorted(set(matched) - indexed.keys()),
    'train_sha256': sha(train_path), 'dev_sha256': sha(dev_path),
    'train_hash_matches': sha(train_path) == 'f05a5500562631526525128dd2a561b532ce15f19f91e396b6ebea030ec60c6a',
    'dev_hash_matches': sha(dev_path) == 'ce35fde12a00849ace40c2e446754288dd96f94ec617646ac434d40bc2458024',
    'max_length': max(len(indexed[r]['sequence']) for r in matched),
    'exact_sequence_overlap': sorted({indexed[r]['sequence'] for r in train} & {indexed[r]['sequence'] for r in dev}),
    'normalized_sequence_overlap': sorted({indexed[r]['sequence'].upper().replace('T', 'U') for r in train} & {indexed[r]['sequence'].upper().replace('T', 'U') for r in dev}),
    'family_clan_disjointness': 'NOT_ESTABLISHED: family field is dataset source/length category, not biological family',
}
integrity = co.Counter()
bad_records, ambiguous = [], []
for rid in matched:
    row = indexed[rid]
    seq, pairs, db = row['sequence'], row['pairs'], row['secondary_structure']
    problems = []
    L = len(seq)
    if len(db) != L:
        problems.append('structure_length_mismatch')
    if len(row['reactivity']) != L:
        problems.append('reactivity_length_mismatch')
    if len(pairs) != len(set(map(tuple, pairs))):
        problems.append('duplicate_gold_pairs')
    partners = co.Counter()
    for i, j in pairs:
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i < j < L):
            problems.append('invalid_pair_coordinates')
        partners[i] += 1
        partners[j] += 1
    if any(n > 1 for n in partners.values()):
        problems.append('multiple_gold_partners')
    stacks = {c: [] for c in '([{<'}
    closing = dict(zip(')]}>', '([{<'))
    parsed = set()
    for pos, c in enumerate(db):
        if c in stacks:
            stacks[c].append(pos)
        elif c in closing:
            stack = stacks[closing[c]]
            if stack:
                parsed.add((stack.pop(), pos))
            else:
                problems.append('unbalanced_structure')
        elif c != '.':
            problems.append('unsupported_structure_symbol')
    if any(stacks.values()):
        problems.append('unbalanced_structure')
    if parsed != set(map(tuple, pairs)):
        problems.append('structure_pair_disagreement')
    for issue in set(problems):
        integrity[issue] += 1
    if problems:
        bad_records.append({'rna_id': rid, 'issues': sorted(set(problems))})
    bases = sorted(set(seq) - set('ACGU'))
    if bases:
        ambiguous.append({'rna_id': rid, 'split': 'train' if rid in train_set else 'dev', 'length': L, 'symbols': ''.join(bases)})
checks['record_integrity'] = {'matched_count': len(matched), 'issue_counts': dict(integrity), 'bad_records': bad_records,
    'ambiguous_sequence_counts': dict(co.Counter(r['split'] for r in ambiguous)),
    'ambiguous_symbols': sorted(set(''.join(r['symbols'] for r in ambiguous))),
    'zero_pair_counts': {split: sum(not indexed[r]['pairs'] for r in selection) for split, selection in [('train', train), ('dev', dev)]}}
save('ambiguous_sequences.json', ambiguous)
orders = []
for epoch in (1, 2, 3):
    p = P14 / f'epoch_orders/epoch_{epoch}.tsv'
    rr = [r for r in rows(p) if r['rna_id'] in train_set]
    observed = [r['rna_id'] for r in rr]
    orders.append({'epoch': epoch, 'source_sha256': sha(p), 'count': len(rr),
        'duplicates': len(observed) - len(set(observed)),
        'missing_train_ids': len(train_set - set(observed)), 'dev_ids_present': len(dev_set & set(observed)),
        'length_mismatches': sum(int(r['sequence_length']) != len(indexed[r['rna_id']]['sequence']) for r in rr)})
checks['epoch_orders'] = orders

result_files = [(f'D{i}', ROOT / 'professor unified dgrna rinalmo/dgrna_evidence_repair/DGRNA_DEV_PER_RNA_REEVAL.tsv', 'condition') for i in range(1, 7)]
result_files += [(f'C{i}', R / f'RINALMO_C{i}_DEV_SCORES.tsv', None) for i in range(1, 7)]
result_files += [(name, ROOT / 'superfold_ultrafold_matched_eval_20260929_140500' / f'{name.lower()}_per_rna.tsv', None) for name in ('SuperFold', 'UltraFold')]
summaries = []
for cid, p, key in result_files:
    rr = [r for r in rows(p) if key is None or r[key] == cid]
    observed = [r['rna_id'] for r in rr]
    gold_mismatch, length_mismatch, stored_metric_error, impossible = [], [], [], []
    scores = []
    for r in rr:
        rid = r['rna_id']
        tp, fp, fn = (int(r[k]) for k in ('tp', 'fp', 'fn'))
        gold = sum(j - i >= 4 for i, j in indexed[rid]['pairs'])
        if tp + fn != gold:
            gold_mismatch.append(rid)
        if int(r['length']) != len(indexed[rid]['sequence']):
            length_mismatch.append(rid)
        denom = 2 * tp + fp + fn
        f1 = 2 * tp / denom if denom else 1.0
        if abs(f1 - float(r['f1'])) > 1e-6:
            stored_metric_error.append(rid)
        scores.append(f1)
        if tp + fp > int(r['length']) // 2:
            impossible.append(rid)
    summaries.append({'condition': cid, 'file': str(p), 'sha256': sha(p), 'records': len(rr),
        'duplicate_ids': len(observed) - len(set(observed)), 'missing_dev_ids': len(dev_set - set(observed)),
        'unexpected_ids': len(set(observed) - dev_set), 'length_mismatch_count': len(length_mismatch),
        'gold_count_mismatch_count': len(gold_mismatch), 'gold_count_mismatch_examples': gold_mismatch[:5],
        'stored_f1_mismatch_count': len(stored_metric_error), 'recomputed_macro_f1': sum(scores) / len(scores),
        'predicted_pairs_exceed_one_partner_per_base_maximum': len(impossible), 'impossible_examples': impossible[:5]})
checks['historical_results'] = summaries

manifest = rows(D / 'DGRNA_FULL_BPP_MANIFEST.tsv')
source_bpp = {r['rna_id']: r for r in rows(P14 / 'bpp_manifest.tsv')}
bpp_bad, sequence_bad = [], []
for r in manifest:
    rid = r['rna_id']
    if sha(Path(r['bpp_path'])) != r['bpp_sha256']:
        bpp_bad.append(rid)
    s = source_bpp[rid]
    if hashlib.sha256(indexed[rid]['sequence'].encode()).hexdigest() != s['sequence_sha256']:
        sequence_bad.append(rid)
checks['bpp'] = {'rows': len(manifest), 'manifest_sha256': sha(D / 'DGRNA_FULL_BPP_MANIFEST.tsv'),
    'rinalmo_manifest_identical': (D / 'DGRNA_FULL_BPP_MANIFEST.tsv').read_bytes() == (R / 'RINALMO_FULL_BPP_MANIFEST.tsv').read_bytes(),
    'matrix_hash_mismatches': bpp_bad, 'sequence_hash_mismatches': sequence_bad,
    'membership_equals_matched': {r['rna_id'] for r in manifest} == set(matched),
    'engine_counts': dict(co.Counter(source_bpp[r['rna_id']]['engine'] for r in manifest))}

runtime = {}
for label, p in [('DGRNA', D / 'DGRNA_ALL_EPOCH_RESULTS.tsv'), ('RiNALMo', R / 'RINALMO_ALL_EPOCH_RESULTS.tsv')]:
    grouped = co.defaultdict(float)
    for r in rows(p):
        grouped[r['condition']] += float(r['runtime_seconds'])
    runtime[label] = {cid: seconds / 3600 for cid, seconds in grouped.items()}
checks['historical_three_epoch_hours'] = runtime

# Extract only functions: never import historical runner modules, which can mutate outputs.
import numpy as np
import torch
ns = {'np': np, 'torch': torch, 'MIN_SEP': 4}
p = ROOT / 'benchmark_real.py'
tree = ast.parse(p.read_text())
selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ('pairs_threshold', 'pairs_greedy', 'pairs_nested_dp', 'pairs_deployed')]
exec(compile(ast.Module(body=selected, type_ignores=[]), str(p), 'exec'), ns)
tree = ast.parse((D / 'source_evidence/run_dgrna_6way_training.py').read_text())
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'decode_pairs_deployed')
exec(compile(ast.Module(body=[fn], type_ignores=[]), str(D / 'source_evidence/run_dgrna_6way_training.py'), 'exec'), ns)
prob = np.full((6, 6), 0.01, dtype=np.float32)
prob[0, 4] = prob[4, 0] = 0.9
prob[0, 5] = prob[5, 0] = 0.8
logits = torch.from_numpy(np.log(prob / (1 - prob)))
historical = ns['decode_pairs_deployed'](logits)
canonical = ns['pairs_deployed'](prob, .5)
checks['decoder_counterexample'] = {'historical_threshold_pairs': sorted(historical), 'canonical_pairs_deployed_pairs': sorted(canonical),
    'same_output': historical == canonical, 'historical_output_has_multiple_partners': sum(0 in p for p in historical) > 1}
checks['overall_status'] = 'REQUIRES_PROTOCOL_REVIEW: historical decoder misidentified; no claim of bug-free prior runs'
save('audit_results.json', checks)
save('historical_results.json', summaries)
print(json.dumps({'status': checks['overall_status'], 'record_integrity': checks['record_integrity']['issue_counts'],
    'ambiguous_counts': checks['record_integrity']['ambiguous_sequence_counts'], 'bpp_sequence_mismatches': len(sequence_bad),
    'gold_count_mismatches': {r['condition']: r['gold_count_mismatch_count'] for r in summaries},
    'physically_impossible_prediction_counts': {r['condition']: r['predicted_pairs_exceed_one_partner_per_base_maximum'] for r in summaries},
    'decoder_example': checks['decoder_counterexample'], 'output': str(OUT)}, indent=2))
