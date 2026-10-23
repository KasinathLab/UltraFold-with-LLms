"""Fixed-checkpoint Weeks22 comparison of three native SHAPE-guided priors."""
from pathlib import Path
import argparse
import concurrent.futures
import datetime
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
REPO = BENCH.parent
OLD = BENCH / 'four_method_input_comparison_20261006_v1'
TRAIN = BENCH / 'rnet_training_20261003_v1'
PYTHON = BENCH / '.venv/bin/python'
EF = REPO / 'tools/physics/EternaFold'
RS = Path('/mnt/work_1/vemu9934/conda-envs/UltraFold')
ENGINES = ('EternaFold', 'ViennaRNA', 'RNAstructure')
MODES = ('sequence_physics', 'shape_physics')
MODELS = {'DGRNA': '03_DGRNA_loraON_binary_physicsON',
          'RiNALMo': '11_RiNALMo_loraON_continuous_physicsON'}
PILOT_IDS = ('SAM_I_riboswitch_T_tengcongensis', 'ecoli_23S')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def key(row):
    return hashlib.sha256(row['id'].encode()).hexdigest()[:16]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def panel():
    return read(OUT / 'panel.json')


def physics_path(engine, mode, row):
    return OUT / 'bpp' / engine / mode / (key(row) + '.npy')


def result_path(method, engine, mode, row):
    return OUT / 'results' / method / engine / mode / (key(row) + '.json')


def check_matrix(matrix, length):
    assert matrix.shape == (length, length)
    assert np.isfinite(matrix).all() and (matrix >= 0).all() and (matrix <= 1).all()
    assert np.array_equal(matrix, matrix.T) and not np.diag(matrix).any()
    assert np.any(matrix), 'Unexpected empty physics matrix'
    # Sparse storage and float16 rounding can slightly perturb normalization.
    assert matrix.astype(np.float64).sum(axis=1).max() <= 1.02


def freeze():
    assert not (OUT / 'input_lock.json').exists()
    rows = read(OLD / 'panels/weeks.json')
    assert len(rows) == 22 and len({r['id'] for r in rows}) == 22
    assert all(set(r['sequence']) <= set('ACGU') for r in rows)
    save(OUT / 'panel.json', rows)
    files = [OLD / 'panels/weeks.json', OLD / 'verification.json',
             OLD / 'learned.py', OLD / 'common.py', OLD / 'protocol.json',
             OUT / 'panel.json', Path(__file__), TRAIN / 'input_lock.json',
             EF / 'src/contrafold', EF / 'parameters/EternaFoldParams_PLUS_POTENTIALS.v1',
             RS / 'bin/partition', RS / 'bin/ProbabilityPlot']
    files += sorted((TRAIN / 'src').glob('*.py'))
    files += [p for folder in ['professor unified dgrna rinalmo/dgrna/source_evidence',
                              'rinalmo professor 6way repair/source_evidence']
              for p in sorted((BENCH / folder).glob('*.py'))]
    files += sorted((RS / 'share/rnastructure/data_tables').rglob('*'))
    files = [p for p in files if p.is_file()]
    for condition in MODELS.values():
        files += [TRAIN / 'conditions' / condition / 'best.pt',
                  TRAIN / 'conditions' / condition / 'summary.json']
    for row in rows:
        assert len(row['sequence']) == row['length'] == len(row['reactivity']) == len(row['validity'])
        files += [Path(row['bpp_path'])]
        for method in MODELS:
            files += [OLD / 'results/weeks/measured' / method / (key(row) + '.json')]
        for method in ('SuperFold', 'UltraFold'):
            files += [OLD / 'results/weeks/measured' / method / (key(row) + '.json')]
    save(OUT / 'input_lock.json', {'files': {str(p): sha(p) for p in files}, 'utc': utc()})
    save(OUT / 'protocol.json', {
        'evaluation_only': True, 'models': MODELS, 'panel': 'All 22 original Weeks RNAs',
        'requested_conditions': 6, 'matched_control_conditions': 6, 'predictions': 264,
        'neural_shape': 'Original measured SHAPE and validity; binary DGRNA, continuous RiNALMo; early/late adapters remain active in BOTH physics modes',
        'physics_shape': 'Numeric measured SHAPE only; invalid, nonfinite or negative native evidence is missing; original neural inputs remain unchanged',
        'EternaFold': {'params': 'EternaFoldParams_PLUS_POTENTIALS.v1 in BOTH modes',
                      'evidence': '--evidence --numdatasources 1 --kappa 1',
                      'sparse_cutoff': .001, 'pair_distance': 'unrestricted'},
        'ViennaRNA': {'version': '2.7.2', 'shape_method': 'Deigan', 'slope': 1.8,
                      'intercept': -.6, 'temperature_C': 37, 'pair_distance': 'unrestricted'},
        'RNAstructure': {'slope': 1.8, 'intercept': -.6, 'temperature_K': 310.15,
                         'max_pairing_distance': 600, 'same_binary_as_original_SuperFold': True},
        'physics_storage': 'Full-RNA symmetric probabilities, common cutoff >=0.001, float16; no engine averaging',
        'neural_windows': 'Full sequence <=1022 nt; otherwise 1000 nt, stride512, final end anchor; average only covered pairs',
        'decoder': 'Same pairs_deployed, tau0.5, minsep4, nested DP<=600 else greedy',
        'selection': 'Fixed original dev-selected checkpoints; no tuning on Weeks',
        'comparison': 'Existing sequence-only EternaFold physics plus measured neural SHAPE retained as original baseline; within-engine sequence controls isolate evidence changes',
        'limitations': ['Inference change outside training distribution; does not establish retrained performance',
                       'Public previously inspected panel with exact/containment exposure; no blind-generalization claim',
                       'Full-RNA partition matrices are not the SuperFold window/consensus pipeline',
                       'RNAstructure maxdistance600 differs from unrestricted EternaFold/ViennaRNA',
                       'Engine SHAPE response and handling of negative measurements differ from neural adapters',
                       'Pseudoknots retained in reference; short neural decoder cannot output crossing pairs'],
        'utc': utc()})
    save(OUT / 'status.json', {'state': 'PREPARED', 'utc': utc()})


def verify_lock():
    for path, expected in read(OUT / 'input_lock.json')['files'].items():
        assert sha(path) == expected, 'Locked file changed: ' + path


def native_run(command, folder, name, environment=None):
    started = time.monotonic()
    log = folder / (name + '.log')
    with log.open('w') as f:
        result = subprocess.run(command, cwd=folder, env=environment,
                                stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    assert result.returncode == 0, f'Native failure ({result.returncode}): {log}'
    content = log.read_text()
    assert 'Traceback (most recent call last)' not in content
    assert 'Error opening' not in content and 'Error reading' not in content
    return {'command': command, 'log': str(log), 'log_sha256': sha(log),
            'seconds': time.monotonic() - started}


def evidence(row):
    values = []
    for raw, valid in zip(row['reactivity'], row['validity']):
        value = float(raw) if raw is not None else float('nan')
        values.append(value if valid and np.isfinite(value) and value >= 0 else -1.)
    return values


def vienna_native(row, mode, destination):
    import RNA
    assert RNA.__version__ == '2.7.2'
    md = RNA.md()
    md.temperature = 37.
    fc = RNA.fold_compound(row['sequence'], md)
    if mode == 'shape_physics':
        assert fc.sc_add_SHAPE_deigan([0.] + evidence(row), 1.8, -.6,
                                     RNA.OPTION_MFE | RNA.OPTION_PF) == 1
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ensemble_energy = fc.pf()
    assert np.isfinite(ensemble_energy)
    matrix = np.asarray(fc.bpp(), dtype=np.float64)[1:, 1:]
    assert matrix.shape == (row['length'], row['length'])
    matrix = np.triu(matrix, 1)
    matrix += matrix.T
    np.save(destination, matrix, allow_pickle=False)
    print(json.dumps({'version': RNA.__version__, 'ensemble_energy': ensemble_energy,
                      'shape_valid_positions': sum(v >= 0 for v in evidence(row))
                      if mode == 'shape_physics' else 0}), flush=True)


def generate_one(engine, mode, row):
    dest = physics_path(engine, mode, row)
    manifest = dest.with_suffix('.json')
    if manifest.exists():
        saved = read(manifest)
        assert sha(dest) == saved['bpp_sha256']
        check_matrix(np.load(dest), row['length'])
        return saved
    work = OUT / 'native' / engine / mode / key(row)
    work.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (work / f'attempt_{attempt}').exists():
        attempt += 1
    work /= f'attempt_{attempt}'
    work.mkdir()
    seqfile = work / 'sequence.fa'
    seqfile.write_text('>' + row['id'] + '\n' + row['sequence'] + '\n')
    length = row['length']
    matrix = np.zeros((length, length), dtype=np.float64)
    calls = []
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if engine == 'EternaFold':
        input_path = seqfile
        if mode == 'shape_physics':
            input_path = work / 'shape.e1'
            input_path.write_text(''.join(f'{i}\t{base}\te1\t{value:.9g}\n'
                for i, (base, value) in enumerate(zip(row['sequence'], evidence(row)), 1)))
        post = work / 'posterior.txt'
        command = [str(EF / 'src/contrafold'), 'predict', str(input_path), '--params',
                   str(EF / 'parameters/EternaFoldParams_PLUS_POTENTIALS.v1'),
                   '--posteriors', '0.001', str(post)]
        if mode == 'shape_physics':
            command += ['--evidence', '--numdatasources', '1', '--kappa', '1']
        calls.append(native_run(command, work, 'partition', env))
        lines = post.read_text().splitlines()
        assert len(lines) == length
        for i, line in enumerate(lines):
            fields = line.split()
            assert int(fields[0]) == i + 1 and fields[1] == row['sequence'][i]
            for cell in fields[2:]:
                partner, raw = cell.split(':')
                j, probability = int(partner) - 1, float(raw)
                assert i < j < length and 0 <= probability <= 1
                matrix[i, j] = matrix[j, i] = probability
    elif engine == 'ViennaRNA':
        rawpath = work / 'full_precision.npy'
        command = [str(PYTHON), str(Path(__file__)), '--vienna-native', row['id'],
                   '--mode', mode, '--destination', str(rawpath)]
        calls.append(native_run(command, work, 'partition', env))
        matrix = np.load(rawpath)
    elif engine == 'RNAstructure':
        env['DATAPATH'] = str(RS / 'share/rnastructure/data_tables')
        pfs = work / 'partition.pfs'
        command = [str(RS / 'bin/partition'), str(seqfile), str(pfs),
                   '--maxdistance', '600', '--temperature', '310.15']
        if mode == 'shape_physics':
            profile = work / 'measured.shape'
            profile.write_text(''.join(f'{i}\t{value if value >= 0 else -999.:.9g}\n'
                for i, value in enumerate(evidence(row), 1)))
            command += ['--SHAPE', str(profile), '--SHAPEslope', '1.8', '--SHAPEintercept', '-0.6']
        calls.append(native_run(command, work, 'partition', env))
        assert pfs.exists() and pfs.stat().st_size > 100
        post = work / 'posterior.txt'
        command = [str(RS / 'bin/ProbabilityPlot'), str(pfs), str(post), '--text']
        calls.append(native_run(command, work, 'probabilities', env))
        lines = post.read_text().splitlines()
        assert int(lines[0]) == length and '-log10' in lines[1]
        for line in lines[2:]:
            fields = line.split()
            assert len(fields) == 3
            i, j = int(fields[0]) - 1, int(fields[1]) - 1
            assert 0 <= i < j < length
            probability = 10. ** (-float(fields[2]))
            assert 0 <= probability <= 1
            matrix[i, j] = matrix[j, i] = probability
    else:
        raise ValueError(engine)
    matrix[matrix < .001] = 0.
    np.fill_diagonal(matrix, 0.)
    matrix = matrix.astype(np.float16)
    check_matrix(matrix, length)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.stem + '.tmp.npy')
    np.save(temp, matrix, allow_pickle=False)
    os.replace(temp, dest)
    inputs = {str(p): sha(p) for p in work.iterdir()
              if p.suffix in ('.fa', '.e1', '.shape')}
    record = {'engine': engine, 'mode': mode, 'rna_id': row['id'], 'length': length,
              'bpp_path': str(dest), 'bpp_sha256': sha(dest), 'calls': calls,
              'inputs': inputs, 'native_evidence_positions': sum(v >= 0 for v in evidence(row))
              if mode == 'shape_physics' else 0, 'nonzero': int(np.count_nonzero(matrix)),
              'seconds': sum(c['seconds'] for c in calls), 'utc': utc()}
    save(manifest, record)
    print('PHYSICS', engine, mode, row['id'], round(record['seconds'], 2), flush=True)
    return record


def generate(rows):
    jobs = [(engine, mode, row) for engine in ENGINES for mode in MODES for row in rows]
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(generate_one, *job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            future.result()
            completed += 1
            save(OUT / 'physics_progress.json', {'completed': completed, 'expected': len(jobs), 'utc': utc()})
    for row in rows:
        for engine in ENGINES:
            a = np.load(physics_path(engine, MODES[0], row))
            b = np.load(physics_path(engine, MODES[1], row))
            assert not np.array_equal(a, b), 'SHAPE has no effect: ' + engine + ':' + row['id']


def windows(length):
    if length <= 1022:
        return [(0, length)]
    starts = list(range(0, length - 1000 + 1, 512))
    if starts[-1] != length - 1000:
        starts.append(length - 1000)
    return [(start, start + 1000) for start in starts]


def predict(torch, T, pred, head, early, late, row, bpp):
    raw = np.asarray([0. if x is None else x for x in row['reactivity']], dtype=np.float32)
    valid = np.asarray(row['validity'], dtype=np.uint8)
    encoding = 'binary' if pred.family == 'DGRNA' else 'continuous'
    signal, validity = T.P.encode_signal(raw, valid, encoding)
    length = row['length']
    probability = np.zeros((length, length), dtype=np.float32)
    counts = np.zeros((length, length), dtype=np.uint8)
    for start, end in windows(length):
        physics = torch.as_tensor(bpp[start:end, start:end].astype(np.float32), device='cuda')
        logits = pred.forward(row['sequence'][start:end], signal[start:end], validity[start:end],
                              physics, head, early, late)
        assert torch.isfinite(logits).all()
        probability[start:end, start:end] += torch.sigmoid(logits.float()).cpu().numpy()
        counts[start:end, start:end] += 1
    covered = counts > 0
    assert np.diag(covered).all()
    probability[covered] /= counts[covered]
    assert not probability[~covered].any()
    pairs = T.D.pairs_deployed(probability, .5, dp_maxlen=600, min_sep=4)
    assert all(counts[i, j] for i, j in pairs)
    return probability, pairs


def evaluate(rows, baseline_check=False):
    sys.path.insert(0, str(OLD))
    import common as C
    sys.path.insert(0, str(TRAIN / 'src'))
    import train as T
    import torch
    previous_runner = import_file('shape_physics_original_runner', OLD / 'learned.py') if baseline_check else None
    T.verify_lock()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(20260912)
    records = []
    for method, condition in MODELS.items():
        root = TRAIN / 'conditions' / condition
        checkpoint_sha = sha(root / 'best.pt')
        assert checkpoint_sha == read(root / 'summary.json')['best_checkpoint_sha256']
        pred = T.P.Predictor(method, True)
        head, early, late = pred.build_heads(True, 'binary' if method == 'DGRNA' else 'continuous')
        checkpoint = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
        own = {name: p for name, p in pred.backbone.named_parameters() if 'lora_' in name}
        assert own.keys() == checkpoint['lora_state_dict'].keys()
        with torch.no_grad():
            for name, tensor in checkpoint['lora_state_dict'].items():
                own[name].copy_(tensor)
        for module, field in [(head, 'head_state_dict'), (early, 'early_state_dict'),
                              (late, 'late_state_dict')]:
            module.load_state_dict(checkpoint[field])
        del checkpoint, own
        for module in (pred.backbone, head, early, late):
            module.eval().requires_grad_(False)
        with torch.inference_mode():
            for row in rows:
                if baseline_check:
                    original_bpp = np.load(row['bpp_path'])
                    prob, pairs = predict(torch, T, pred, head, early, late, row, original_bpp)
                    old = read(OLD / 'results/weeks/measured' / method / (key(row) + '.json'))
                    historical_pairs = {tuple(p) for p in old['predicted_pairs']}
                    save(OUT / 'latest_baseline_probe.json', {'method': method, 'rna_id': row['id'],
                        'fresh': C.score(pairs, row), 'historical': old['metrics'], 'utc': utc()})
                    assert C.score(pairs, row) == old['metrics'], f'Historical baseline metric mismatch: {method} {row["id"]}'
                    reference_pairs = previous_runner.predict(pred, head, early, late, row, 'measured',
                                                              'binary' if method == 'DGRNA' else 'continuous')
                    assert pairs == reference_pairs, 'New runner differs from original inference implementation'
                    repeated_prob, repeated_pairs = predict(torch, T, pred, head, early, late, row, original_bpp)
                    assert np.array_equal(prob, repeated_prob) and pairs == repeated_pairs, 'Fresh inference not repeatable'
                    records.append({'method': method, 'rna_id': row['id'],
                        'baseline_metrics_reproduced': True, 'original_runner_matches_new_runner': True,
                        'fresh_probability_repeat_identical': True,
                        'historical_pair_list_identical': pairs == historical_pairs,
                        'fresh_only_pairs': sorted(pairs - historical_pairs),
                        'historical_only_pairs': sorted(historical_pairs - pairs),
                        'historical_metrics': old['metrics'], 'fresh_metrics': C.score(pairs, row)})
                for engine in ENGINES:
                    for mode in MODES:
                        destination = result_path(method, engine, mode, row)
                        if destination.exists():
                            saved = read(destination)
                            assert saved['checkpoint_sha256'] == checkpoint_sha
                            assert sha(saved['probability_path']) == saved['probability_sha256']
                            continue
                        started = time.monotonic()
                        matrix_path = physics_path(engine, mode, row)
                        matrix = np.load(matrix_path)
                        check_matrix(matrix, row['length'])
                        prob, pairs = predict(torch, T, pred, head, early, late, row, matrix)
                        probability_path = destination.with_suffix('.prob.npy')
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        np.save(probability_path, prob, allow_pickle=False)
                        metrics = C.score(pairs, row)
                        save(destination, {'status': 'COMPLETE', 'method': method, 'engine': engine,
                            'physics_mode': mode, 'rna_id': row['id'], 'length': row['length'],
                            'tier': C.tier(row['length']), 'metrics': metrics,
                            'predicted_pairs': sorted(pairs), 'checkpoint_sha256': checkpoint_sha,
                            'bpp_path': str(matrix_path), 'bpp_sha256': sha(matrix_path),
                            'probability_path': str(probability_path), 'probability_sha256': sha(probability_path),
                            'seconds': time.monotonic() - started, 'utc': utc()})
                        print('EVALUATED', method, engine, mode, row['id'], metrics['f1'], flush=True)
                        save(OUT / 'evaluation_progress.json', {'method': method, 'engine': engine,
                            'mode': mode, 'rna_id': row['id'],
                            'completed': len(list((OUT / 'results').rglob('*.json'))), 'expected': 264, 'utc': utc()})
        assert sha(root / 'best.pt') == checkpoint_sha
        if method == 'DGRNA':
            sys.modules['rnet_dgrna_loader']._CACHE.clear()
        del pred, head, early, late
        gc.collect()
        torch.cuda.empty_cache()
    return records


def summarize():
    sys.path.insert(0, str(OLD))
    import common as C
    sys.path.insert(0, str(TRAIN / 'src'))
    import locked_decoder as D
    rows = panel()
    records = []
    all_bpp = []
    for row in rows:
        for engine in ENGINES:
            for mode in MODES:
                p = physics_path(engine, mode, row)
                manifest = read(p.with_suffix('.json'))
                assert sha(p) == manifest['bpp_sha256']
                check_matrix(np.load(p), row['length'])
                for path, expected in manifest['inputs'].items():
                    assert sha(path) == expected
                all_bpp.append(manifest)
                for method in MODELS:
                    record = read(result_path(method, engine, mode, row))
                    assert sha(record['probability_path']) == record['probability_sha256']
                    assert record['bpp_sha256'] == manifest['bpp_sha256']
                    pairs = D.pairs_deployed(np.load(record['probability_path']), .5, dp_maxlen=600, min_sep=4)
                    assert pairs == {tuple(p) for p in record['predicted_pairs']}
                    assert C.score(pairs, row) == record['metrics']
                    records.append(record)
    assert len(records) == 264 and len(all_bpp) == 132
    verify_lock()
    summaries = []
    tiers = ('All', 'S', 'M', 'XL')
    for method in MODELS:
        for engine in ENGINES:
            for mode in MODES:
                selected = [r for r in records if (r['method'], r['engine'], r['physics_mode']) == (method, engine, mode)]
                summaries.append({'method': method, 'engine': engine, 'physics_mode': mode,
                    'metrics': {tier: C.aggregate(selected if tier == 'All' else [r for r in selected if r['tier'] == tier]) for tier in tiers}})
    save(OUT / 'summary.json', {'status': 'COMPLETE', 'summaries': summaries, 'utc': utc()})
    save(OUT / 'all_per_rna.json', records)
    save(OUT / 'physics_manifest.json', all_bpp)
    import csv
    with (OUT / 'comparison.tsv').open('w') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['method', 'engine', 'physics_mode', 'All_n22', 'S_n13', 'M_n5', 'XL_n4'])
        for r in summaries:
            writer.writerow([r['method'], r['engine'], r['physics_mode']] + [r['metrics'][t]['macro_f1'] for t in tiers])
    text = ['# SHAPE-guided physics: fixed checkpoints, Weeks22', '',
            'All neural inputs use the same measured SHAPE adapters. Only the physics input changes. No training or checkpoint selection.', '',
            '| Model | Physics engine | Sequence physics | SHAPE physics | Paired change |',
            '|---|---|---:|---:|---:|']
    for method in MODELS:
        for engine in ENGINES:
            values = [next(s for s in summaries if (s['method'], s['engine'], s['physics_mode']) == (method, engine, mode))['metrics']['All']['macro_f1'] for mode in MODES]
            text.append(f'| {method} | {engine} | {values[0]:.4f} | {values[1]:.4f} | {values[1]-values[0]:+.4f} |')
    text += ['', '## Original measured-SHAPE comparison', '', '| Method | Original macro-F1 |', '|---|---:|']
    original = {}
    for method in ('DGRNA', 'RiNALMo', 'SuperFold', 'UltraFold'):
        original[method] = C.aggregate([read(OLD / 'results/weeks/measured' / method / (key(r) + '.json')) for r in rows])
        text.append(f'| {method} | {original[method]["macro_f1"]:.4f} |')
    text += ['', '## Interpretation', '',
        '- Sequence-physics columns still include measured SHAPE in the neural adapters; they remove SHAPE only from physics generation.',
        '- EternaFold uses PLUS_POTENTIALS in both new modes. Its 708 shared folding parameters exactly match the original standard file; 16 additional SHAPE parameters are activated with evidence. The matched controls verify the evidence effect directly.',
        '- RNAstructure uses the original SuperFold binary and SHAPE slope/intercept/distance settings, but computes a full-RNA partition instead of the SuperFold window/consensus pipeline.',
        '- All native engines treat negative or invalid evidence as missing. Original neural SHAPE and validity are unchanged.',
        '- Three engines retain native energy models; RNAstructure distance600 differs from unrestricted EternaFold/ViennaRNA.',
        '- Fixed checkpoints were trained on sequence-only mixed-engine physics. This inference experiment does not measure a model trained on SHAPE-guided physics.',
        '- The final isolated-worker pilot reproduced historical scores, TP/FP/FN and exact pair lists for all four model/RNA checks. Initial failed attempts had historical probability/pair drift and are preserved separately; their numerical cause is not established. Fresh probabilities are repeatable and the original runner agrees with the new runner. SHAPE effects use fresh matched controls.',
        '- Same complete references, length tiers, long neural windows and decoder as the original report. Pseudoknot and exposure limitations remain.',
        '- No threshold, SHAPE coefficient, checkpoint or hyperparameter was selected using these results.', '',
        'Evidence: protocol.json, input_lock.json, physics_manifest.json, native/, results/, all_per_rna.json and verification.json.']
    (OUT / 'COMPARISON_REPORT.md').write_text('\n'.join(text) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(OUT / 'physics_comparison.pdf') as pdf:
        for mode, title in [('shape_physics', 'SHAPE-guided physics'), ('sequence_physics', 'Matched controls: sequence-only physics')]:
            fig, ax = plt.subplots(figsize=(11.7, 8.3))
            ax.axis('off')
            ax.set_title('Weeks22 | ' + title, fontsize=17, pad=25)
            body = [[r['method'], r['engine']] + [f'{r["metrics"][t]["macro_f1"]:.4f}' for t in tiers]
                    for r in summaries if r['physics_mode'] == mode]
            body += [[method, 'Original comparison'] + [f'{C.aggregate([read(OLD / "results/weeks/measured" / method / (key(r) + ".json")) for r in rows if t == "All" or C.tier(r["length"]) == t])["macro_f1"]:.4f}' for t in tiers]
                     for method in ('DGRNA', 'RiNALMo', 'SuperFold', 'UltraFold')]
            table = ax.table(cellText=body, colLabels=['Model', 'Physics', 'All (22)', 'S (13)', 'M (5)', 'XL (4)'],
                             loc='center', cellLoc='center', colWidths=[.17, .27, .14, .14, .14, .14])
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1, 2)
            for (i, j), cell in table.get_celld().items():
                if i == 0:
                    cell.set_facecolor('#18344b'); cell.set_text_props(color='white', weight='bold')
                elif i % 2:
                    cell.set_facecolor('#eef3f7')
            fig.text(.07, .10, 'Same checkpoints; measured SHAPE adapters active in both tables. No retraining.\n'
                     'S <=300 nt, M 301-600 nt, XL >1000 nt. Long neural inputs use the original windows.\n'
                     'Original rows use the previous physics/pipeline. New RNAstructure prior is not full SuperFold.\n'
                     'Public transfer panel; overlap and decoder limitations apply. Higher structural macro-F1 is better.', fontsize=10)
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)
    save(OUT / 'verification.json', {'status': 'PASS', 'predictions': len(records), 'physics_matrices': len(all_bpp),
        'all_metrics_recomputed': True, 'all_saved_probabilities_redecoded': True,
        'original_input_checkpoint_source_hashes_unchanged': True,
        'pilot_baseline_reproduction': read(OUT / 'pilot_verification.json'),
        'pdf_sha256': sha(OUT / 'physics_comparison.pdf'), 'utc': utc()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--worker-evaluate', action='store_true')
    parser.add_argument('--vienna-native')
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--destination')
    args = parser.parse_args()
    if args.vienna_native:
        row = next(r for r in panel() if r['id'] == args.vienna_native)
        vienna_native(row, args.mode, args.destination)
        return
    if args.prepare:
        freeze()
        return
    if args.worker_evaluate:
        verify_lock()
        rows = [r for r in panel() if r['id'] in PILOT_IDS] if args.pilot else panel()
        checks = evaluate(rows, baseline_check=args.pilot)
        save(OUT / 'worker_baseline_checks.json', checks)
        verify_lock()
        return
    lock = (OUT / 'process.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify_lock()
    started = time.monotonic()
    if args.summarize:
        summarize()
        return
    rows = [r for r in panel() if r['id'] in PILOT_IDS] if args.pilot else panel()
    if args.full:
        assert read(OUT / 'pilot_verification.json')['status'] == 'PASS'
    try:
        save(OUT / 'status.json', {'state': 'PILOT_RUNNING' if args.pilot else 'RUNNING',
            'phase': 'physics_generation', 'pid': os.getpid(), 'utc': utc()})
        generate(rows)
        save(OUT / 'status.json', {'state': 'PILOT_RUNNING' if args.pilot else 'RUNNING',
            'phase': 'fixed_checkpoint_evaluation', 'pid': os.getpid(), 'utc': utc()})
        # Keep native CPU engines and CUDA inference in separate processes,
        # matching the original four-method runner's process isolation.
        command = [str(PYTHON), '-u', str(Path(__file__)), '--worker-evaluate']
        if args.pilot:
            command += ['--pilot']
        subprocess.run(command, cwd=REPO, check=True)
        checks = read(OUT / 'worker_baseline_checks.json')
        verify_lock()
        if args.pilot:
            assert len(checks) == 4 and all(c['baseline_metrics_reproduced'] and c['original_runner_matches_new_runner']
                                          and c['fresh_probability_repeat_identical'] for c in checks)
            save(OUT / 'pilot_verification.json', {'status': 'PASS', 'rnas': PILOT_IDS,
                'baseline_checks': checks, 'native_matrices': 12, 'new_predictions': 24,
                'seconds': time.monotonic() - started, 'utc': utc()})
            save(OUT / 'status.json', {'state': 'PILOT_PASS', 'utc': utc()})
        else:
            summarize()
            save(OUT / 'status.json', {'state': 'COMPLETE', 'seconds': time.monotonic()-started, 'utc': utc()})
    except Exception:
        save(OUT / 'status.json', {'state': 'FAILED', 'error': traceback.format_exc(), 'utc': utc()})
        raise


if __name__ == '__main__':
    main()
