"""Generate genuine full-sequence RNAstructure BPP with numeric RNet evidence."""
import argparse
import concurrent.futures
import csv
import fcntl
from pathlib import Path
import os
import subprocess
import time
import traceback
import numpy as np
import common as C


def check(matrix, length):
    assert matrix.shape == (length, length)
    assert np.isfinite(matrix).all() and (matrix >= 0).all() and (matrix <= 1).all()
    assert np.array_equal(matrix, matrix.T) and not np.diag(matrix).any()
    assert matrix.astype(np.float64).sum(axis=1).max() <= 1.02
    # A successful native all-unknown sequence may genuinely have no pairs.


def execute(command, folder, name, env):
    log = folder / (name + '.log')
    with log.open('w') as f:
        process = subprocess.run(command, cwd=folder, env=env,
                                 stdout=f, stderr=subprocess.STDOUT, timeout=1800)
    assert process.returncode == 0, f'Native failure: {log}'
    content = log.read_text()
    marker = 'Single strand partition function complete.' if name == 'partition' else 'Probability dot plot complete.'
    assert marker in content, f'Native completion marker missing: {log}'
    return dict(command=command, log=str(log), log_sha256=C.sha(log))


def generate(row, control=False):
    destination = (C.RUN / 'audit_controls' / (C.key(row) + '.npy')) if control else C.matrix_path(row)
    metadata = destination.with_suffix('.json')
    if metadata.exists():
        result = C.read(metadata)
        assert C.sha(destination) == result['bpp_sha256']
        assert result['sequence_sha256'] == row['sequence_sha256']
        assert result['sequence_length'] == row['length']
        assert result['profile_sha256'] == row['profile_sha256']
        assert result['validity_sha256'] == row['validity_sha256']
        check(np.load(destination), row['length'])
        return result
    for path, digest in [('profile_path', 'profile_sha256'), ('validity_path', 'validity_sha256')]:
        assert C.sha(row[path]) == row[digest]
    raw = np.load(row['profile_path'])[:, 0]
    valid = np.load(row['validity_path']) != 0
    assert raw.shape == valid.shape == (row['length'],)
    values = np.where(valid & np.isfinite(raw) & (raw >= 0), raw, -999.)
    work = C.RUN / ('native_controls' if control else 'native') / C.key(row)
    work.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (work / f'attempt_{attempt}').exists():
        attempt += 1
    work /= f'attempt_{attempt}'
    work.mkdir()
    fasta = work / 'sequence.fa'
    fasta.write_text('>' + row['rna_id'] + '\n' + row['native_sequence'] + '\n')
    profile = work / 'rnet_2a3.shape'
    profile.write_text(''.join(f'{i}\t{float(value):.9g}\n' for i, value in enumerate(values, 1)))
    C.save(work / 'original_identity.json', dict(rna_id=row['rna_id'], original_sequence=row['sequence'],
        native_sequence=row['native_sequence'], encoded_positions=row['encoded_positions'],
        profile_path=row['profile_path'], profile_sha256=row['profile_sha256'],
        validity_path=row['validity_path'], validity_sha256=row['validity_sha256']))
    pfs = work / 'partition.pfs'
    posterior = work / 'posterior.txt'
    env = dict(os.environ, DATAPATH=str(C.RS / 'share/rnastructure/data_tables'),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    command = [str(C.RS / 'bin/partition'), str(fasta), str(pfs), '--maxdistance', '600',
               '--temperature', '310.15']
    used_shape = bool(np.any(values >= 0)) and not control
    if used_shape:
        command += ['--SHAPE', str(profile), '--SHAPEslope', '1.8', '--SHAPEintercept', '-0.6']
    start = time.monotonic()
    calls = [execute(command, work, 'partition', env)]
    assert pfs.exists() and pfs.stat().st_size > 100
    calls.append(execute([str(C.RS / 'bin/ProbabilityPlot'), str(pfs), str(posterior), '--text'],
                         work, 'probabilities', env))
    matrix = np.zeros((row['length'], row['length']), dtype=np.float64)
    lines = posterior.read_text().splitlines()
    assert int(lines[0]) == row['length'] and '-log10' in lines[1]
    for line in lines[2:]:
        fields = line.split()
        assert len(fields) == 3
        i, j = int(fields[0]) - 1, int(fields[1]) - 1
        assert 0 <= i < j < row['length'] and j - i <= 600
        probability = 10. ** (-float(fields[2]))
        assert np.isfinite(probability) and 0 <= probability <= 1
        if probability >= .001:
            matrix[i, j] = matrix[j, i] = probability
    matrix = matrix.astype(np.float16)
    check(matrix, row['length'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + '.tmp.npy')
    np.save(temporary, matrix, allow_pickle=False)
    os.replace(temporary, destination)
    result = dict(rna_id=row['rna_id'], split=row['split'], sequence_length=row['length'],
        sequence_sha256=row['sequence_sha256'], bpp_path=str(destination), bpp_sha256=C.sha(destination),
        bpp_shape=str(matrix.shape), engine='RNASTRUCTURE_RNET_SHAPE', metadata_path=str(metadata),
        profile_sha256=row['profile_sha256'], validity_sha256=row['validity_sha256'],
        native_shape_used=used_shape, native_valid_evidence=int(np.count_nonzero(values >= 0)),
        encoded_positions=row['encoded_positions'], zero_bpp=not bool(np.any(matrix)),
        inputs={str(p): C.sha(p) for p in [fasta, profile, work/'original_identity.json']},
        posterior_sha256=C.sha(posterior), calls=calls, seconds=time.monotonic()-start, utc=C.utc())
    C.save(metadata, result)
    return result


def manifest(rows, path):
    keys = ['rna_id', 'split', 'sequence_length', 'sequence_sha256', 'bpp_path', 'bpp_sha256',
            'bpp_shape', 'engine', 'metadata_path', 'native_shape_used', 'native_valid_evidence', 'zero_bpp']
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    lock = (C.RUN / 'physics.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inputs = C.read(C.RUN / 'inputs/physics_input_records.json')
    if args.pilot:
        selected = C.read(C.RUN / 'inputs/smoke_ids.json')
        subset = set(selected['train'] + selected['dev'])
        inputs = [r for r in inputs if r['rna_id'] in subset]
    start = time.monotonic()
    results = {}
    workers = min(args.workers, len(inputs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate, row): row for row in inputs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results[result['rna_id']] = result
            count = len(results)
            if args.pilot or count % 100 == 0 or count == len(inputs):
                C.save(C.RUN / 'physics_progress.json', dict(state='PILOT' if args.pilot else 'CACHE_BUILDING',
                    completed=count, total=len(inputs), workers=workers,
                    elapsed_seconds=time.monotonic()-start, utc=C.utc()))
                print('PHYSICS READY', count, '/', len(inputs), 'elapsed', round(time.monotonic()-start, 1), flush=True)
    ordered = [results[r['rna_id']] for r in inputs]
    path = C.RUN / ('inputs/pilot_bpp_manifest.tsv' if args.pilot else 'physics_manifest.tsv')
    manifest(ordered, path)
    checks = []
    if args.pilot:
        canonical = [r for r in inputs if not set(r['sequence']) - set('ACGU')]
        for target in [120, 300]:
            row = min(canonical, key=lambda r: abs(r['length']-target))
            control = generate(row, control=True)
            main_bpp = np.load(C.matrix_path(row))
            old_bpp = np.load(control['bpp_path'])
            assert not np.array_equal(main_bpp, old_bpp), 'RNet evidence did not affect native BPP'
            checks.append(dict(rna_id=row['rna_id'], evidence_changes_probabilities=True,
                maximum_absolute_change=float(np.max(np.abs(main_bpp.astype(float)-old_bpp.astype(float))))))
    else:
        assert len(inputs) == 35112 and sum(r['split']=='train' for r in inputs)==33356
        assert sum(r['split']=='dev' for r in inputs)==1756
    for row in ordered:
        assert C.sha(row['bpp_path']) == row['bpp_sha256']
        check(np.load(row['bpp_path']), row['sequence_length'])
        for file, expected in row['inputs'].items():
            assert C.sha(file) == expected
        for call in row['calls']:
            assert C.sha(call['log']) == call['log_sha256']
    C.save(C.RUN / ('pilot_physics_verification.json' if args.pilot else 'physics_verification.json'),
        dict(status='PASS', rows=len(ordered), train=sum(r['split']=='train' for r in ordered),
             dev=sum(r['split']=='dev' for r in ordered), manifest_sha256=C.sha(path),
             all_matrices_independently_checked=True, no_failed_rows_dropped=True,
             native_rnet_shape_rows=sum(r['native_shape_used'] for r in ordered),
             native_sequence_only_missing_rows=sum(not r['native_shape_used'] for r in ordered),
             actual_native_zero_bpp_rows=sum(r['zero_bpp'] for r in ordered),
             evidence_checks=checks, elapsed_seconds=time.monotonic()-start, utc=C.utc()))
    print('PHYSICS VERIFICATION PASS', len(ordered), time.monotonic()-start, flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        C.save(C.RUN / 'physics_failure.json', dict(state='FAILED', error=traceback.format_exc(), utc=C.utc()))
        raise
