"""Run genuine folding engines with isolated files and strict failure detection."""
import argparse
import concurrent.futures
import fcntl
from pathlib import Path
import shutil
import subprocess
import time
import common as C


def run_job(job, full_cli=False):
    panel, mode, method, row = job
    result = C.result_path(*job)
    if result.exists():
        saved = C.read(result)
        assert saved['status'] == 'COMPLETE' and saved['sequence_sha256'] == row['sequence_sha256']
        return saved
    work = C.OUT / 'native' / panel / mode / method / C.key(row)
    work.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (work / f'attempt_{attempt}').exists():
        attempt += 1
    work = work / f'attempt_{attempt}'
    work.mkdir()
    source_dir = 'source_snapshot_v3' if method == 'UltraFold' else 'source_snapshot'
    source = C.OUT / source_dir / ('Ultrafold_full.py' if full_cli else 'Ultrafold.py')
    profile = work / 'input.map'
    shutil.copyfile(C.profile_path(panel, mode, row), profile)
    original_profile_sha = C.sha(profile)
    encoded_positions = []
    if method == 'SuperFold' and C.read(C.OUT / 'protocol.json').get('superfold_ambiguity_encoding') == 'N_UNKNOWN_USER_APPROVED':
        original_profile = work / 'original_input.map'
        shutil.copyfile(profile, original_profile)
        lines = []
        for line in profile.read_text().splitlines():
            fields = line.split()
            assert len(fields) == 4
            if fields[3] not in 'ACGUN':
                encoded_positions.append(dict(position1=int(fields[0]), original=fields[3], native='N'))
                fields[3] = 'N'
            lines.append('\t'.join(fields))
        profile.write_text('\n'.join(lines) + '\n')
    engine = 'rnastructure' if method == 'SuperFold' else 'eternafold'
    # Parallel windows change scheduling, not energy parameters or predictions.
    native_workers = '4' if row['length'] > 1022 else '1'
    command = [str(C.PYTHON), str(source), str(profile), '--engine', engine, '--np', native_workers]
    if engine == 'eternafold':
        command += ['--eternafoldParams', str(C.EF / 'parameters/EternaFoldParams_PLUS_POTENTIALS.v1')]
    start = time.monotonic()
    log = work / 'process.log'
    with log.open('w') as handle:
        process = subprocess.run(command, cwd=work, env=C.baseline_environment(),
                                 stdout=handle, stderr=subprocess.STDOUT, timeout=3600)
    assert process.returncode == 0, f'{method} exited {process.returncode}: {log}'
    internal = list(work.glob('results/log_*.txt'))
    assert len(internal) == 1, f'Missing native log: {work}'
    native_log = internal[0].read_text()
    assert 'Error executing command:' not in native_log, f'Native subprocess failed: {internal[0]}'
    assert 'Traceback (most recent call last)' not in native_log
    ct = [p for p in work.glob('results/merged_*.ct') if not p.name.startswith('merged_wPK_')]
    assert len(ct) == 1, f'Expected one native consensus CT: {work}'
    predicted = C.ct_pairs(ct[0], row)
    # Require successful partition and fold products, even for a valid empty structure.
    assert list(work.glob('partition_*/*.dp')), f'Missing partition output: {work}'
    assert list(work.glob('fold_*/*.ct')), f'Missing fold output: {work}'
    return C.finish(panel, mode, method, row, predicted, origin='fresh_native_execution',
                    input_profile_sha256=C.sha(profile), ct_path=str(ct[0]), ct_sha256=C.sha(ct[0]),
                    source_sha256=C.sha(source), command=command, seconds=time.monotonic() - start,
                    native_log=str(internal[0]), full_cli=full_cli,
                    original_input_profile_sha256=original_profile_sha,
                    encoded_ambiguous_positions=encoded_positions)


def pilot_jobs():
    panels = {p: C.read(C.OUT / 'panels' / (p + '.json')) for p in C.INPUTS}
    selections = []
    for panel, rows in panels.items():
        selected = {}
        for row in rows:
            selected.setdefault(C.tier(row['length']), row)
        if panel == 'weeks':
            selected['largest'] = max(rows, key=lambda x: x['length'])
        else:
            for row in rows:
                if set(row['sequence']) - set('ACGU'):
                    selected[row['id']] = row
        rows = list({r['id']: r for r in selected.values()}.values())
        for mode in C.INPUTS[panel]:
            for row in rows:
                for method in ['SuperFold', 'UltraFold']:
                    selections.append((panel, mode, method, row))
    return selections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--supported-only', action='store_true',
                        help='Evaluate all UltraFold jobs and SuperFold inputs in its native ACGUN alphabet while ambiguity policy is pending.')
    args = parser.parse_args()
    lock = (C.OUT / 'baseline_worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    C.verify_sources()
    jobs = pilot_jobs() if args.pilot else C.expected_jobs(['SuperFold', 'UltraFold'])
    if args.supported_only:
        jobs = [j for j in jobs if j[2] != 'SuperFold' or not set(j[3]['sequence']) - set('ACGUN')]
    start = time.monotonic()
    completed = 0
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_job, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                future.result()
                completed += 1
            except Exception as error:
                failure = dict(panel=job[0], input=job[1], method=job[2], rna_id=job[3]['id'], error=str(error))
                failures.append(failure)
                print('FAILED', failure, flush=True)
            C.save(C.OUT / ('baseline_pilot_progress.json' if args.pilot else 'baseline_progress.json'),
                   dict(completed=completed, failed=len(failures), total=len(jobs),
                        elapsed_seconds=time.monotonic() - start, pid=__import__('os').getpid(), utc=C.utc()))
            if completed % 50 == 0 or args.pilot:
                print('BASELINES', completed, '/', len(jobs), 'FAILURES', len(failures), flush=True)
    C.save(C.OUT / ('baseline_pilot.json' if args.pilot else 'baseline_completion.json'),
           dict(status='PASS' if not failures else 'FAILED', completed=completed, total=len(jobs),
                failures=failures, supported_only=args.supported_only,
                elapsed_seconds=time.monotonic() - start, utc=C.utc()))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
