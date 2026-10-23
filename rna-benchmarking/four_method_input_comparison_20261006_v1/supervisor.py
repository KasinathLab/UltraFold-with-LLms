"""Detached, restartable supervisor for evaluation only."""
import fcntl
import argparse
import os
import subprocess
import time
import common as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--supported-only', action='store_true')
    parser.add_argument('--wait-for-gates', action='store_true')
    args = parser.parse_args()
    lock = (C.OUT / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    C.verify_sources()
    while args.wait_for_gates and not (C.OUT / 'baseline_pilot.json').exists():
        C.save(C.OUT / 'status.json', dict(state='PREFLIGHT', pid=os.getpid(), utc=C.utc()))
        time.sleep(10)
    assert C.read(C.OUT / 'baseline_pilot.json')['status'] == 'PASS'
    assert C.read(C.OUT / 'learned_pilot.json')['status'] == 'PASS'
    children = {}
    handles = []
    baseline_args = ['--workers', '24'] + (['--supported-only'] if args.supported_only else [])
    specifications = [('baselines', 'baselines.py', baseline_args)]
    if not (C.OUT / 'learned_completion.json').exists():
        specifications.append(('learned', 'learned.py', []))
    else:
        assert C.read(C.OUT / 'learned_completion.json')['status'] == 'PASS'
    for name, script, extra in specifications:
        handle = (C.OUT / (name + '_full.log')).open('a')
        handles.append(handle)
        children[name] = subprocess.Popen([str(C.PYTHON), '-u', str(C.OUT / script)] + extra,
                                           cwd=C.REPO, stdout=handle, stderr=subprocess.STDOUT)
    while any(child.poll() is None for child in children.values()):
        C.save(C.OUT / 'status.json', dict(state='RUNNING', pid=os.getpid(),
                                          children={name: dict(pid=p.pid, exit_code=p.poll()) for name, p in children.items()}, utc=C.utc()))
        time.sleep(10)
    exits = {name: child.returncode for name, child in children.items()}
    for handle in handles:
        handle.close()
    if any(code != 0 for code in exits.values()):
        C.save(C.OUT / 'status.json', dict(state='FAILED', pid=os.getpid(), children=exits, utc=C.utc()))
        raise SystemExit(1)
    if args.supported_only:
        if C.read(C.OUT / 'protocol.json').get('superfold_ambiguity_encoding') == 'N_UNKNOWN_USER_APPROVED':
            with (C.OUT / 'baselines_full.log').open('a') as handle:
                finish = subprocess.run([str(C.PYTHON), '-u', str(C.OUT / 'baselines.py'), '--workers', '24'],
                                        cwd=C.REPO, stdout=handle, stderr=subprocess.STDOUT)
            if finish.returncode != 0:
                C.save(C.OUT / 'status.json', dict(state='FAILED', pid=os.getpid(), utc=C.utc()))
                raise SystemExit(finish.returncode)
        else:
            subprocess.run([str(C.PYTHON), str(C.OUT / 'summarize.py'), '--figure'], cwd=C.REPO, check=True)
            C.save(C.OUT / 'status.json', dict(state='AWAITING_AMBIGUITY_POLICY', pid=os.getpid(),
                                              remaining='Eight SuperFold dev RNAs across two input conditions', utc=C.utc()))
            return
    result = subprocess.run([str(C.PYTHON), str(C.OUT / 'summarize.py'), '--verify'], cwd=C.REPO)
    C.save(C.OUT / 'status.json', dict(state='COMPLETE' if result.returncode == 0 else 'VERIFICATION_FAILED',
                                      pid=os.getpid(), children=exits, utc=C.utc()))
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
