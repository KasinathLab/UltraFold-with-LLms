"""Detached, gated execution of the fixed-checkpoint physics comparison."""
from pathlib import Path
import datetime
import fcntl
import json
import os
import subprocess
import time
import traceback

OUT = Path(__file__).resolve().parent
PYTHON = OUT.parent / '.venv/bin/python'


def status(state, **details):
    payload = {'state': state, 'pid': os.getpid(),
               'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), **details}
    path = OUT / 'supervisor_status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temp, path)


def execute(flag, name):
    with (OUT / name).open('a') as log:
        process = subprocess.Popen([str(PYTHON), '-u', str(OUT / 'experiment.py'), flag],
                                   cwd=OUT.parent.parent, stdout=log, stderr=subprocess.STDOUT)
        status('RUNNING', phase=flag, child_pid=process.pid)
        result = process.wait()
    if result:
        raise RuntimeError(f'{flag} exited {result}; inspect {name}')


def main():
    supervisor_lock = (OUT / 'supervisor.lock').open('a')
    fcntl.flock(supervisor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status('WAITING_FOR_ACTIVE_PILOT')
    # The initial interactive pilot owns this lock. Wait without duplicating it.
    lock = (OUT / 'process.lock').open('a')
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
            break
        except BlockingIOError:
            time.sleep(10)
    existing = json.loads((OUT / 'status.json').read_text())
    if existing['state'] == 'FAILED':
        raise RuntimeError('Initial pilot failed; inspect status.json and pilot.log before resuming')
    gate = OUT / 'pilot_verification.json'
    if not gate.exists():
        execute('--pilot', 'pilot.log')
    assert json.loads(gate.read_text())['status'] == 'PASS'
    execute('--full', 'full.log')
    assert json.loads((OUT / 'verification.json').read_text())['status'] == 'PASS'
    status('COMPLETE')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        status('FAILED', error=traceback.format_exc())
        raise
