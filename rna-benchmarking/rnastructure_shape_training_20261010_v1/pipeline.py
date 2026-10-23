"""Detached cache-to-training pipeline with explicit CPU and GPU gates."""
import fcntl
import os
import subprocess
import time
import traceback
import common as C


def stage(phase, command, logfile):
    with (C.RUN / logfile).open('a') as log:
        child = subprocess.Popen(command, cwd=C.ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        C.save(C.RUN / 'pipeline_status.json', dict(state='RUNNING', phase=phase,
            pid=os.getpid(), child_pid=child.pid, utc=C.utc()))
        code = child.wait()
    assert code == 0, f'{phase} failed with exit {code}; inspect {logfile}'


def main():
    lock = (C.RUN / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stage('PHYSICS_CACHE', [str(C.PYTHON), '-u', str(C.RUN/'physics.py'), '--workers', '24'], 'physics_full.log')
    assert C.read(C.RUN / 'physics_verification.json')['status'] == 'PASS'
    if not (C.RUN / 'launch_gate.json').exists():
        stage('TRAINING_AND_RESUME_GATE', [str(C.PYTHON), '-u', str(C.RUN/'src/validate_launch.py')], 'launch_gate.log')
    gate = C.read(C.RUN / 'launch_gate.json')
    assert gate['status'] == 'PASS' and gate['conditions_passed'] == 2
    stage('FULL_TRAINING', [str(C.PYTHON), '-u', str(C.RUN/'src/worker.py')], 'worker.log')
    assert C.read(C.RUN/'final_results.json')['status'] == 'COMPLETE'
    assert C.read(C.RUN/'weeks22_verification.json')['status'] == 'PASS'
    C.save(C.RUN / 'pipeline_status.json', dict(state='COMPLETE', pid=os.getpid(), utc=C.utc()))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        C.save(C.RUN / 'pipeline_status.json', dict(state='FAILED', pid=os.getpid(),
            error=traceback.format_exc(), utc=C.utc()))
        raise
