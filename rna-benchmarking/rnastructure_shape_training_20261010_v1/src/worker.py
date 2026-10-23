"""Detached, serialized matrix supervisor; bounded retries, no silent row skips."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from train import RUN, atomic_json, utc, R, verify_lock

STOP=False
CHILD=None
def stopping(signum,frame):
    global STOP
    STOP=True
    if CHILD is not None and CHILD.poll() is None:
        CHILD.send_signal(signal.SIGTERM)

def update(state,**details):
    payload=dict(state=state,pid=os.getpid(),utc=utc(),**details)
    atomic_json(RUN/'status.json',payload);print(json.dumps(payload),flush=True)

def main():
    global CHILD
    lockfile=(RUN/'worker.lock').open('a')
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    lock_sha=verify_lock();gate=json.loads((RUN/'launch_gate.json').read_text())
    assert gate['status']=='PASS' and gate['input_lock_sha256']==lock_sha
    matrix=json.loads((RUN/'approved_plan.json').read_text())['matrix']
    finished=[]
    for cond in matrix:
        folder=RUN/'conditions'/cond['id'];folder.mkdir(exist_ok=True)
        summary=folder/'summary.json'
        if summary.exists():
            result=json.loads(summary.read_text())
            assert result['status']=='COMPLETE' and result['condition']==cond and result['lock_sha256']==lock_sha
            assert result['train_rnas_per_epoch']==33356 and result['dev_rnas']==1756
            assert R.sha(folder/'best.pt')==result['best_checkpoint_sha256']
            finished.append(result);continue
        for attempt in range(1,4):
            if STOP:
                update('STOPPED_RESTARTABLE',completed_conditions=len(finished),total_conditions=len(matrix));return
            update('RUNNING',condition=cond['id'],condition_number=len(finished)+1,total_conditions=len(matrix),
                   completed_conditions=len(finished),attempt=attempt)
            with (folder/'training.log').open('a') as log:
                CHILD=subprocess.Popen([sys.executable,'-u',str(RUN/'src/train.py'),'--condition',cond['id']],
                    cwd=RUN,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                code=CHILD.wait()
            CHILD=None
            if STOP:
                update('STOPPED_RESTARTABLE',condition=cond['id'],completed_conditions=len(finished),total_conditions=len(matrix));return
            if code==0:
                result=json.loads(summary.read_text())
                assert result['status']=='COMPLETE' and result['train_rnas_per_epoch']==33356 and result['dev_rnas']==1756
                finished.append(result)
                atomic_json(RUN/'results_so_far.json',finished)
                break
            update('RETRYING' if attempt<3 else 'FAILED',condition=cond['id'],exit_code=code,
                   attempt=attempt,completed_conditions=len(finished),total_conditions=len(matrix),
                   failure_file=str(folder/'failure.json'),log=str(folder/'training.log'))
            if attempt==3:
                raise RuntimeError('Condition failed three times: '+cond['id'])
            # A fresh process clears CUDA state. Resume repeats only work after the last checkpoint.
            time.sleep(5)
    atomic_json(RUN/'final_results.json',dict(status='TRAINING_COMPLETE',conditions=finished,finished_utc=utc()))
    subprocess.run([sys.executable,'-u',str(RUN/'evaluate_weeks.py')],cwd=RUN,check=True)
    final=json.loads((RUN/'final_results.json').read_text())
    final.update(status='COMPLETE',weeks22=json.loads((RUN/'weeks22_summary.json').read_text()))
    atomic_json(RUN/'final_results.json',final)
    update('COMPLETE',completed_conditions=len(matrix),total_conditions=len(matrix))

if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        update('FAILED',error=repr(error),traceback=traceback.format_exc())
        raise
