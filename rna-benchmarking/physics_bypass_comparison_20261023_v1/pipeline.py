"""Detached, serial CPU/GPU pipeline; no production training before six gates pass."""
import fcntl
import os
import subprocess
import traceback
import common as C


def stage(phase,script,*args):
    logfile=C.RUN/(phase.lower()+'.log')
    with logfile.open('a') as log:
        child=subprocess.Popen([str(C.PYTHON),'-u',str(C.RUN/script),*args],cwd=C.ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        C.save(C.RUN/'pipeline_status.json',dict(state='RUNNING',phase=phase,pid=os.getpid(),child_pid=child.pid,utc=C.utc()))
        code=child.wait()
    assert code==0,f'{phase} failed with exit {code}; inspect {logfile}'


def main():
    lock=(C.RUN/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (C.RUN/'launch_gate.json').exists():stage('TRAINING_AND_RESUME_GATE','src/validate_launch.py')
    gate=C.read(C.RUN/'launch_gate.json')
    assert gate['status']=='PASS' and gate['conditions_passed']==6 and gate['resume_all_six']
    assert gate['input_lock_sha256']==C.sha(C.RUN/'input_lock.json')
    stage('PHYSICS_CACHE','physics.py','--workers','24')
    assert C.read(C.RUN/'physics_verification.json')['status']=='PASS'
    stage('PHYSICS_SUPERFOLD_REFERENCES','evaluate.py','--references')
    for family in ['DGRNA','RiNALMo']:
        for suffix in ['_frozen','_frozen_bypass']:
            method=family+suffix
            stage('EVALUATE_'+method,'evaluate.py','--condition',method)
    stage('FULL_TRAINING','src/worker.py')
    for cond in C.read(C.RUN/'approved_plan.json')['matrix']:
        stage('EVALUATE_'+cond['id'],'evaluate.py','--condition',cond['id'])
    stage('FINAL_REPORT','report.py')
    assert C.read(C.RUN/'evaluation_verification.json')['status']=='PASS'
    assert C.read(C.RUN/'final_results.json')['status']=='COMPLETE'
    C.save(C.RUN/'pipeline_status.json',dict(state='COMPLETE',pid=os.getpid(),utc=C.utc()))


if __name__=='__main__':
    try:main()
    except BaseException:
        C.save(C.RUN/'pipeline_status.json',dict(state='FAILED',pid=os.getpid(),error=traceback.format_exc(),utc=C.utc()))
        raise
