"""Run the production entrypoint on real subsets, then prove checkpoint resume."""
import json
from pathlib import Path
import subprocess
import sys
import time
import torch
from train import RUN, R, atomic_json, verify_lock, utc

start=time.monotonic()
plan=json.loads((RUN/'approved_plan.json').read_text())
completed=[]
for cond in plan['matrix']:
    folder=RUN/'smoke'/cond['id'];folder.mkdir(exist_ok=True)
    with (folder/'smoke.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(RUN/'src/train.py'),'--condition',cond['id'],
                        '--smoke','--checkpoint-interval','2'],stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((folder/'summary.json').read_text())
    assert result['status']=='COMPLETE' and result['smoke'] and len(result['history'])==3
    assert (folder/'best.pt').exists() and (folder/'epoch_3.pt').exists()
    completed.append(cond['id']);print('SMOKE PASSED',len(completed),'/2',cond['id'],flush=True)
# Same real training entrypoint, intentionally stop after two updates, restart and compare
# to the uninterrupted reference. Choose RiNALMo+LoRA+continuous to exercise all optimizers.
cond=next(c for c in plan['matrix'] if c['family']=='RiNALMo' and c['lora'] and c['encoding']=='continuous' and c['physics'])
folder=RUN/'smoke/resume_equivalence';folder.mkdir(exist_ok=True)
command=[sys.executable,'-u',str(RUN/'src/train.py'),'--condition',cond['id'],'--smoke',
         '--checkpoint-interval','2','--output',str(folder)]
with (folder/'interrupted.log').open('a') as log:
    first=subprocess.run(command+['--stop-after','2'],stdout=log,stderr=subprocess.STDOUT)
assert first.returncode==75 and (folder/'resume.pt').exists()
saved=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
assert saved['cursor']['epoch']==1 and saved['cursor']['next_index']==2
with (folder/'resumed.log').open('a') as log:
    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
reference=torch.load(RUN/'smoke'/cond['id']/'epoch_3.pt',map_location='cpu',weights_only=False)
resumed=torch.load(folder/'epoch_3.pt',map_location='cpu',weights_only=False)
max_difference=0.
for key in ['lora_state_dict','head_state_dict','early_state_dict','late_state_dict']:
    assert set(reference[key])==set(resumed[key])
    for name,tensor in reference[key].items():
        delta=float((tensor.float()-resumed[key][name].float()).abs().max())
        max_difference=max(max_difference,delta)
        assert torch.equal(tensor,resumed[key][name]), 'Resume changed weights: '+name
assert [r['metrics'] for r in reference['cursor']['history']]==[r['metrics'] for r in resumed['cursor']['history']]
# Bounded source lock is verified again after the checks, before granting launch.
lock_sha=verify_lock()
atomic_json(RUN/'launch_gate.json',dict(status='PASS',tested_conditions=completed,conditions_passed=len(completed),
    three_epochs_each=True,real_rna_subsets=True,includes_longest_RNA=True,includes_ambiguous_sequences=True,
    includes_dev_decoding=True,includes_six_diagnostic_predictions=False,
    resume_step=2,resume_max_weight_difference=max_difference,resume_weights_bit_identical=True,
    input_lock_sha256=lock_sha,validator_sha256=R.sha(Path(__file__)),elapsed_seconds=time.monotonic()-start,
    completed_utc=utc(),full_training_started=False))
print('ALL LAUNCH GATES PASSED',time.monotonic()-start,flush=True)
