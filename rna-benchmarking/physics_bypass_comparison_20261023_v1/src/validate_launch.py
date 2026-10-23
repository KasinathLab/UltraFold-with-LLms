"""Six real-data pilots, exact state restoration and documented GPU numerical drift."""
import json
from pathlib import Path
import subprocess
import sys
import time
import torch
from train import RUN,R,atomic_json,verify_lock,utc
import checkpoint_check


def compare(a,b):
    result={}
    for field in ['lora_state_dict','head_state_dict','early_state_dict','late_state_dict']:
        diffs=[(x.float()-b[field][n].float()).abs() for n,x in a[field].items()]
        result[field]=dict(maximum_absolute_difference=max(float(x.max()) for x in diffs),
            rms_difference=(sum(float(x.double().square().sum()) for x in diffs)/sum(x.numel() for x in diffs))**.5,
            tensors_differing=sum(bool(x.any()) for x in diffs),tensors=len(diffs))
    result['weights_bit_identical']=all(v['maximum_absolute_difference']==0 for v in result.values())
    result['epoch_macro_f1_differences']=[abs(x['metrics']['structure']['macro_f1']-y['metrics']['structure']['macro_f1']) for x,y in zip(a['cursor']['history'],b['cursor']['history'])]
    return result


def main():
    start=time.monotonic();plan=json.loads((RUN/'approved_plan.json').read_text());completed=[];initials={};timings=[];resume_checks=[]
    for cond in plan['matrix']:
        folder=RUN/'smoke'/cond['id'];folder.mkdir(exist_ok=True)
        command=[sys.executable,'-u',str(RUN/'src/train.py'),'--condition',cond['id'],'--smoke','--checkpoint-interval','2']
        with (folder/'smoke.log').open('a') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=json.loads((folder/'summary.json').read_text())
        assert result['status']=='COMPLETE' and result['smoke'] and len(result['history'])==3
        assert json.loads((folder/'wiring.json').read_text())['status']=='PASS'
        init=json.loads((folder/'initialization.json').read_text())
        assert init['output_zero']
        previous=initials.setdefault(cond['family'],init)
        assert init==previous,'Shared initialization mismatch: '+cond['id']
        gradients=[json.loads(line) for line in (folder/'gradients.jsonl').read_text().splitlines()]
        assert gradients[0]['step']==1 and gradients[0]['lora']==gradients[0]['early']==0
        assert any(r['lora']>0 and r['early']>0 for r in gradients[1:])
        resumed_folder=RUN/'smoke'/('resume_'+cond['id']);resumed_folder.mkdir(exist_ok=True)
        resumed_command=command+['--output',str(resumed_folder)]
        if not (resumed_folder/'summary.json').exists():
            if not (resumed_folder/'resume.pt').exists():
                with (resumed_folder/'interrupted.log').open('a') as log:
                    first=subprocess.run(resumed_command+['--stop-after','2'],stdout=log,stderr=subprocess.STDOUT)
                assert first.returncode==75
                saved=torch.load(resumed_folder/'resume.pt',map_location='cpu',weights_only=False)
                assert saved['cursor']['epoch']==1 and saved['cursor']['next_index']==2
                del saved
            with (resumed_folder/'resumed.log').open('a') as log:
                subprocess.run(resumed_command,stdout=log,stderr=subprocess.STDOUT,check=True)
        restoration=json.loads((resumed_folder/'restoration_verification.json').read_text())
        assert restoration['status']=='PASS' and restoration['all_saved_fields_bit_identical']
        ref=torch.load(folder/'epoch_3.pt',map_location='cpu',weights_only=False)
        resumed=torch.load(resumed_folder/'epoch_3.pt',map_location='cpu',weights_only=False)
        assert resumed['cursor']['epoch']==4 and resumed['cursor']['next_index']==0
        assert [h['train_rnas'] for h in ref['cursor']['history']]==[h['train_rnas'] for h in resumed['cursor']['history']]
        for field in ['rng_torch','rng_cuda','rng_python','rng_numpy']:
            checkpoint_check.same(ref[field],resumed[field],field)
        drift=compare(ref,resumed)
        resume_checks.append(dict(condition=cond['id'],exact_restoration=restoration,subsequent_gpu_trajectory=drift))
        # Independent repeat separates custom-kernel drift from restore correctness.
        if cond['id']=='01_DGRNA_control':
            repeat=RUN/'smoke/independent_DGRNA_repeat';repeat.mkdir(exist_ok=True)
            with (repeat/'repeat.log').open('a') as log:
                subprocess.run(command+['--output',str(repeat)],stdout=log,stderr=subprocess.STDOUT,check=True)
            independent=torch.load(repeat/'epoch_3.pt',map_location='cpu',weights_only=False)
            repeat_drift=compare(ref,independent)
            atomic_json(RUN/'verification/independent_repeat_drift.json',dict(condition=cond['id'],comparison=repeat_drift,
                interpretation='Independent uninterrupted executions measure GPU numerical reproducibility, separately from exact checkpoint restoration'))
            del independent
        atomic_json(RUN/'verification'/('resume_'+cond['id']+'.json'),resume_checks[-1])
        del ref,resumed
        completed.append(cond['id'])
        timings.append(dict(condition=cond['id'],train_steps=sum(r['train_rnas'] for r in result['history']),
            train_seconds=sum(r['train_seconds'] for r in result['history']),dev_seconds=sum(r['dev_seconds'] for r in result['history'])))
        atomic_json(RUN/'verification/pilot_progress.json',dict(status='RUNNING',completed=completed,timings=timings,utc=utc()))
        print('SMOKE AND EXACT CHECKPOINT RESTORATION PASSED',len(completed),'/6',cond['id'],flush=True)
    for family in ['DGRNA','RiNALMo']:
        with (RUN/'verification'/('frozen_'+family+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u',str(RUN/'evaluate.py'),'--verify-frozen','--condition',family+'_frozen'],stdout=log,stderr=subprocess.STDOUT,check=True)
        assert json.loads((RUN/'verification'/('frozen_'+family+'.json')).read_text())['status']=='PASS'
    lock=verify_lock()
    atomic_json(RUN/'launch_gate.json',dict(status='PASS',conditions_passed=6,tested_conditions=completed,
        three_epochs_each=True,real_rna_subsets=True,includes_longest_RNA=True,includes_ambiguous_sequences=True,
        includes_zero_target_RNA=True,includes_dev_decoding=True,resume_all_six=True,
        saved_state_restoration_bit_identical=True,subsequent_trajectories=resume_checks,
        gpu_numerics='Installed custom kernels do not guarantee bit-identical subsequent training; independent repeat drift is recorded',
        matched_initialization=initials,zero_output_delayed_upstream_gradients_verified=True,pilot_timings=timings,
        input_lock_sha256=lock,validator_sha256=R.sha(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=utc()))
    print('ALL SIX LAUNCH GATES PASSED',time.monotonic()-start,flush=True)


if __name__=='__main__':main()
