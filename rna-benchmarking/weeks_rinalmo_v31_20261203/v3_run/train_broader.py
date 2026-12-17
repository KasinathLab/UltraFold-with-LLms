"""Train fresh adapters on Broader + Predicted Structures and evaluate with its observation masks."""
import argparse
from collections import defaultdict
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
ARM_A = RELEASE.parent/'george_arm_a_dataset_20261125_v1'
STRICT = RELEASE.parent/'george_v31_20261201'
spec = importlib.util.spec_from_file_location('arm_a_trainer', ARM_A/'training/train_arm_a.py')
arm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(arm)
C, K, P, B, fresh = arm.C, arm.K, arm.P, arm.B, arm.fresh
sys.path.insert(0, str(C.BENCH/'pseudoknot_decode_20261102_v1'))
from v31_eval import score_prediction


class Training(arm.Training):
    def __init__(self, family, route, pilot):
        encoding = 'continuous' if family=='RiNALMo' else 'binary'
        self.smoke = pilot
        self.cond = dict(id=family+'_'+route+'_BROADER_PREDICTED',family=family,route=route,
                         lora=True,encoding=encoding,head_physics=True,direct_physics=True,epochs=3,
                         initialization='fresh_adapters',training_direct_physics=route==arm.ROUTES[1],
                         prediction_direct_physics=True,decoder='greedy_crossing')
        self.output = C.RUN/('pilots' if pilot else 'conditions')/family/route
        self.output.mkdir(parents=True,exist_ok=True)
        self.lockfile = (self.output/'process.lock').open('a')
        fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)

        gate_path = HERE/'training_inputs.json'
        gate = json.loads(gate_path.read_text())
        assert gate['status']=='PASS'
        self.cache_roots = {'arm_a':ARM_A/'cache','v31':STRICT/'cache','broader':RELEASE/'cache'}
        assert all(C.sha(path/'engine.json')==gate['feature_engine_sha256'] for path in self.cache_roots.values())
        self.physics_manifest_sha = C.sha(gate_path)
        digest = hashlib.sha256()
        for path in (Path(__file__),HERE/'v31_eval.py',ARM_A/'training/train_arm_a.py',
                     HERE/'train.slurm',HERE/'runtime_boot.py',Path(os.environ['SPYDER_RUNTIME_RECEIPT'])):
            digest.update(path.read_bytes())
        self.lock_sha = digest.hexdigest()+':'+self.physics_manifest_sha
        self.entries = gate['entries']
        self.test_exclusions = gate['excluded']['test']
        self.data = {}
        by_split = defaultdict(list)
        for split in ('train',) if pilot else ('train','validation','test'):
            path = STRICT/'19_training_v3_1/data/test.jsonl.gz' if split=='test' else RELEASE/f'{split}.jsonl.gz'
            assert C.sha(path)==gate['labels_sha256'][split]
            with gzip.open(path,'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    rid = row['id']
                    if pilot and rid not in gate['pilot_ids']:
                        continue
                    if split != 'test' and rid in gate['excluded'].get(split,{}):
                        continue
                    assert rid not in self.data and row['split']==split
                    self.data[rid] = row
                    by_split[split].append(rid)
        self.train_ids = by_split['train']
        self.dev_ids = by_split['validation']
        self.test_ids = by_split['test']
        if pilot:
            lengths = sorted(self.data[rid]['length'] for rid in self.train_ids)
            assert len(lengths)==2 and lengths[0]<=1022<lengths[1]
        else:
            assert len(self.train_ids)==gate['splits']['train']['usable']
            assert len(self.dev_ids)==gate['splits']['validation']['usable']
            assert len(self.test_ids)==gate['splits']['test']['dataset_rows']

        seed=20260912 if family=='RiNALMo' else 20260914
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(4)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cuda.matmul.allow_tf32=True
        self.orders={}
        for epoch in range(1,4):
            order=sorted(self.train_ids)
            random.Random(seed+epoch).shuffle(order)
            self.orders[epoch]=order
        self.pred=P.Predictor(family,True)
        self.pred.enable_long_checkpointing()
        K.load()
        self.head,self.early,self.late=self.pred.build_heads(True,encoding)
        assert all(not bool(torch.count_nonzero(param)) for name,param in self.pred.backbone.named_parameters() if 'lora_B' in name)
        assert not torch.count_nonzero(self.early.conv2.weight) and not torch.count_nonzero(self.late.fc2.weight)
        self.groups=self.pred.trainable_groups(self.head,self.early,self.late)
        self.params=[p for group in self.groups for p in group['params']]
        self.optimizer=torch.optim.AdamW(self.groups,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        self.cursor=dict(epoch=1,next_index=0,loss_sum=0.,loss_count=0,train_seconds=0.,history=[])
        self.started=time.monotonic()
        self.current_id=None
        self.checked_cache=set()
        self.resume_checkpoint()
        C.save(self.output/'model_contract.json',dict(condition=self.cond,device=torch.cuda.get_device_name(0),
            lock_sha256=self.lock_sha,seed=seed,train=len(self.train_ids),validation=len(self.dev_ids),test=len(self.test_ids),
            selection='Mean of whole-structure macro-F1 in validation RNAs with and without reference pseudoknots',
            loss='Existing window-masked BCE with positive weight 50', epoch_order_sha256={
                epoch:hashlib.sha256('\n'.join(order).encode()).hexdigest() for epoch,order in self.orders.items()}))

    def inputs(self,rid):
        location,expected = self.entries[rid]
        root = self.cache_roots[location]
        if rid not in self.checked_cache:
            assert C.sha(root/'inputs'/rid[4:6]/(rid+'.npz'))==expected, rid
            self.checked_cache.add(rid)
        raw,valid,physics = arm.load_example(self.data[rid],root)
        signal,valid = P.encode_signal(raw[:,0],valid,self.cond['encoding'])
        return signal,valid,physics

    def evaluate_weeks(self):
        # The shared epoch driver calls this after restoring the validation winner.
        final = self.output/'held_out_test.json'
        if final.exists():
            assert C.read(final)['lock_sha256']==self.lock_sha
            return
        partial = self.output/'held_out_test.partial.json'
        records = C.read(partial) if partial.exists() else []
        assert [r['id'] for r in records]==self.test_ids[:len(records)]
        for module in (self.head,self.early,self.late):
            module.eval()
        with torch.no_grad():
            for rid in self.test_ids[len(records):]:
                row = self.data[rid]
                if rid in self.test_exclusions:
                    result = {'kind':self.test_exclusions[rid]}
                else:
                    signal,valid,physics = self.inputs(rid)
                    probability = B.predict_probabilities(self.pred,self.head,self.early,self.late,
                        row['sequence'],signal,valid,physics,True,True)
                    result = score_prediction(row,probability)
                records.append(dict(id=rid,test_set=row['test_set'],**result))
                if len(records)%20==0 or fresh.STOP:
                    C.save(partial,records)
                if fresh.STOP:
                    # Keep the final training optimizer checkpoint. The test
                    # uses selected model weights with optimizer restoration off.
                    raise SystemExit(75)
        sets = {}
        for test_set in ('T1','T2'):
            rows = [r for r in records if r['test_set']==test_set]
            paired = [r for r in rows if r['kind']=='paired_reference']
            with_crossings = [r['crossing_pair_f1'] for r in paired if r['crossing_pair_f1'] is not None]
            empty = [r for r in rows if r['kind']=='empty_reference']
            sets[test_set] = dict(rows=len(rows),paired=len(paired),
                paired_macro_f1=float(np.mean([r['f1'] for r in paired])) if paired else None,
                crossing_reference_rows=len(with_crossings),
                crossing_pair_f1=float(np.mean(with_crossings)) if with_crossings else None,
                empty_reference=len(empty),correctly_empty=sum(r['correctly_empty'] for r in empty),
                unsupported_bases=sum(r['kind']=='unsupported_bases' for r in rows),
                unscorable=sum(r['kind']=='unscorable' for r in rows))
        C.save(final,dict(lock_sha256=self.lock_sha,test_sets=sets,records=records))
        partial.unlink(missing_ok=True)


def claim(family, route):
    # A run keeps its first platform across restarts. Do not mix checkpoint runtimes.
    folder = HERE/'owners'
    folder.mkdir(exist_ok=True)
    path = folder/f'{family}-{route}.json'
    owner = os.environ['SPYDER_PLATFORM']
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.is_file():
            previous = json.loads(path.read_text())
            if previous['platform'] != owner:
                print('Skipping duplicate. Owner:', previous['platform'],flush=True)
                return False
        else:
            C.save(path,dict(platform=owner,job=os.environ.get('SLURM_JOB_ID'),utc=C.utc()))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family',required=True,choices=('RiNALMo','DGRNA'))
    parser.add_argument('--route',required=True,choices=arm.ROUTES)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,fresh.stopping)
    torch.cuda.init()
    assert torch.cuda.is_bf16_supported()
    if args.family=='DGRNA':
        import flash_attn
        assert flash_attn._spyder_deterministic_backward
    if not args.pilot:
        path=C.RUN/'pilots'/args.family/args.route/'pilot_pass.json'
        receipt=C.read(path)
        assert receipt['status']=='PASS' and receipt['resume_replay']=='bit-identical'
        assert receipt['cache_receipt_sha256']==C.sha(HERE/'training_inputs.json')
    trainer = Training(args.family,args.route,args.pilot)
    if args.pilot:
        trainer.pilot()
    else:
        assert receipt['condition']==trainer.cond
        if claim(args.family,args.route):
            trainer.run()


if __name__=='__main__':
    main()
