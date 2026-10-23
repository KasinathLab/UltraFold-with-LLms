"""One locked condition, atomic optimizer checkpoints, and corrected dev selection."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import traceback

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import rnet_common as R

RUN = Path(__file__).resolve().parent.parent
BENCH = RUN.parent
PRE = BENCH / 'rnet_preflight_20261002_v1'
R.ROOT, R.BENCH = PRE, BENCH
R.REPO = PRE / 'rnet-inference'
R.ARCH = R.REPO / 'RibonanzaNet'
R.WEIGHTS = R.REPO / 'RibonanzaNet-Weights/RibonanzaNet.pt'
import rnet_pipeline as P
import locked_decoder as D
import bypass as B

STOP = False
def request_stop(signum, frame):
    global STOP
    STOP = True

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def atomic_json(path, content):
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as f:
        json.dump(content, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)

def atomic_checkpoint(path, payload, previous=False):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    if previous and path.exists():
        os.replace(path, path.with_name('resume_previous.pt'))
    os.replace(temporary, path)

def verify_lock():
    lock = json.loads((RUN/'input_lock.json').read_text())
    for path, expected in lock['files'].items():
        assert R.sha(Path(path)) == expected, 'Locked input changed: '+path
    return R.sha(RUN/'input_lock.json')

def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))

def pair_metrics(pred, gold):
    tp, fp, fn = len(pred & gold), len(pred-gold), len(gold-pred)
    precision = tp/(tp+fp) if tp+fp else float(not gold)
    recall = tp/(tp+fn) if tp+fn else 1.
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)

def state_cpu(module):
    return {n:p.detach().cpu().clone() for n,p in module.state_dict().items()} if module is not None else None

class Training:
    def __init__(self, cond, output, smoke=False):
        self.cond, self.output, self.smoke = cond, output, smoke
        output.mkdir(parents=True, exist_ok=True)
        self.lockfile = (output/'process.lock').open('a')
        fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock_sha = verify_lock()
        seed = 20260914 if cond['family']=='DGRNA' else 20260912
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_num_threads(4)
        full, ids = R.dataset()
        # The historical structure-derived reactivity field is deliberately absent.
        self.data = {rid:dict(sequence=full[rid]['sequence'], pairs=full[rid]['pairs']) for _,rid in ids}
        self.train_ids = [rid for split,rid in ids if split=='train']
        self.dev_ids = [rid for split,rid in ids if split=='dev']
        train_set = set(self.train_ids)
        self.orders = {}
        for epoch in range(1,4):
            rows = read_rows(BENCH/f'prompt fourteen/run_20260827_071151/full_run/epoch_orders/epoch_{epoch}.tsv')
            order = [r['rna_id'] for r in rows if r['rna_id'] in train_set]
            assert len(order)==33356 and len(set(order))==33356 and set(order)==train_set
            self.orders[epoch] = order
        self.cache_rows = {r['rna_id']:r for r in read_rows(PRE/'matched_rnet_cache/per_rna_manifest.tsv')}
        physics_manifest = RUN / ('inputs/pilot_bpp_manifest.tsv' if smoke else 'physics_manifest.tsv')
        self.physics_manifest_sha = R.sha(physics_manifest)
        if not smoke:
            physics_verification = json.loads((RUN/'physics_verification.json').read_text())
            assert physics_verification['status']=='PASS' and physics_verification['rows']==35112
            assert physics_verification['manifest_sha256']==self.physics_manifest_sha
        self.bpp_rows = {r['rna_id']:r for r in read_rows(physics_manifest)}
        self.signals = {}; self.checked_bpp = set()
        if smoke:
            smoke_ids = json.loads((RUN/'inputs/smoke_ids.json').read_text())
            self.orders = {epoch:smoke_ids['train'] for epoch in range(1,4)}
            self.dev_ids = smoke_ids['dev']
        self.pred = P.Predictor(cond['family'], cond['lora'])
        self.pred.enable_long_checkpointing()
        self.head, self.early, self.late = B.initialize(self.pred, cond, BENCH)
        initial = BENCH/('professor unified dgrna rinalmo/dgrna' if cond['family']=='DGRNA' else 'rinalmo professor 6way repair')
        if cond['family']=='DGRNA':
            self.load_lora(torch.load(initial/'INIT_LORA.pt', map_location='cpu', weights_only=True))
        assert all(not p.requires_grad for name,p in self.pred.backbone.named_parameters() if 'lora_' not in name)
        if self.early is not None:
            assert torch.count_nonzero(self.early.conv2.weight)==0 and torch.count_nonzero(self.late.fc2.weight)==0
        if cond['family']=='RiNALMo':
            assert sum(p.numel() for n,p in self.pred.backbone.named_parameters() if 'lora_' in n)==5406720
        atomic_json(output/'initialization.json', B.fingerprint(self.pred,self.head,self.early,self.late,cond))
        self.groups = self.pred.trainable_groups(self.head, self.early, self.late)
        self.params = [p for g in self.groups for p in g['params']]
        self.optimizer = torch.optim.AdamW(self.groups, betas=(.9,.999), eps=1e-8, weight_decay=.01)
        self.cursor = dict(epoch=1,next_index=0,loss_sum=0.,loss_count=0,train_seconds=0.,history=[])
        self.started = time.monotonic()
        self.current_id = None
        for candidate in [output/'resume.pt', output/'resume_previous.pt']:
            if not candidate.exists():
                continue
            try:
                checkpoint = torch.load(candidate,map_location='cpu',weights_only=False)
                assert checkpoint['lock_sha256']==self.lock_sha and checkpoint['condition']==cond and checkpoint['smoke']==smoke
                self.restore(checkpoint)
                import checkpoint_check
                checkpoint_check.verify(self,checkpoint)
                print('RESTORED',candidate,self.cursor['epoch'],self.cursor['next_index'],flush=True)
                break
            except Exception:
                print('CHECKPOINT LOAD FAILED',candidate,traceback.format_exc(),flush=True)
                if candidate.name=='resume_previous.pt' or not (output/'resume_previous.pt').exists():
                    raise
        atomic_json(output/'model_contract.json',dict(condition=cond,smoke=smoke,lock_sha256=self.lock_sha,
                    trainable_parameters=sum(p.numel() for p in self.params),
                    trainable_names=[n for n,p in self.pred.backbone.named_parameters() if p.requires_grad],
                    frozen_backbone_eval=not self.pred.backbone.training,
                    token_dropout=False,checkpointing='RiNALMo eval layers at token length >600',
                    target_signal='Cached RNet column-0 2A3 only; original proxy is excluded',
                    physics='RNAstructure + numeric RNet 2A3',physics_manifest_sha256=self.physics_manifest_sha))

    def load_lora(self, state):
        current = {n:p for n,p in self.pred.backbone.named_parameters() if 'lora_' in n}
        assert set(state)==set(current)
        with torch.no_grad():
            for n,t in state.items():
                current[n].copy_(t)

    def payload(self):
        return dict(schema=2,condition=self.cond,smoke=self.smoke,lock_sha256=self.lock_sha,
            physics_manifest_sha256=self.physics_manifest_sha,cursor=dict(self.cursor),
            lora_state_dict={n:p.detach().cpu().clone() for n,p in self.pred.backbone.named_parameters() if 'lora_' in n},
            head_state_dict=state_cpu(self.head),early_state_dict=state_cpu(self.early),late_state_dict=state_cpu(self.late),
            optimizer_state_dict=self.optimizer.state_dict(),rng_python=random.getstate(),rng_numpy=np.random.get_state(),
            rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all())

    def restore(self, checkpoint, optimizer=True):
        assert checkpoint['physics_manifest_sha256']==self.physics_manifest_sha, 'Physics identity changed'
        self.load_lora(checkpoint['lora_state_dict'])
        for mod,key in [(self.head,'head_state_dict'),(self.early,'early_state_dict'),(self.late,'late_state_dict')]:
            if mod is not None:
                mod.load_state_dict(checkpoint[key])
        if optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.cursor = checkpoint['cursor']
            random.setstate(checkpoint['rng_python']); np.random.set_state(checkpoint['rng_numpy'])
            torch.set_rng_state(checkpoint['rng_torch']); torch.cuda.set_rng_state_all(checkpoint['rng_cuda'])

    def save(self):
        atomic_checkpoint(self.output/'resume.pt',self.payload(),previous=True)

    def progress(self, phase, **details):
        payload = dict(state=phase,condition=self.cond['id'],pid=os.getpid(),utc=utc(),smoke=self.smoke,
                       epoch=self.cursor['epoch'],step=self.cursor['next_index'],
                       epoch_steps=len(self.orders[min(self.cursor['epoch'],3)]),
                       loss_mean=self.cursor['loss_sum']/max(1,self.cursor['loss_count']),
                       current_rna=self.current_id,history=self.cursor['history'],**details)
        atomic_json(self.output/'progress.json',payload)
        print(json.dumps(payload),flush=True)

    def get_signal(self, rid):
        if rid not in self.signals:
            row = self.cache_rows[rid]
            raw,valid = Path(row['profile_path']),Path(row['validity_path'])
            assert R.sha(raw)==row['profile_sha256'] and R.sha(valid)==row['validity_sha256']
            signal,mask = P.encode_signal(np.load(raw)[:,0],np.load(valid),self.cond['encoding'])
            assert len(signal)==len(self.data[rid]['sequence'])
            self.signals[rid]=(signal,mask)
        return self.signals[rid]

    def get_bpp(self, rid):
        if not (self.cond['head_physics'] or self.cond['direct_physics']):
            return None
        row = self.bpp_rows[rid]; path=Path(row['bpp_path'])
        if rid not in self.checked_bpp:
            assert R.sha(path)==row['bpp_sha256'], 'BPP changed: '+rid
            self.checked_bpp.add(rid)
        bpp=np.load(path); L=len(self.data[rid]['sequence'])
        assert bpp.shape==(L,L) and np.isfinite(bpp).all()
        return torch.from_numpy(bpp).cuda().float()

    def forward(self, rid):
        self.current_id = rid
        seq = self.data[rid]['sequence']; s,v=self.get_signal(rid)
        bpp = self.get_bpp(rid)
        neural = self.pred.forward(seq,s,v,bpp if self.cond['head_physics'] else None,self.head,self.early,self.late)
        return B.fuse_logits(neural, bpp, self.cond['direct_physics'])

    def train_step(self, rid, global_step):
        for group in self.optimizer.param_groups:
            base=5e-5 if group['role']=='lora' else 1e-4
            warm=self.cond['family']=='DGRNA' or group['role']=='lora'
            group['lr']=base*min(1.,global_step/500.) if warm else base
        self.optimizer.zero_grad(set_to_none=True)
        logits=self.forward(rid); L=logits.shape[0]
        gold=torch.zeros(L,L,device='cuda',dtype=torch.float32)
        for i,j in self.data[rid]['pairs']:
            if j-i>=4:
                gold[i,j]=1.
        mask=torch.triu(torch.ones(L,L,device='cuda',dtype=torch.bool),diagonal=4)
        assert mask.any() and torch.isfinite(logits).all(), 'Invalid training logits: '+rid
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],gold[mask])
        assert torch.isfinite(loss), 'Nonfinite loss: '+rid
        loss.backward()
        if self.smoke:
            assert all(p.grad is None for n,p in self.pred.backbone.named_parameters() if 'lora_' not in n)
            gradients = dict(step=global_step, rna_id=rid,
                output=float(self.head.out.weight.grad.norm()),
                lora=max(float(p.grad.norm()) for n,p in self.pred.backbone.named_parameters() if 'lora_' in n and p.grad is not None),
                early=float(self.early.conv2.weight.grad.norm()),
                late=float(self.late.fc2.weight.grad.norm()))
            assert gradients['output'] > 0
            if global_step == 1:
                assert gradients['lora'] == gradients['early'] == 0
            elif self.get_signal(rid)[1].any():
                assert gradients['lora'] > 0 and gradients['early'] > 0
            with (self.output/'gradients.jsonl').open('a') as stream:
                stream.write(json.dumps(gradients)+'\n')
        norm=torch.nn.utils.clip_grad_norm_(self.params,1.)
        assert torch.isfinite(norm), 'Nonfinite gradient: '+rid
        self.optimizer.step()
        return float(loss.detach())

    def evaluate(self, ids, label):
        for mod in [self.head,self.early,self.late]:
            if mod is not None:
                mod.eval()
        records=[]; started=time.monotonic()
        with torch.no_grad():
            for index,rid in enumerate(ids,1):
                logits=self.forward(rid)
                assert torch.isfinite(logits).all(), 'Invalid evaluation logits: '+rid
                cm=torch.sigmoid(logits).float().cpu().numpy()
                structural=D.pairs_deployed(cm,tau=.5,dp_maxlen=600,min_sep=4)
                contacts=D.pairs_threshold(cm,tau=.5,min_sep=4)
                L=len(self.data[rid]['sequence']); endpoints=[i for pair in structural for i in pair]
                assert len(endpoints)==len(set(endpoints)) and all(0<=i<j<L and j-i>=4 for i,j in structural)
                gold={(i,j) for i,j in self.data[rid]['pairs'] if j-i>=4}
                records.append(dict(rna_id=rid,length=L,structure=pair_metrics(structural,gold),
                                    contact=pair_metrics(contacts,gold),pairs=[list(p) for p in sorted(structural)]))
                if index%100==0:
                    self.progress('EVALUATING',panel=label,evaluated=index,evaluation_total=len(ids))
                if STOP:
                    self.save(); self.progress('STOPPED_RESTARTABLE'); raise SystemExit(75)
        aggregate={}
        for decoder in ['structure','contact']:
            tp=sum(r[decoder]['tp'] for r in records); fp=sum(r[decoder]['fp'] for r in records); fn=sum(r[decoder]['fn'] for r in records)
            aggregate[decoder]=dict(macro_f1=float(np.mean([r[decoder]['f1'] for r in records])),
                micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,tp=tp,fp=fp,fn=fn,n_rnas=len(records))
        atomic_json(self.output/(label+'.json'),dict(metrics=aggregate,records=records,elapsed_seconds=time.monotonic()-started))
        return aggregate,time.monotonic()-started

    def run(self, stop_after=0, checkpoint_interval=1000):
        invocation_steps=0
        if self.smoke and self.cursor['epoch']==1 and self.cursor['next_index']==0:
            import verify_wiring
            verify_wiring.real_model(self)

        while self.cursor['epoch']<=3:
            epoch=self.cursor['epoch']; order=self.orders[epoch]
            for mod in [self.head,self.early,self.late]:
                if mod is not None:
                    mod.train()
            assert not self.pred.backbone.training
            torch.cuda.reset_peak_memory_stats(); self.progress('TRAINING')
            epoch_start=time.monotonic(); previous_seconds=self.cursor['train_seconds']
            for index in range(self.cursor['next_index'],len(order)):
                start=time.monotonic()
                loss=self.train_step(order[index],(epoch-1)*len(order)+index+1)
                self.cursor['loss_sum']+=loss; self.cursor['loss_count']+=1
                self.cursor['next_index']=index+1
                self.cursor['train_seconds']=previous_seconds+time.monotonic()-epoch_start
                invocation_steps+=1
                if (index+1)%100==0 or self.smoke or index==0:
                    self.progress('TRAINING',last_loss=loss,last_step_seconds=time.monotonic()-start,
                                  peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
                if (index+1)%checkpoint_interval==0:
                    self.save()
                if STOP or (stop_after and invocation_steps>=stop_after):
                    self.save(); self.progress('STOPPED_RESTARTABLE'); raise SystemExit(75)
            assert self.cursor['loss_count']==len(order), 'Training count mismatch'
            self.save(); self.progress('EVALUATING',panel='matched_dev')
            metrics,eval_seconds=self.evaluate(self.dev_ids,f'epoch_{epoch}_dev')
            history=dict(epoch=epoch,train_rnas=len(order),train_mean_loss=self.cursor['loss_sum']/len(order),
                         train_seconds=self.cursor['train_seconds'],dev_seconds=eval_seconds,metrics=metrics,
                         peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
            self.cursor['history'].append(history)
            self.cursor.update(epoch=epoch+1,next_index=0,loss_sum=0.,loss_count=0,train_seconds=0.)
            atomic_checkpoint(self.output/f'epoch_{epoch}.pt',self.payload())
            self.save()
            self.progress('EPOCH_COMPLETE',completed_epoch=epoch,dev_structure_macro_f1=metrics['structure']['macro_f1'])
        assert len(self.cursor['history'])==3
        best=max(self.cursor['history'],key=lambda row:row['metrics']['structure']['macro_f1'])
        source=self.output/f"epoch_{best['epoch']}.pt"; temporary=self.output/'best.tmp'
        shutil.copyfile(source,temporary); os.replace(temporary,self.output/'best.pt')
        checkpoint=torch.load(self.output/'best.pt',map_location='cpu',weights_only=False)
        self.restore(checkpoint,optimizer=False)
        result=dict(status='COMPLETE',condition=self.cond,smoke=self.smoke,lock_sha256=self.lock_sha,
            best_epoch=best['epoch'],best_dev_macro_f1=best['metrics']['structure']['macro_f1'],history=self.cursor['history'],
            best_checkpoint_sha256=R.sha(self.output/'best.pt'),
            physics_manifest_sha256=self.physics_manifest_sha,
            physics='RNAstructure with cached RNet column-0 numeric SHAPE; no structure-derived signal',
            train_rnas_per_epoch=len(self.orders[1]),dev_rnas=len(self.dev_ids),finished_utc=utc())
        atomic_json(self.output/'summary.json',result); self.progress('COMPLETE')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--condition',required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--stop-after',type=int,default=0)
    parser.add_argument('--checkpoint-interval',type=int,default=1000)
    args=parser.parse_args()
    assert args.smoke or (not args.stop_after and args.output is None and args.checkpoint_interval==1000)
    plan=json.loads((RUN/'approved_plan.json').read_text())
    cond=next(c for c in plan['matrix'] if c['id']==args.condition)
    output=args.output or RUN/('smoke' if args.smoke else 'conditions')/cond['id']
    if not args.smoke:
        gate=json.loads((RUN/'launch_gate.json').read_text())
        assert gate['status']=='PASS' and gate['input_lock_sha256']==R.sha(RUN/'input_lock.json')
    signal.signal(signal.SIGTERM,request_stop); signal.signal(signal.SIGINT,request_stop)
    trainer=None
    try:
        trainer=Training(cond,output,args.smoke)
        trainer.run(args.stop_after,args.checkpoint_interval)
    except Exception as exc:
        atomic_json(output/'failure.json',dict(state='FAILED',utc=utc(),error=repr(exc),traceback=traceback.format_exc(),
                    current_rna=trainer.current_id if trainer is not None else None))
        raise

if __name__=='__main__':
    main()
