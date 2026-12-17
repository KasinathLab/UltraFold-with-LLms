"""Matched warm-start trial for specificity and recovery of crossing pairs."""
import argparse
import copy
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import time

from pk_audit import atomic, group_half, metrics, rows
from pk_select import load, summarize
from pk_weight import intervals, SBATCH

ANALYSIS = "analysis/pk_matched_training_v2"
ROUTE = "output_after_training"
HISTORY = (4096, 8192, 12288)
SEED = 20261205
MODES = ("control", "crossing")


def digest_order(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def order_train(panel):
    pos = [r["id"] for r in panel if probing(r) and r["has_pk"] and r["pk_visible_to_window_loss"]]
    neg = [r["id"] for r in panel if probing(r) and not r["has_pk"]]
    rng = random.Random(SEED)
    chosen = sorted(pos) + rng.sample(sorted(neg),4096)
    selected = set(chosen)
    chosen += rng.sample(sorted(r["id"] for r in panel if r["id"] not in selected),HISTORY[-1]-len(chosen))
    rng.shuffle(chosen)
    assert len(set(chosen))==HISTORY[-1]
    return chosen, len(pos)


def probing(row):
    return row["evidence_type"]=="2_probing_model" and "0" not in row.get("label_mask","")


def crossing_mask(size,pairs):
    """Mark upper-triangle pairs that interleave an observed reference pair."""
    import numpy as np
    delta=np.zeros((size+1,size+1),dtype=np.int32)
    for i,j in pairs:
        for a,b,c,d in ((0,i,i+1,j),(i+1,j,j+1,size)):
            delta[a,c]+=1
            delta[b,d]+=1
            delta[a,d]-=1
            delta[b,c]-=1
    return delta.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)[:-1,:-1]>0


def train(args):
    import numpy as np
    import torch
    from torch.nn import functional as F
    import train_broader as trial
    C, B, P, fresh=trial.C,trial.B,trial.P,trial.fresh
    root=trial.RELEASE
    output=root/ANALYSIS/("pilots" if args.stage=="pilot" else "runs")/args.arm
    output.mkdir(parents=True,exist_ok=True)
    process=(output/"process.lock").open("a")
    fcntl.flock(process,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGUSR1,signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,fresh.stopping)
    gate_path=trial.HERE/"training_inputs.json"
    gate=C.read(gate_path)
    assert gate["status"]=="PASS"
    train_path,val_path=root/"train.jsonl.gz",root/"validation.jsonl.gz"
    assert C.sha(train_path)==gate["labels_sha256"]["train"] and C.sha(val_path)==gate["labels_sha256"]["validation"]
    train_rows=list(rows(train_path))
    validation=list(rows(val_path))
    order,positive_count=order_train(train_rows)
    assert len(train_rows)==112833 and positive_count==823
    cal=[r["id"] for r in validation if group_half(r["split_group"])==0]
    conf=[r["id"] for r in validation if group_half(r["split_group"])==1]
    assert (len(cal),len(conf))==(3124,2818)
    source=root/"runs/blanca/conditions/RiNALMo"/ROUTE
    initial=source/"epoch_3.pt"
    initial_hash=C.sha(initial)
    assert C.read(source/"summary.json")["best_checkpoint_sha256"]==initial_hash
    order_hash=digest_order(order)
    contract=dict(initial_sha=initial_hash, order_sha=order_hash,gate_sha=C.sha(gate_path),
                  code_sha=C.sha(Path(__file__)),arm=args.arm,seed=SEED,steps=len(order),
                  positive_aux_examples=positive_count,weights=dict(crossing_positive=.05,nested_negative=.10)
                  if args.arm=="crossing" else None)
    contract_path=output/"trial_contract.json"
    if contract_path.exists():
        assert C.read(contract_path)==contract
    else:
        atomic(contract_path,contract)
    lock_sha=hashlib.sha256(json.dumps(contract,sort_keys=True).encode()).hexdigest()

    class Trainer(trial.Training):
        def __init__(self):
            self.output=output
            self.smoke=args.stage=="pilot"
            self.cond=dict(id="RiNALMo_matched_"+args.arm,family="RiNALMo",route=ROUTE,
                           lora=True,encoding="continuous",head_physics=True,direct_physics=True,
                           prediction_direct_physics=True,training_direct_physics=False)
            self.physics_manifest_sha=contract["gate_sha"]
            self.lock_sha=lock_sha
            self.data={r["id"]:r for r in train_rows+validation}
            self.entries=gate["entries"]
            self.cache_roots={"arm_a":trial.ARM_A/"cache","v31":trial.STRICT/"cache","broader":root/"cache"}
            assert all(C.sha(p/"engine.json")==gate["feature_engine_sha256"] for p in self.cache_roots.values())
            self.checked_cache=set()
            self.current_id=None
            self.started=time.monotonic()
            self.orders={1:order}
            self.cursor=dict(epoch=1,next_index=0,loss_sum=0.,loss_count=0,train_seconds=0.,history=[])
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            torch.set_num_threads(4)
            torch.backends.cudnn.deterministic=True
            torch.backends.cudnn.benchmark=False
            torch.backends.cuda.matmul.allow_tf32=True
            torch.use_deterministic_algorithms(True)
            self.pred=P.Predictor("RiNALMo",True)
            self.pred.enable_long_checkpointing()
            self.head,self.early,self.late=self.pred.build_heads(True,"continuous")
            self.modules=(self.head,self.early,self.late)
            self.groups=self.pred.trainable_groups(*self.modules)
            self.params=[p for g in self.groups for p in g["params"]]
            self.optimizer=torch.optim.AdamW(self.groups,betas=(.9,.999),eps=1e-8,weight_decay=.01)
            saved=torch.load(initial,map_location="cpu",weights_only=False)
            self.restore(saved,optimizer=False)
            if args.stage=="train":
                self.resume_checkpoint()
            self.last_aux=0.
            self.last_aux_count=0

        def train_step(self,rid,step):
            self.current_id=rid
            row=self.data[rid]
            seq=row["sequence"]
            rna_len=len(seq)
            signal,valid,physics=self.inputs(rid)
            for group in self.groups:
                scale=min(1.,step/500.)
                group["lr"]=scale*(5e-6 if group["role"]=="lora" else 1e-5)
            self.optimizer.zero_grad(set_to_none=True)
            gold,masks,coverage=fresh.supervision(rna_len,row["pairs"])
            observed=np.array([x=="1" for x in row.get("label_mask","1"*rna_len)])
            if not observed.all():
                coverage.fill(0)
                for (a,b),mask in zip(C.windows(rna_len),masks):
                    mask &= observed[a:b,None]&observed[None,a:b]
                    coverage[a:b,a:b]+=mask
            denominator=int(np.count_nonzero(coverage))
            assert denominator
            positive=set()
            use_aux=args.arm=="crossing" and probing(row)
            if use_aux and row["has_pk"]:
                positive=fresh.DECODER.crossed_pairs(set(map(tuple,row["pairs"])))
                positive={(i,j) for i,j in positive if coverage[i,j]}
            negative=use_aux and not row["has_pk"] and bool(row["pairs"])
            total=0.
            self.last_aux=0.
            self.last_aux_count=0
            for (a,b),mask in zip(C.windows(rna_len),masks):
                if not mask.any():
                    continue
                block=np.s_[a:b,a:b]
                prior=torch.as_tensor(physics[block],device="cuda",dtype=torch.float32)
                head=self.pred.forward(seq[a:b],signal[a:b],valid[a:b],prior,*self.modules)
                gpu_mask=torch.as_tensor(mask,device="cuda")
                y=torch.as_tensor(gold[block][mask],device="cuda")
                inverse=torch.as_tensor(coverage[block][mask],device="cuda",dtype=torch.float32)
                loss=(F.binary_cross_entropy_with_logits(head[gpu_mask],y,pos_weight=head.new_tensor(50.),
                                                          reduction="none")/inverse).sum()/denominator
                if use_aux and (positive or negative):
                    fused=B.fuse_logits(head,prior,True)
                    positives=[(i,j) for i,j in positive if a<=i<j<b and mask[i-a,j-a]]
                    auxiliary=None
                    count=0
                    if positives:
                        ix,jx=zip(*positives)
                        weights=fused.new_tensor([1./coverage[i,j] for i,j in positives])
                        auxiliary=.05*(F.softplus(-fused[np.asarray(ix)-a,np.asarray(jx)-a])*weights).sum()/len(positive)
                        count=len(positives)
                    elif negative:
                        anchors=[(i-a,j-a) for i,j in row["pairs"] if a<=i<j<b]
                        hard=crossing_mask(b-a,anchors)&mask&(gold[block]==0)
                        if hard.any():
                            values=fused[torch.as_tensor(hard,device="cuda")]
                            count=min(8,len(values))
                            auxiliary=.10*F.softplus(torch.topk(values,count).values+1.10).mean()/len(masks)
                    if auxiliary is not None:
                        self.last_aux+=float(auxiliary.detach())
                        self.last_aux_count+=count
                        loss=loss+auxiliary
                assert torch.isfinite(loss)
                loss.backward()
                total+=float(loss.detach())
            norm=torch.nn.utils.clip_grad_norm_(self.params,1.)
            assert torch.isfinite(norm)
            if self.smoke:
                assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in self.params)
                assert all(p.grad is None for p in self.pred.backbone.parameters() if not p.requires_grad)
            self.optimizer.step()
            return total

        def score_half(self,ids,label,step):
            directory=output/label
            directory.mkdir(exist_ok=True)
            manifest=dict(ids=ids,checkpoint_sha=C.sha(output/("step_%d.pt" % step)),configs=[1.],
                          order_sha=order_hash)
            p=directory/"manifest.json"
            if p.exists():
                assert C.read(p)==manifest
            else:
                atomic(p,manifest)
            for m in self.modules:
                m.eval()
            with torch.no_grad():
                for offset in range(0,len(ids),50):
                    part=ids[offset:offset+50]
                    path=directory/("%05d.json" % offset)
                    if path.exists():
                        assert [r["id"] for r in C.read(path)]==part
                        continue
                    result=[]
                    for rid in part:
                        row=self.data[rid]
                        raw,valid,physics=self.inputs(rid)
                        probs=B.predict_probabilities(self.pred,*self.modules,row["sequence"],raw,valid,physics,True,True)
                        mask=row.get("label_mask","1"*row["length"])
                        observed=np.array([x=="1" for x in mask])
                        probs[~observed,:]=0.
                        probs[:,~observed]=0.
                        pairs=fresh.DECODER.decode(probs,method="greedy")
                        gold={(i,j) for i,j in row["pairs"] if observed[i] and observed[j]}
                        ge=fresh.DECODER.crossing_events(gold)
                        result.append(dict(id=rid,group=row["split_group"],tier=row["tier"],pk=bool(ge),
                                           pairs=sorted(pairs),scores=[metrics(pairs,gold,ge,fresh.DECODER.crossing_events)]))
                    atomic(path,result)
                    if fresh.STOP:
                        self.save()
                        raise SystemExit(75)
            atomic(directory/"complete.json",dict(checkpoint_sha=manifest["checkpoint_sha"],rows=len(ids)))

    trainer=Trainer()
    if args.stage=="pilot":
        pos=min((r for r in train_rows if probing(r) and r["has_pk"] and r["pk_visible_to_window_loss"]),key=lambda r:r["length"])
        neg=min((r for r in train_rows if probing(r) and not r["has_pk"] and len(r["pairs"])>=4),key=lambda r:r["length"])
        long=min((r for r in train_rows if r["length"]>1022),key=lambda r:r["length"])
        for m in trainer.modules:
            m.train()
        counts=[]
        for i,row in enumerate((pos,neg,long),1):
            replay_path=output/"replay.pt"
            fresh.T.atomic_checkpoint(replay_path,trainer.payload())
            saved=torch.load(replay_path,map_location="cpu",weights_only=False)
            trainer.restore(copy.deepcopy(saved))
            loss=trainer.train_step(row["id"],i)
            fingerprint=copy.deepcopy(trainer.payload())
            counts.append(trainer.last_aux_count)
            trainer.restore(copy.deepcopy(saved))
            assert trainer.train_step(row["id"],i)==loss
            fresh.CHECK.same(fingerprint,trainer.payload())
        if args.arm=="crossing":
            assert all(c>0 for c in counts[:2])
        atomic(output/"PASS.json",dict(status="PASS",aux_counts=counts,initial=initial_hash,order=order_hash,code_sha=contract["code_sha"]))
        print("PILOT_PASS",args.arm,counts,flush=True)
        return
    if args.stage=="confirm":
        decision=C.read(root/ANALYSIS/"selection.json")
        assert decision["status"]=="LOCKED" and decision["candidate"]["arm"]==args.arm
        step=decision["candidate"]["step"]
        state=output/("step_%d.pt" % step)
        assert C.sha(state)==decision["candidate"]["checkpoint_sha"]
        trainer.restore(torch.load(state,map_location="cpu",weights_only=False),optimizer=False)
        trainer.score_half(conf,"confirmation",step)
        return

    pilot=C.read(root/ANALYSIS/"pilots"/args.arm/"PASS.json")
    assert pilot["status"]=="PASS" and pilot["initial"]==initial_hash and pilot["order"]==order_hash
    assert pilot["code_sha"]==contract["code_sha"]
    for step in HISTORY:
        checkpoint=output/("step_%d.pt" % step)
        if not checkpoint.exists():
            for module in trainer.modules:
                module.train()
            start=time.monotonic()
            for idx in range(trainer.cursor["next_index"],step):
                loss=trainer.train_step(order[idx],idx+1)
                trainer.cursor["next_index"]=idx+1
                trainer.cursor["loss_sum"]+=loss
                trainer.cursor["loss_count"]+=1
                if (idx+1)%100==0:
                    trainer.progress("TRAINING",segment_elapsed=round(time.monotonic()-start),aux=trainer.last_aux)
                if (idx+1)%500==0 or fresh.STOP:
                    trainer.save()
                if fresh.STOP:
                    raise SystemExit(75)
            fresh.T.atomic_checkpoint(checkpoint,trainer.payload())
            trainer.save()
        trainer.restore(torch.load(checkpoint,map_location="cpu",weights_only=False))
        trainer.score_half(cal,"calibration_%d" % step,step)
    atomic(output/"COMPLETE.json",dict(status="COMPLETE",steps=list(HISTORY),order_sha=order_hash))


def improved(a,b):
    return a["whole"]>b["whole"] and a["verified"]>b["verified"] and a["false_pk_rate"]<b["false_pk_rate"]


def report_table(rows_):
    lines=["| Run | Step | Structure F1 | Verified pseudoknot F1 | False calls |",
           "|---|---:|---:|---:|---:|"]
    for r in rows_:
        lines.append("| {} | {} | {:.4f} | {:.4f} | {:.2%} |".format(
            r["arm"],r["step"],r["whole"],r["verified"],r["false_pk_rate"]))
    return "\n".join(lines)


def compare(args):
    root=args.root
    out=root/ANALYSIS
    if args.stage=="select":
        baseline_manifest,base=load(root/"analysis/pk_stem_rescue_v1/calibration")
        assert len(base)==3124 and sum(x["pk"] for x in base)==217 and baseline_manifest["configs"][0]==[1.,0]
        baseline=dict(arm="frozen",step=0,**summarize(base,0))
        entries=[]
        order=None
        for arm in MODES:
            run=out/"runs"/arm
            receipt=json.loads((run/"COMPLETE.json").read_text())
            contract=json.loads((run/"trial_contract.json").read_text())
            assert receipt["status"]=="COMPLETE" and contract["initial_sha"]==baseline_manifest["checkpoint_sha"]
            assert order in (None,contract["order_sha"]) and receipt["order_sha"]==contract["order_sha"]
            order=contract["order_sha"]
            for step in HISTORY:
                manifest,data=load(run/("calibration_%d" % step))
                assert manifest["ids"]==baseline_manifest["ids"] and manifest["order_sha"]==order
                entries.append(dict(arm=arm,step=step,checkpoint_sha=manifest["checkpoint_sha"],**summarize(data,0)))
        passing=[r for r in entries if improved(r,baseline)]
        candidate=max(passing,key=lambda r:(r["verified"],r["whole"],-r["false_pk_rate"],-r["step"])) if passing else None
        result=dict(status="LOCKED" if candidate else "RETAIN_BASELINE",candidate=candidate,
                    baseline=baseline,entries=entries,order_sha=order,initial_sha=baseline_manifest["checkpoint_sha"])
        atomic(out/"selection.json",result)
        text=("# Matched RiNALMo crossing-specific continuation\n\n"
              "Both runs used the same epoch-3 checkpoint, 12,288 training RNAs, deterministic order, "
              "and fixed greedy decoding with full output physics. The crossing arm added a "
              "positive crossing-pair term and a hard-negative crossing term on probing-guided annotations. "
              "Calibration used 3,124 validation RNAs. The false-call rate counts reference-negative RNAs "
              "with at least one predicted crossing.\n\n"+report_table([baseline]+entries)+"\n\n")
        if candidate:
            text+="Locked {} at step {}.\n".format(candidate["arm"],candidate["step"])
        else:
            text+="Keep the frozen baseline. No checkpoint improved all three metrics.\n"
        (out/"REPORT.md").write_text(text)
        print(json.dumps(result),flush=True)
        if candidate:
            gpu=subprocess.check_output(SBATCH+["-J","pk-matched-confirm","-o",str(out/"confirm-%j.log"),
                str(root/"jobs/pk_matched.slurm"),str(root),"confirm",candidate["arm"]],
                universal_newlines=True).strip()
            command=" ".join(map(shlex.quote,("/usr/bin/python3",str(root/"jobs/pk_matched.py"),"finish",str(root))))
            cpu=subprocess.check_output(SBATCH+["-N1","-n1","-c1","--mem=4G","-t","00:20:00",
                "-J","pk-matched-report","--dependency=afterok:"+gpu,"-o",str(out/"finish-%j.log"),
                "--wrap="+command],universal_newlines=True).strip()
            atomic(out/"confirmation_jobs.json",dict(gpu=gpu,summary=cpu))
    else:
        d=json.loads((out/"selection.json").read_text())
        selected=d["candidate"]
        baseline= root/"analysis/pk_decoder_validation_v1/confirmation_RiNALMo_output_after_training_3_greedy_0.50"
        m0,old=load(baseline)
        m1,new=load(out/"runs"/selected["arm"]/"confirmation")
        assert m0["ids"]==m1["ids"] and m0["checkpoint_sha"]==d["initial_sha"]
        assert m1["checkpoint_sha"]==selected["checkpoint_sha"]
        assert len(new)==2818 and sum(x["pk"] for x in new)==217
        a=dict(arm="frozen",step=0,**summarize(old,0))
        b=dict(arm=selected["arm"],step=selected["step"],**summarize(new,0))
        paired=[dict(group=newr["group"],pk=newr["pk"],scores=oldr["scores"]+newr["scores"])
                for oldr,newr in zip(old,new)]
        ci=intervals(paired,0,1)
        status="PASS" if improved(b,a) else "RETAIN_BASELINE"
        result=dict(status=status,baseline=a,candidate=b,intervals=ci)
        atomic(out/"confirmation.json",result)
        path=out/"REPORT.md"
        path.write_text(path.read_text().split("\n## Confirmation")[0]+"\n## Confirmation\n\n"+
                        report_table([a,b])+"\n\nDecision **{}**. The split-group bootstrap intervals are in confirmation.json.\n".format(status))
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","train","select","confirm","finish"))
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=MODES,nargs="?")
    args=p.parse_args()
    if args.stage in {"select","finish"}:
        compare(args)
    else:
        assert args.arm
        train(args)
