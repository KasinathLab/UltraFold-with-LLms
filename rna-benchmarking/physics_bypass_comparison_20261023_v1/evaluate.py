"""Frozen/selected inference on dev RNet and measured Weeks22; restart per RNA."""
import argparse
import gc
import hashlib
import os
from pathlib import Path
import sys
import time
import numpy as np
import common as C
sys.path.insert(0,str(C.RUN/'src'))
import train as T
import bypass as B
import torch

COMPARISON=C.BENCH/'four_method_input_comparison_20261006_v1'
WEEKS_PHYSICS=C.BENCH/'shape_guided_physics_weeks22_20261009_v1/bpp/RNAstructure/shape_physics'
FROZEN={'DGRNA':'03_DGRNA_loraON_binary_physicsON','RiNALMo':'11_RiNALMo_loraON_continuous_physicsON'}


def key(rid):return hashlib.sha256(rid.encode()).hexdigest()[:16]
def tier(length):return 'S' if length<=300 else 'M' if length<=600 else 'L' if length<=1000 else 'XL'


def conditions():
    result=[]
    for family,old in FROZEN.items():
        for direct in (False,True):
            result.append(dict(id=family+('_frozen_bypass' if direct else '_frozen'),family=family,
                lora=True,encoding='binary' if family=='DGRNA' else 'continuous',
                head_physics=True,direct_physics=direct,frozen=True,old_condition=old))
    return result+C.read(C.RUN/'approved_plan.json')['matrix']


def panels():
    physics={r['rna_id']:r for r in T.read_rows(C.RUN/'physics_manifest.tsv')}
    dev=C.read(COMPARISON/'panels/dev.json')
    weeks=C.read(COMPARISON/'panels/weeks.json')
    cache={r['rna_id']:r for r in T.read_rows(C.PRE/'matched_rnet_cache/per_rna_manifest.tsv')}
    assert len(dev)==1756 and len(weeks)==22
    for name,rows in [('dev',dev),('weeks',weeks)]:
        for r in rows:
            rid=r['id'];k=key(rid)
            if name=='dev':
                source=physics[rid];assert source['sequence_sha256']==r['sequence_sha256']
                r['new_bpp_path']=source['bpp_path'];r['new_bpp_sha256']=source['bpp_sha256']
                r['signal_provenance']={n:cache[rid][n] for n in ['profile_path','profile_sha256','validity_path','validity_sha256']}
            else:
                path=WEEKS_PHYSICS/(k+'.npy');metadata=C.read(path.with_suffix('.json'))
                r['new_bpp_path']=str(path);r['new_bpp_sha256']=metadata['bpp_sha256']
                r['signal_provenance']=dict(source='measured Weeks SHAPE',panel_sha256=C.sha(COMPARISON/'panels/weeks.json'))
            assert hashlib.sha256(r['sequence'].encode()).hexdigest()==r['sequence_sha256']
            assert len(r['sequence'])==r['length']
        yield name,rows


def save_record(panel,method,row,pairs,probability_path=None,**details):
    pairs={tuple(p) for p in pairs};gold={tuple(p) for p in row['pairs'] if p[1]-p[0]>=4}
    endpoints=[i for p in pairs for i in p]
    assert len(endpoints)==len(set(endpoints)) and all(0<=i<j<row['length'] and j-i>=4 for i,j in pairs)
    path=C.RUN/'evaluation'/panel/method/(key(row['id'])+'.json')
    record=dict(panel=panel,method=method,rna_id=row['id'],length=row['length'],tier=tier(row['length']),
        metrics=T.pair_metrics(pairs,gold),predicted_pairs=sorted(pairs),sequence_sha256=row['sequence_sha256'],
        signal_provenance=row['signal_provenance'],physics_sha256=row['new_bpp_sha256'] if method!='SuperFold' else None,
        input_lock_sha256=C.sha(C.RUN/'input_lock.json'),**details)
    if probability_path is not None:
        record.update(probability_path=str(probability_path),probability_sha256=C.sha(probability_path))
    C.save(path,record)
    return record


def references():
    for panel,rows in panels():
        for row in rows:
            assert C.sha(row['new_bpp_path'])==row['new_bpp_sha256']
            raw=np.load(row['new_bpp_path'])
            # Exercise the production exact-physics switch without creating a model.
            prob=B.predict_probabilities(None,None,None,None,row['sequence'],None,None,raw,False,True,True)
            assert np.array_equal(raw,prob)
            pairs=T.D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
            save_record(panel,'Direct_physics',row,pairs,Path(row['new_bpp_path']),physics_only_exact=True)
            source=COMPARISON/'results'/panel/('rnet' if panel=='dev' else 'measured')/'SuperFold'/(key(row['id'])+'.json')
            old=C.read(source)
            assert old['rna_id']==row['id'] and old['sequence_sha256']==row['sequence_sha256']
            rec=save_record(panel,'SuperFold',row,old['predicted_pairs'],source_result=str(source),source_sha256=C.sha(source))
            assert rec['metrics']==old['metrics']
        print('REFERENCES COMPLETE',panel,len(rows),flush=True)


def evaluate(cond,verify_only=False):
    torch.backends.cudnn.deterministic=not cond.get('frozen',False);torch.backends.cudnn.benchmark=False
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    seed=20260914 if cond['family']=='DGRNA' else 20260912
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    folder=(C.OLD/'conditions'/cond['old_condition']) if cond.get('frozen') else (C.RUN/'conditions'/cond['id'])
    summary=C.read(folder/'summary.json');checkpoint_path=folder/'best.pt'
    checkpoint_sha=C.sha(checkpoint_path)
    assert checkpoint_sha==summary['best_checkpoint_sha256']
    cp=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    if not cond.get('frozen'):
        assert cp['condition']==cond and not cp['smoke']
        assert cp['physics_manifest_sha256']==C.sha(C.RUN/'physics_manifest.tsv')
    pred=T.P.Predictor(cond['family'],True)
    head,early,late=pred.build_heads(cond['head_physics'],cond['encoding'])
    own={n:p for n,p in pred.backbone.named_parameters() if 'lora_' in n}
    assert set(own)==set(cp['lora_state_dict'])
    with torch.no_grad():
        for name,p in own.items():p.copy_(cp['lora_state_dict'][name])
    for mod,field in [(head,'head_state_dict'),(early,'early_state_dict'),(late,'late_state_dict')]:mod.load_state_dict(cp[field])
    for mod in (pred.backbone,head,early,late):mod.eval().requires_grad_(False)
    del cp,own;gc.collect()
    if verify_only:
        import importlib.util
        source=C.BENCH/'shape_guided_physics_weeks22_20261009_v1/experiment.py'
        spec=importlib.util.spec_from_file_location('legacy_frozen_forward',source)
        legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
        checks=[]
        for row in C.read(COMPARISON/'panels/weeks.json'):
            if row['id'] not in ['SAM_I_riboswitch_T_tengcongensis','ecoli_23S']:continue
            path=WEEKS_PHYSICS/(key(row['id'])+'.npy');raw=np.load(path)
            signal,valid=T.P.encode_signal(np.asarray([0. if x is None else x for x in row['reactivity']],dtype=np.float32),np.asarray(row['validity']),cond['encoding'])
            with torch.inference_mode():
                expected,pairs=legacy.predict(torch,T,pred,head,early,late,row,raw)
                actual=B.predict_probabilities(pred,head,early,late,row['sequence'],signal,valid,raw,True,False)
                assert np.array_equal(expected,actual),'Frozen bypass-OFF differs from legacy forward'
                exact=B.predict_probabilities(None,None,None,None,row['sequence'],None,None,raw,False,True,True)
                assert np.array_equal(exact,raw)
                assert T.D.pairs_deployed(exact,.5,dp_maxlen=600,min_sep=4)==T.D.pairs_deployed(raw,.5,dp_maxlen=600,min_sep=4)
            checks.append(dict(rna_id=row['id'],length=row['length'],legacy_probability_bit_identical=True,physics_only_pairs_identical=True))
        assert len(checks)==2
        assert C.sha(checkpoint_path)==checkpoint_sha
        C.save(C.RUN/'verification'/('frozen_'+cond['family']+'.json'),dict(status='PASS',checks=checks,checkpoint_sha256=checkpoint_sha))
        print('FROZEN LEGACY FORWARD VERIFIED',cond['family'],flush=True)
        return
    for panel,rows in panels():
        start=time.monotonic()
        for i,row in enumerate(rows,1):
            path=C.RUN/'evaluation'/panel/cond['id']/(key(row['id'])+'.json')
            if path.exists():
                rec=C.read(path)
                assert rec['checkpoint_sha256']==checkpoint_sha and rec['condition']==cond
                assert rec['input_lock_sha256']==C.sha(C.RUN/'input_lock.json')
                assert rec['physics_sha256']==row['new_bpp_sha256']
                assert C.sha(rec['probability_path'])==rec['probability_sha256']
                continue
            assert C.sha(row['new_bpp_path'])==row['new_bpp_sha256']
            physics=np.load(row['new_bpp_path'])
            if panel=='dev':
                src=row['signal_provenance']
                assert C.sha(src['profile_path'])==src['profile_sha256'] and C.sha(src['validity_path'])==src['validity_sha256']
                raw=np.load(src['profile_path'])[:,0];valid=np.load(src['validity_path'])
            else:raw=np.asarray(row['reactivity']);valid=np.asarray(row['validity'])
            signal,valid=T.P.encode_signal(raw,valid,cond['encoding'])
            with torch.inference_mode():
                prob=B.predict_probabilities(pred,head,early,late,row['sequence'],signal,valid,physics,
                                             cond['head_physics'],cond['direct_physics'])
            pairs=T.D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
            destination=path.with_suffix('.prob.npy');destination.parent.mkdir(parents=True,exist_ok=True)
            temp=destination.with_name(destination.name+'.tmp.npy');np.save(temp,prob,allow_pickle=False);os.replace(temp,destination)
            save_record(panel,cond['id'],row,pairs,destination,condition=cond,checkpoint_sha256=checkpoint_sha,best_epoch=summary['best_epoch'])
            if i%100==0 or i==len(rows):
                C.save(C.RUN/'evaluation_progress.json',dict(method=cond['id'],panel=panel,completed=i,total=len(rows),elapsed_seconds=time.monotonic()-start,utc=C.utc()))
                print('EVALUATED',cond['id'],panel,i,'/',len(rows),flush=True)
    assert C.sha(checkpoint_path)==checkpoint_sha


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--references',action='store_true');parser.add_argument('--condition');parser.add_argument('--verify-frozen',action='store_true')
    args=parser.parse_args();T.verify_lock()
    if not args.verify_frozen:assert C.read(C.RUN/'physics_verification.json')['status']=='PASS'
    if args.references:references()
    else:evaluate(next(c for c in conditions() if c['id']==args.condition),args.verify_frozen)
