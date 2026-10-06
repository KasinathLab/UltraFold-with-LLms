"""Generate actual RNet outputs for the exact matched set; preserve unsupported RNAs."""
import collections as co
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
import rnet_common as R

OUT=R.ROOT/'matched_rnet_cache'
OUT.mkdir(exist_ok=False)
(OUT/'profiles').mkdir()
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=True
pilot=json.loads((R.ROOT/'rnet_pilot_v2/results.json').read_text())
assert pilot['all_passed'],'Single-RNA pilot must pass before full generation'
indexed,ids=R.dataset();model,config=R.load_model()
identity=R.base_identity();identity['batching_policy']='Single RNA only; no padding, truncation, or sequence substitutions'
identity.update({'dataset_sha256':R.sha(R.BENCH/'dataset_35374_plus_22_WITH_SHAPE.json'),
    'train_ids_sha256':R.sha(R.BENCH/'rinalmo professor 6way repair/RINALMO_MATCHED_TRAIN_IDS.txt'),
    'dev_ids_sha256':R.sha(R.BENCH/'rinalmo professor 6way repair/RINALMO_MATCHED_DEV_IDS.txt'),
    'matched_count':len(ids),'conditioning':'Both binary and continuous encodings will use the same column-0 2A3 bytes',
    'missing_encoding':'Explicit zero validity mask plus NaN raw values; not model predictions',
    'TF32_matmul':False,'TF32_cudnn':True,'torch_version':torch.__version__,'model_parameters':sum(p.numel() for p in model.parameters()),
    'config':config,'generator_sha256':R.sha(Path(__file__))})
(OUT/'identity_manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
fields=['rna_id','split','length','sequence_sha256','status','valid_residues','profile_path','profile_sha256','validity_path','validity_sha256','elapsed_seconds','unsupported_symbols']
counts=co.Counter();ranges={'2A3_min':float('inf'),'2A3_max':-float('inf'),'DMS_min':float('inf'),'DMS_max':-float('inf')}
start=time.monotonic()
with (OUT/'per_rna_manifest.tsv').open('x') as f:
    writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t');writer.writeheader()
    for number,(split,rid) in enumerate(ids,1):
        assert Path(rid).name==rid and rid not in ('.','..')
        seq=indexed[rid]['sequence'];L=len(seq);bad=sorted(set(seq)-R.TOKENS.keys());t=time.monotonic()
        if bad:
            pred=np.full((L,2),np.nan,dtype=np.float32);valid=np.zeros(L,dtype=np.uint8)
            status='MISSING_UNSUPPORTED_SEQUENCE_USER_APPROVED'
        else:
            try:
                pred=R.infer(model,[seq])[0];valid=np.ones(L,dtype=np.uint8);status='RNET_INFERRED'
            except Exception as exc:
                (OUT/'failure.json').write_text(json.dumps({'rna_id':rid,'split':split,'error':repr(exc),'completed_rows':number-1},indent=2)+'\n')
                raise
            ranges['2A3_min']=min(ranges['2A3_min'],float(pred[:,0].min()));ranges['2A3_max']=max(ranges['2A3_max'],float(pred[:,0].max()))
            ranges['DMS_min']=min(ranges['DMS_min'],float(pred[:,1].min()));ranges['DMS_max']=max(ranges['DMS_max'],float(pred[:,1].max()))
        p=OUT/'profiles'/f'{rid}.npy';v=OUT/'profiles'/f'{rid}.valid.npy'
        np.save(p,pred,allow_pickle=False);np.save(v,valid,allow_pickle=False)
        writer.writerow({'rna_id':rid,'split':split,'length':L,'sequence_sha256':__import__('hashlib').sha256(seq.encode()).hexdigest(),
            'status':status,'valid_residues':int(valid.sum()),'profile_path':str(p.resolve()),'profile_sha256':R.sha(p),
            'validity_path':str(v.resolve()),'validity_sha256':R.sha(v),'elapsed_seconds':time.monotonic()-t,'unsupported_symbols':''.join(bad)})
        counts[f'{split}:{status}']+=1
        if number%1000==0 or number==len(ids):
            f.flush();elapsed=time.monotonic()-start;eta=elapsed/number*(len(ids)-number)
            print(f'{number}/{len(ids)} profiles recorded; elapsed={elapsed/60:.1f}m, ETA={eta/60:.1f}m',flush=True)
assert sum(counts.values())==35112
summary={'recorded_rows':sum(counts.values()),'counts':dict(counts),'elapsed_seconds':time.monotonic()-start,'raw_output_ranges':ranges,
    'manifest_sha256':R.sha(OUT/'per_rna_manifest.tsv'),'weights_sha256_after':R.sha(R.WEIGHTS)}
assert summary['weights_sha256_after']==identity['weights_sha256']
(OUT/'generation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
