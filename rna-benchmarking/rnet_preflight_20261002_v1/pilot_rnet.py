"""Real, representative RNet inference and unpadded batching checks."""
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
import rnet_common as R

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=True
indexed,ids=R.dataset()
supported=[rid for _,rid in ids if not set(indexed[rid]['sequence'])-R.TOKENS.keys()]
unsupported=[rid for _,rid in ids if set(indexed[rid]['sequence'])-R.TOKENS.keys()]
ordered=sorted(supported,key=lambda rid:len(indexed[rid]['sequence']))
chosen=list(dict.fromkeys(ordered[int((len(ordered)-1)*p)] for p in [0,.1,.25,.5,.75,.9,.95,.975,.99,.995,.999,1]))
out=R.ROOT/'rnet_pilot';out.mkdir(exist_ok=False)
model,config=R.load_model()
records=[]
for rid in chosen:
    seq=indexed[rid]['sequence'];torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    pred=R.infer(model,[seq])[0];elapsed=time.perf_counter()-t
    p=out/f'{rid}.npy';np.save(p,pred,allow_pickle=False)
    rec={'rna_id':rid,'length':len(seq),'output_shape':list(pred.shape),'elapsed_seconds':elapsed,
        'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3,'2A3_min':float(pred[:,0].min()),'2A3_max':float(pred[:,0].max()),
        'DMS_min':float(pred[:,1].min()),'DMS_max':float(pred[:,1].max()),'output_sha256':R.sha(p)}
    records.append(rec);print(json.dumps(rec),flush=True)
# Four real RNAs with the same length: compare batch output with individual output.
from collections import Counter
common=Counter(len(indexed[rid]['sequence']) for rid in supported).most_common(1)[0][0]
batch_ids=[rid for rid in supported if len(indexed[rid]['sequence'])==common][:4]
seqs=[indexed[rid]['sequence'] for rid in batch_ids]
t=time.perf_counter();batch=R.infer(model,seqs);batch_time=time.perf_counter()-t
singles=[];single_times=[]
for seq in seqs:
    t=time.perf_counter();singles.append(R.infer(model,[seq])[0]);single_times.append(time.perf_counter()-t)
delta=float(np.abs(batch-np.stack(singles)).max())
assert delta<=1e-5,f'Unpadded batch output disagrees with singles: {delta}'
timing=[]
for lo,hi,size in [(0,150,8),(151,300,4),(301,600,2),(601,1022,1)]:
    bucket=[rid for rid in supported if lo<=len(indexed[rid]['sequence'])<=hi]
    if not bucket:continue
    length=Counter(len(indexed[rid]['sequence']) for rid in bucket).most_common(1)[0][0]
    trial=[rid for rid in bucket if len(indexed[rid]['sequence'])==length][:size]
    t=time.perf_counter();R.infer(model,[indexed[rid]['sequence'] for rid in trial]);elapsed=time.perf_counter()-t
    timing.append({'length_interval':[lo,hi],'representative_length':length,'n_rnas':len(bucket),'batch_size':len(trial),'batch_seconds':elapsed,'estimated_bucket_seconds':elapsed/len(trial)*len(bucket)})
identity=R.base_identity();identity.update({'matched_count':len(ids),'supported_count':len(supported),'unsupported_count':len(unsupported),'model_parameters':sum(p.numel() for p in model.parameters()),'config':config,'TF32_matmul':False,'TF32_cudnn':True})
(out/'identity_manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
(out/'results.json').write_text(json.dumps({'representative_inferences':records,'batch_check':{'ids':batch_ids,'max_abs_difference':delta,'batch_seconds':batch_time,'single_seconds':single_times,'tolerance':1e-5,'passed':delta<=1e-5},'timing_estimates':timing,'estimated_canonical_total_seconds':sum(r['estimated_bucket_seconds'] for r in timing)},indent=2)+'\n')
print('RNET_PILOT_PASSED; estimated canonical generation minutes:',sum(r['estimated_bucket_seconds'] for r in timing)/60,flush=True)
