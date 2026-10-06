"""Use official single-RNA inference after the batching equivalence gate failed."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import rnet_common as R

torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=True
indexed,ids=R.dataset()
supported=[rid for _,rid in ids if not set(indexed[rid]['sequence'])-R.TOKENS.keys()]
unsupported=[rid for _,rid in ids if set(indexed[rid]['sequence'])-R.TOKENS.keys()]
ordered=sorted(supported,key=lambda r:len(indexed[r]['sequence']))
chosen=list(dict.fromkeys(ordered[int((len(ordered)-1)*p)] for p in [0,.25,.5,.75,.9,.95,.975,.99,.995,.999,1]))
out=R.ROOT/'rnet_pilot_v2';out.mkdir(exist_ok=False)
model,config=R.load_model();records=[]
for rid in chosen:
    seq=indexed[rid]['sequence'];outputs=[];timing=[]
    for repeat in range(3):
        torch.cuda.reset_peak_memory_stats();t=time.perf_counter();outputs.append(R.infer(model,[seq])[0]);timing.append(time.perf_counter()-t)
    maximum=max(float(np.abs(p-outputs[0]).max()) for p in outputs[1:])
    assert maximum==0.,f'Single-RNA repetitions not bit identical for {rid}: {maximum}'
    p=out/f'{rid}.npy';np.save(p,outputs[0],allow_pickle=False)
    rec={'rna_id':rid,'split':next(s for s,i in ids if i==rid),'length':len(seq),'shape':list(outputs[0].shape),
        'single_inference_seconds':timing,'repeat_max_abs_difference':maximum,'finite':bool(np.isfinite(outputs[0]).all()),
        'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3,'2A3_range':[float(outputs[0][:,0].min()),float(outputs[0][:,0].max())],
        'DMS_range':[float(outputs[0][:,1].min()),float(outputs[0][:,1].max())],'output_sha256':R.sha(p)}
    records.append(rec);print(json.dumps(rec),flush=True)
# Estimate from representative actual timings and the full matched length distribution.
estimate=0.
for rid in supported:
    L=len(indexed[rid]['sequence']);nearest=min(records,key=lambda r:abs(r['length']-L))
    estimate+=sum(nearest['single_inference_seconds'][1:])/2
identity=R.base_identity();identity['batching_policy']='Single RNA, unpadded; failed v1 batch-equivalence test is preserved'
identity.update({'matched_count':len(ids),'supported_count':len(supported),'unsupported_count':len(unsupported),'model_parameters':sum(p.numel() for p in model.parameters()),'TF32_matmul':False,'TF32_cudnn':True})
(out/'identity_manifest.json').write_text(json.dumps(identity,indent=2)+'\n')
(out/'results.json').write_text(json.dumps({'cases':records,'estimated_generation_seconds':estimate,'estimate_method':'Nearest sampled nucleotide length, average warmed repetitions; not a measured full run','all_passed':all(r['finite'] and r['repeat_max_abs_difference']==0. and r['shape']==[r['length'],2] for r in records)},indent=2)+'\n')
print('SINGLE_RNA_PREFLIGHT_PASSED; generation estimate minutes:',estimate/60,flush=True)
