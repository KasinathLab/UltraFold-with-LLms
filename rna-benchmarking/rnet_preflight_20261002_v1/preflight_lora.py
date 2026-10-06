"""Real-data LoRA connection, freezing, missingness and memory gates."""
import gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import rnet_common as R
import rnet_pipeline as P

torch.manual_seed(20260912);torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
data,ids=R.dataset();pred=P.Predictor('RiNALMo',True);pred.enable_long_checkpointing()
head,early,late=pred.build_heads(True,'continuous')
# Historical fresh initializers: no warm-start from a trained checkpoint.
for mod,name in [(head,'INIT_PHYSICS_ON.pt'),(early,'INIT_EARLY_ADAPTER.pt'),(late,'INIT_LATE_ADAPTER.pt')]:
    mod.load_state_dict(torch.load(R.BENCH/'rinalmo professor 6way repair'/name,map_location='cpu',weights_only=True))
assert torch.count_nonzero(early.conv2.weight)==0 and torch.count_nonzero(late.fc2.weight)==0
def fingerprint():
    h=hashlib.sha256()
    for name,p in pred.backbone.named_parameters():
        if 'lora_' not in name:h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()
base_hash=fingerprint();tests=[]
def signal(rid,encoding):
    root=R.ROOT/'matched_rnet_cache/profiles'
    return P.encode_signal(np.load(root/f'{rid}.npy')[:,0],np.load(root/f'{rid}.valid.npy'),encoding)
canonical=[rid for _,rid in ids if not set(data[rid]['sequence'])-R.TOKENS.keys()]
cases=list(dict.fromkeys(min(canonical,key=lambda rid:abs(len(data[rid]['sequence'])-L)) for L in [30,120,300,600,1014]))
rid=cases[1];seq=data[rid]['sequence'];s,v=signal(rid,'continuous');bpp=torch.from_numpy(np.load(R.BENCH/f'prompt fourteen/run_20260827_071151/full_run/bpp/{rid}_bpp.npy')).cuda().float()
with torch.no_grad():
    a=pred.forward(seq,s,v,bpp,head,early,late)
    for m in pred.backbone.modules():
        if isinstance(m,P.LoRALinear):m.enabled=False
    b=pred.forward(seq,s,v,bpp,head,early,late)
    for m in pred.backbone.modules():
        if isinstance(m,P.LoRALinear):m.enabled=True
zero_delta=float((a-b).abs().max());assert zero_delta==0.
groups=pred.trainable_groups(head,early,late)
params=[p for g in groups for p in g['params']]
optimizer=torch.optim.AdamW(groups,betas=(.9,.999),eps=1e-8,weight_decay=.01)
for index,rid in enumerate(cases):
    seq=data[rid]['sequence'];L=len(seq);s,v=signal(rid,'binary' if index%2 else 'continuous')
    assert np.isfinite(s).all()
    bpp=torch.from_numpy(np.load(R.BENCH/f'prompt fourteen/run_20260827_071151/full_run/bpp/{rid}_bpp.npy')).cuda().float()
    target=torch.zeros(L,L,device='cuda');mask=torch.triu(torch.ones(L,L,device='cuda',dtype=torch.bool),diagonal=4)
    for i,j in data[rid]['pairs']:
        if j-i>=4:target[i,j]=1
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();optimizer.zero_grad(set_to_none=True)
    logits=pred.forward(seq,s,v,bpp,head,early,late);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],target[mask],pos_weight=torch.tensor(50.,device='cuda'))
    assert torch.isfinite(loss);loss.backward()
    bad=[n for n,p in pred.backbone.named_parameters() if 'lora_' not in n and p.grad is not None];assert not bad
    lora_B=[p for n,p in pred.backbone.named_parameters() if n.endswith('lora_B')]
    connected=sum(p.grad is not None and float(p.grad.norm())>0 for p in lora_B);assert connected==66
    assert early.conv2.weight.grad is not None and float(early.conv2.weight.grad.norm())>0
    assert late.fc2.weight.grad is not None and float(late.fc2.weight.grad.norm())>0
    norm=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(norm);optimizer.step();torch.cuda.synchronize()
    tests.append({'rna_id':rid,'length':L,'encoding':'binary' if index%2 else 'continuous','loss':float(loss),'connected_lora_B':connected,
        'step_seconds':time.perf_counter()-start,'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3})
    print(json.dumps(tests[-1]),flush=True)
    del logits,loss,target,mask,bpp;gc.collect();torch.cuda.empty_cache()
assert fingerprint()==base_hash
# Actual unsupported sequence: its approved missing signal must exactly bypass adapters.
rid=next(rid for _,rid in ids if set(data[rid]['sequence'])-R.TOKENS.keys());seq=data[rid]['sequence'];s,v=signal(rid,'continuous')
assert not v.any() and not s.any()
bpp=torch.from_numpy(np.load(R.BENCH/f'prompt fourteen/run_20260827_071151/full_run/bpp/{rid}_bpp.npy')).cuda().float()
with torch.no_grad():
    with_signal=pred.forward(seq,s,v,bpp,head,early,late)
    bypass=pred.forward(seq,s,v,bpp,head,None,None)
missing_delta=float((with_signal-bypass).abs().max());assert missing_delta==0.
trainable=sum(p.numel() for p in params);lora=sum(p.numel() for n,p in pred.backbone.named_parameters() if 'lora_' in n)
assert lora==5406720
report={'status':'PASS','lora_parameters':lora,'total_trainable_parameters':trainable,'targets':pred.lora_names,
    'rank':32,'alpha':32,'dropout':0.,'step_zero_max_abs_difference':zero_delta,'missing_signal_max_abs_difference':missing_delta,
    'frozen_foundation_sha256_before_after':base_hash,'activation_checkpointing':'Eval-mode layers recomputed only at L>600; FP32 retained',
    'tests':tests,'weights_usage':'Preflight updates discarded; no training condition resumes these weights','source_sha256':R.sha(Path(__file__))}
p=R.ROOT/'lora_preflight.json'
if p.exists():raise RuntimeError('Preserving preflight')
p.write_text(json.dumps(report,indent=2)+'\n');print('LORA PREFLIGHT PASSED',flush=True)
