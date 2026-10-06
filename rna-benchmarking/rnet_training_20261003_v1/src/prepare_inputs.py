"""Verify all matched bytes and token lengths; cache six diagnostic RNet profiles."""
import csv
import gc
import json
from pathlib import Path
import sys
import numpy as np
import torch
import train as T

R, RUN, BENCH, PRE = T.R, T.RUN, T.BENCH, T.PRE
data, ids=R.dataset()
cache=T.read_rows(PRE/'matched_rnet_cache/per_rna_manifest.tsv')
bpps=T.read_rows(BENCH/'professor unified dgrna rinalmo/dgrna/DGRNA_FULL_BPP_MANIFEST.tsv')
assert [(r['split'],r['rna_id']) for r in cache]==ids
assert {r['rna_id'] for r in bpps}=={rid for _,rid in ids}
bpp_by_id={r['rna_id']:r for r in bpps}
for number,row in enumerate(cache,1):
    rid=row['rna_id']; seq=data[rid]['sequence']; L=len(seq)
    assert 4<L<=1022 and all(0<=i<j<L for i,j in data[rid]['pairs'])
    assert __import__('hashlib').sha256(seq.encode()).hexdigest()==row['sequence_sha256']
    for path,key in [('profile_path','profile_sha256'),('validity_path','validity_sha256')]:
        assert R.sha(Path(row[path]))==row[key]
    raw=np.load(row['profile_path']);valid=np.load(row['validity_path'])
    assert raw.shape==(L,2) and valid.shape==(L,)
    if set(seq)-R.TOKENS.keys():
        assert np.isnan(raw).all() and not valid.any() and row['status']=='MISSING_UNSUPPORTED_SEQUENCE_USER_APPROVED'
    else:
        assert np.isfinite(raw).all() and valid.all() and row['status']=='RNET_INFERRED'
    bpp=bpp_by_id[rid]; path=Path(bpp['bpp_path'])
    assert R.sha(path)==bpp['bpp_sha256']
    arr=np.load(path);assert arr.shape==(L,L) and np.isfinite(arr).all() and np.any(arr)
    if number%5000==0:
        print('INPUTS VERIFIED',number,'/',len(cache),flush=True)
assert sum(not np.load(r['validity_path']).any() for r in cache)==234
# CPU tokenization checks every real sequence, including every ambiguous symbol.
from multimolecule import RnaTokenizer
tok=RnaTokenizer.from_pretrained(T.P.HF,local_files_only=True)
sys.path.insert(0,str(BENCH/'third_party'))
loader=T.P.module('input_audit_dgrna_loader',T.P.DSRC/'dgrna_backbone.py')
loader._patch_runtime()
from DGRNA.data import Alphabet
alphabet=Alphabet.from_architecture('ESM-1b')
converter=alphabet.get_batch_converter()
for _,rid in ids:
    seq=data[rid]['sequence']
    assert len(tok(seq)['input_ids'])==len(seq)+2
    assert converter([(rid,seq)])[2].shape[1]==len(seq)+2
print('ALL TOKEN LENGTHS VERIFIED',len(ids),flush=True)
supported=[rid for split,rid in ids if split=='train' and not set(data[rid]['sequence'])-R.TOKENS.keys()]
train=[min(supported,key=lambda rid:abs(len(data[rid]['sequence'])-L)) for L in [30,120,300,601,1014]]
missing=[rid for split,rid in ids if split=='train' and set(data[rid]['sequence'])-R.TOKENS.keys()]
symbols=set()
for rid in missing:
    new=(set(data[rid]['sequence'])-R.TOKENS.keys())-symbols
    if new:
        train.append(rid);symbols.update(new)
train=list(dict.fromkeys(train))
dev=[min([rid for split,rid in ids if split=='dev'],key=lambda rid:abs(len(data[rid]['sequence'])-L)) for L in [100,300,601,1014]]
dev.append(next(rid for split,rid in ids if split=='dev' and set(data[rid]['sequence'])-R.TOKENS.keys()))
T.atomic_json(RUN/'inputs/smoke_ids.json',dict(train=train,dev=list(dict.fromkeys(dev)),ambiguous_symbols=sorted(symbols),
                purpose='SMOKE TEST ONLY; production keeps all 33,356 train and 1,756 dev RNAs'))
folder=RUN/'inputs/diagnostic_profiles';folder.mkdir(exist_ok=False)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
model,_=R.load_model()
diagnostics=[]
for rid,dirname in [('ADDRSW','ADDRSW'),('CIDGMP','CIDGMP'),('HCV_domain2','HCV_domain2'),('GLYCFN','GLYCFN'),('ASH1-E2A','ASH1-E2A'),('RPS28B_UTR','RPS28B')]:
    gold_path=BENCH/f'shape_benchmark/data/{dirname}/gold.json'
    gold=json.loads(gold_path.read_text());seq=gold['sequence'];L=len(seq)
    assert L<=1022 and not set(seq)-R.TOKENS.keys()
    pred=R.infer(model,[seq])[0];valid=np.ones(L,dtype=np.uint8)
    profile=folder/f'{rid}.npy';vpath=folder/f'{rid}.valid.npy'
    np.save(profile,pred);np.save(vpath,valid)
    bpp=BENCH/f'prompt fourteen/run_20260827_071151/full_run/bpp/{rid}_bpp.npy'
    mat=np.load(bpp);assert mat.shape==(L,L) and np.isfinite(mat).all() and np.any(mat)
    diagnostics.append(dict(rna_id=rid,sequence=seq,pairs=gold['pairs'],profile_path=str(profile),profile_sha256=R.sha(profile),
        validity_path=str(vpath),validity_sha256=R.sha(vpath),bpp_path=str(bpp),bpp_sha256=R.sha(bpp),
        gold_path=str(gold_path),gold_sha256=R.sha(gold_path),conditioning='Predicted RNet 2A3, not measured probing',
        panel_status='Legacy development diagnostic, not blind test'))
    print('DIAGNOSTIC CACHE',rid,L,flush=True)
del model;gc.collect();torch.cuda.empty_cache()
T.atomic_json(RUN/'inputs/diagnostics.json',diagnostics)
files=[RUN/'approved_plan.json', PRE/'matched_rnet_cache/per_rna_manifest.tsv', PRE/'matched_rnet_cache/identity_manifest.json',
       PRE/'matched_rnet_cache/verification.json',PRE/'lora_preflight.json',PRE/'dgrna_preflight.json',R.WEIGHTS,
       BENCH/'dataset_35374_plus_22_WITH_SHAPE.json',T.P.HF/'model.safetensors',T.P.HF/'config.json',
       Path('/home/vemu9934/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt'),
       BENCH/'professor unified dgrna rinalmo/dgrna/DGRNA_FULL_BPP_MANIFEST.tsv']
files+=list((RUN/'src').glob('*.py'))+list((RUN/'inputs').glob('*.json'))
files+=list((T.P.HF).glob('*token*'))+list((T.P.HF).glob('*vocab*'))
files+=[BENCH/f'prompt fourteen/run_20260827_071151/full_run/epoch_orders/epoch_{ep}.tsv' for ep in range(1,4)]
for name in ['RINALMO_MATCHED_TRAIN_IDS.txt','RINALMO_MATCHED_DEV_IDS.txt','INIT_PHYSICS_ON.pt','INIT_PHYSICS_OFF.pt','INIT_EARLY_ADAPTER.pt','INIT_LATE_ADAPTER.pt']:
    files.append(BENCH/'rinalmo professor 6way repair'/name)
for name in ['INIT_HEAD_PHYSICS_ON.pt','INIT_HEAD_PHYSICS_OFF.pt','INIT_EARLY_ADAPTER.pt','INIT_LATE_ADAPTER.pt','INIT_LORA.pt']:
    files.append(BENCH/'professor unified dgrna rinalmo/dgrna'/name)
files+=[T.P.DSRC/name for name in ['dgrna_backbone.py','lora_dgrna.py','dgrna_probe_head.py']]
files.append(T.P.CSRC/'rinalmo_probe_head.py')
files+=list((BENCH/'third_party/DGRNA').rglob('*.py'))
files+=list(R.ARCH.glob('*.py'))+[R.ARCH/'configs/pairwise.yaml']
for row in diagnostics:
    files+=[Path(row[key]) for key in ['profile_path','validity_path','bpp_path','gold_path']]
T.atomic_json(RUN/'input_lock.json',dict(status='VERIFIED',files={str(p):R.sha(p) for p in sorted(set(files)) if p.is_file()},
    cache_rows=35112,bpp_rows=35112,unsupported_missing_profiles=234,torch=str(torch.__version__),
    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),rnet_prior_exposure='UNKNOWN',verified_utc=T.utc()))
print('LOCKED INPUTS READY',flush=True)
