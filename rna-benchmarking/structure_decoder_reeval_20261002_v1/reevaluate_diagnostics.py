"""Descriptive paired-decoder check on the previously inspected six-real panel."""
import csv
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
import reevaluate as E

OUT=E.OUT/'diagnostics'
OUT.mkdir(exist_ok=False)
targets=[('ADDRSW','ADDRSW'),('CIDGMP','CIDGMP'),('HCV_domain2','HCV_domain2'),('GLYCFN','GLYCFN'),('ASH1-E2A','ASH1-E2A'),('RPS28B_UTR','RPS28B')]
inputs={}; identities=[]
for rid,dirname in targets:
    folder=E.BENCH/f'shape_benchmark/data/{dirname}'
    gold_path=folder/'gold.json';shape_path=folder/f'{dirname}.shape'
    gold=json.loads(gold_path.read_text());lines=[line.split() for line in shape_path.read_text().splitlines() if len(line.split())>=2]
    L=len(gold['sequence'])
    assert [int(line[0]) for line in lines]==list(range(1,L+1))
    inputs[rid]={'id':rid,'sequence':gold['sequence'],'pairs':gold['pairs'],'reactivity':[float(line[1]) for line in lines]}
    bpp_path=E.BPP/f'{rid}_bpp.npy';matrix=np.load(bpp_path)
    assert matrix.shape==(L,L) and np.isfinite(matrix).all()
    identities.append({'rna_id':rid,'length':L,'gold_path':str(gold_path),'gold_sha256':E.sha(gold_path),'reactivity_path':str(shape_path),'reactivity_sha256':E.sha(shape_path),'bpp_path':str(bpp_path),'bpp_sha256':E.sha(bpp_path)})
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
scorer=E.load_module('diagnostic_benchmark',E.BENCH/'benchmark_real.py')
records=[]; summaries=[]
for family in ['D','C']:
    state=E.initialize(family)
    for i in range(1,7):
        cid=family+str(i);root=E.DROOT if family=='D' else E.CROOT;ckpt_path=root/f'checkpoints/{cid}/best.pt'
        checkpoint=torch.load(ckpt_path,map_location='cpu',weights_only=True)
        head,early,late,physics=E.modules(state,family,cid,checkpoint)
        dest=OUT/cid;dest.mkdir();values={'contact':[],'structure':[]}
        with torch.inference_mode():
            for rid,_ in targets:
                row=inputs[rid];L=len(row['sequence']);logits=E.forward(state,family,row,head,early,late,physics)
                np.save(dest/f'{rid}_logits.npy',logits.cpu().numpy(),allow_pickle=False)
                prob=torch.sigmoid(logits).cpu().numpy();gold={(a,b) for a,b in row['pairs'] if b-a>=4}
                cp=scorer.pairs_threshold(prob,.5,min_sep=4);sp=scorer.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
                E.validate_structure(sp,L);assert sp<=cp
                for decoder,pred in [('contact',cp),('structure',sp)]:
                    tp,fp,fn,p,r,f=E.metrics(pred,gold);values[decoder].append(f)
                    records.append({'condition':cid,'rna_id':rid,'length':L,'decoder':decoder,'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':f,'predicted_pair_count':len(pred),'gold_pair_count':len(gold),'predicted_pairs':sorted(pred)})
        summaries.append({'condition':cid,'n_rnas':6,'contact_macro_f1':sum(values['contact'])/6,'structure_macro_f1':sum(values['structure'])/6,'checkpoint_sha256':E.sha(ckpt_path)})
        print(json.dumps(summaries[-1]),flush=True)
        del head,early,late,checkpoint;gc.collect();torch.cuda.empty_cache()
    if family=='D':E.sys.modules['dgrna_audited_loader']._CACHE.clear()
    del state;gc.collect();torch.cuda.empty_cache()
(OUT/'per_rna.json').write_text(json.dumps(records,indent=2)+'\n')
(OUT/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
(OUT/'identity_manifest.json').write_text(json.dumps({'panel_status':'LEGACY_DEVELOPMENT_DIAGNOSTIC_ALREADY_INSPECTED','inputs':identities,'reactivity_policy':'original measured probing, original per-backbone binary encoding','checkpoint_policy':'original best.pt; no selection on diagnostic outcomes','source_sha256':E.sha(Path(__file__)),'tau':.5,'min_sep':4},indent=2)+'\n')
print('DIAGNOSTIC REEVALUATION COMPLETE',flush=True)
