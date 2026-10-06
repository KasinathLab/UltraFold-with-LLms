"""All 30 fixed checkpoints on four full references via common explicit windows."""
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import window_protocol as W

OUT,BENCH,RUN,T=W.OUT,W.BENCH,W.RUN,W.T
sys.path.insert(0,str(BENCH/'structure_decoder_reeval_20261002_v1'))
import reevaluate as E
P,D,R=T.P,T.D,T.R
torch.manual_seed(20260912);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(4);T.verify_lock()
panel=json.loads((OUT/'panel_with_coverage.json').read_text());assert len(panel)==4
for row in json.loads((OUT/'window_bpp_manifest.json').read_text()):assert R.sha(Path(row['path']))==row['sha256']
E.BPP=OUT/'window_bpp';summaries=[];all_records=[];started=time.monotonic()
short=json.loads((BENCH/'weeks_measured_shape_comparison_20261004_v1/all_results.json').read_text())
checkpoint_hashes={r['condition']:r['checkpoint_sha256'] for r in short['summaries']}
new_results=json.loads((RUN/'final_results.json').read_text())['conditions']

def score(cid,config,path,forward_parent):
    dest=OUT/'predictions'/cid;dest.mkdir(parents=True,exist_ok=False)
    records=[];t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for row in panel:
            prob,counts=forward_parent(row)
            L=row['length'];assert prob.shape==counts.shape==(L,L) and np.isfinite(prob).all()
            np.save(dest/f"{row['id']}.prob.npy",prob,allow_pickle=False)
            np.save(dest/f"{row['id']}.coverage.npy",counts,allow_pickle=False)
            predicted=D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4);E.validate_structure(predicted,L)
            contacts=D.pairs_threshold(prob,.5,min_sep=4);assert predicted<=contacts
            gold={(i,j) for i,j in row['pairs'] if j-i>=4}
            assert all(counts[i,j]>0 for i,j in predicted)
            records.append(dict(condition=cid,rna_id=row['id'],length=L,
                structure=T.pair_metrics(predicted,gold),contact=T.pair_metrics(contacts,gold),
                structure_pairs=[list(p) for p in sorted(predicted)],contact_pairs=[list(p) for p in sorted(contacts)],
                gold_pairs=[list(p) for p in sorted(gold)],covered_gold_pairs=row['gold_pairs_covered_by_a_window'],
                total_gold_pairs=len(gold),probability_path=str(dest/f"{row['id']}.prob.npy"),coverage_path=str(dest/f"{row['id']}.coverage.npy")))
    metrics={}
    for name in ['structure','contact']:
        tp=sum(r[name]['tp'] for r in records);fp=sum(r[name]['fp'] for r in records);fn=sum(r[name]['fn'] for r in records)
        metrics[name]=dict(n_rnas=4,macro_f1=float(np.mean([r[name]['f1'] for r in records])),
                          micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,tp=tp,fp=fp,fn=fn)
    summary=dict(condition=cid,config=config,metrics=metrics,checkpoint_path=str(path),checkpoint_sha256=R.sha(path),
                 runtime_seconds=time.monotonic()-t,peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
    assert summary['checkpoint_sha256']==checkpoint_hashes[cid]
    (dest/'per_rna.json').write_text(json.dumps(records,indent=2)+'\n');(dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    summaries.append(summary);all_records.extend(records)
    (OUT/'progress.json').write_text(json.dumps(dict(completed=len(summaries),total=30,condition=cid,utc=T.utc()),indent=2)+'\n')
    print(cid,'MACRO_F1',metrics['structure']['macro_f1'],'seconds',summary['runtime_seconds'],flush=True)

for family in ['D','C']:
    state=E.initialize(family);original_encoder=state['encoder']
    for number in range(1,7):
        legacy=family+str(number);cid='old_'+legacy;root=E.DROOT if family=='D' else E.CROOT;path=root/f'checkpoints/{legacy}/best.pt'
        assert R.sha(path)==checkpoint_hashes[cid]
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        head,early,late,physics=E.modules(state,family,legacy,checkpoint)
        config=dict(generation='old12',family='DGRNA' if family=='D' else 'RiNALMo',lora=family=='D',
                    encoding='none' if number<=2 else 'binary',placement='none' if number<=2 else 'late' if number<=4 else 'early_and_late',physics=physics)
        def forward_parent(row):
            full_b,full_v=original_encoder(row['reactivity'])
            b,v=P.encode_signal(np.array(row['reactivity'],dtype=np.float64),np.array(row['validity']),'binary')
            assert np.array_equal(full_b,b) and np.array_equal(full_v,v)
            def forward_window(window):
                s,e=window['start'],window['end']
                state['encoder']=lambda ignored:(full_b[s:e],full_v[s:e])
                logits=E.forward(state,family,window,head,early,late,physics)
                return torch.sigmoid(logits).float().cpu().numpy()
            try:return W.assemble(row,forward_window)
            finally:state['encoder']=original_encoder
        score(cid,config,path,forward_parent)
        del head,early,late,checkpoint;gc.collect();torch.cuda.empty_cache()
    if family=='D':sys.modules['dgrna_audited_loader']._CACHE.clear()
    del state;gc.collect();torch.cuda.empty_cache()

for family in ['DGRNA','RiNALMo']:
    pred=P.Predictor(family,True);pred.backbone.eval().requires_grad_(False)
    for item in new_results:
        cond=item['condition']
        if cond['family']!=family:continue
        cid='new_'+cond['id'];path=RUN/'conditions'/cond['id']/'best.pt';assert R.sha(path)==checkpoint_hashes[cid]
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        own={n:p for n,p in pred.backbone.named_parameters() if 'lora_' in n};assert own.keys()==checkpoint['lora_state_dict'].keys()
        with torch.no_grad():
            for name,tensor in checkpoint['lora_state_dict'].items():own[name].copy_(tensor)
        for module in pred.backbone.modules():
            if isinstance(module,P.LoRALinear):module.enabled=cond['lora']
        head,early,late=pred.build_heads(cond['physics'],cond['encoding'])
        for mod,key in [(head,'head_state_dict'),(early,'early_state_dict'),(late,'late_state_dict')]:
            if mod is not None:mod.load_state_dict(checkpoint[key]);mod.eval().requires_grad_(False)
        config=dict(generation='new18',family=family,lora=cond['lora'],encoding=cond['encoding'],
                    placement='none' if cond['encoding']=='none' else 'early_and_late',physics=cond['physics'])
        def forward_parent(row):
            full_s,full_v=P.encode_signal(np.array(row['reactivity'],dtype=np.float64),np.array(row['validity']),cond['encoding'])
            def forward_window(window):
                s,e=window['start'],window['end']
                bpp=torch.from_numpy(np.load(OUT/'window_bpp'/f"{window['id']}_bpp.npy")).cuda().float() if cond['physics'] else None
                logits=pred.forward(window['sequence'],full_s[s:e],full_v[s:e],bpp,head,early,late)
                return torch.sigmoid(logits).float().cpu().numpy()
            return W.assemble(row,forward_window)
        score(cid,config,path,forward_parent)
        del head,early,late,checkpoint;gc.collect();torch.cuda.empty_cache()
    if family=='DGRNA':sys.modules['rnet_dgrna_loader']._CACHE.clear()
    del pred;gc.collect();torch.cuda.empty_cache()
assert len(summaries)==30 and len(all_records)==120
(OUT/'all_results.json').write_text(json.dumps(dict(status='COMPLETE',full_RNA_references=4,conditions=30,
    protocol='Common overlapping 1000 nt windows, stride 512; full-RNA greedy decode',
    signal='Measured Weeks SHAPE; full-RNA binarization before slicing',summaries=summaries,
    elapsed_seconds=time.monotonic()-started,completed_utc=T.utc()),indent=2)+'\n')
(OUT/'all_per_rna.json').write_text(json.dumps(all_records,indent=2)+'\n')
print('ALL LONG-RNA COMPARISONS COMPLETE',time.monotonic()-started,flush=True)
