"""Thirty fixed dev-selected checkpoints, measured Weeks SHAPE, common scoring."""
import csv
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

OUT=Path(__file__).resolve().parent;BENCH=OUT.parent;RUN=BENCH/'rnet_training_20261003_v1'
sys.path.insert(0,str(RUN/'src'))
import train as T
sys.path.insert(0,str(BENCH/'structure_decoder_reeval_20261002_v1'))
import reevaluate as E

P,D,R=T.P,T.D,T.R
torch.manual_seed(20260912)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(4)
T.verify_lock()
panel=json.loads((OUT/'panel_all22.json').read_text());rows=[r for r in panel if r['primary_common_panel']]
assert len(rows)==18 and all(r['length']<=1022 for r in rows)
physics={r['rna_id']:r for r in json.loads((OUT/'physics_manifest.json').read_text())}
for row in rows:
    item=physics[row['id']];assert R.sha(Path(item['bpp_path']))==item['bpp_sha256']
E.BPP=OUT/'bpp'
manifest=[];all_records=[];summaries=[]
old_expected={r['condition']:r['checkpoint_sha256'] for r in json.loads((BENCH/'structure_decoder_reeval_20261002_v1/diagnostics/summary.json').read_text())}
new_results=json.loads((RUN/'final_results.json').read_text());assert new_results['status']=='COMPLETE' and len(new_results['conditions'])==18
started=time.monotonic()

def save_score(cid,config,checkpoint_path,forward):
    destination=OUT/'predictions'/cid
    destination.mkdir(parents=True,exist_ok=False)
    local=[];start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for row in rows:
            rid=row['id'];L=row['length']
            logits=forward(row)
            assert logits.shape==(L,L) and torch.isfinite(logits).all()
            values=logits.float().cpu().numpy();prob=torch.sigmoid(logits.float()).cpu().numpy()
            np.save(destination/f'{rid}.logits.npy',values,allow_pickle=False)
            np.save(destination/f'{rid}.prob.npy',prob,allow_pickle=False)
            structural=D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
            contact=D.pairs_threshold(prob,.5,min_sep=4)
            E.validate_structure(structural,L);assert structural<=contact
            gold={(i,j) for i,j in row['pairs'] if j-i>=4}
            local.append(dict(condition=cid,rna_id=rid,length=L,
                measured_coverage=row['measured_coverage'],exact_training_overlap=bool(row['exact_train_ids']),
                training_containment_overlap=bool(row['training_records_containing_panel_sequence'] or row['training_sequences_contained_in_panel']),
                reference_crossing_pairs=row['crossing_reference_pairs'],gold_pairs=[list(p) for p in sorted(gold)],
                structure=T.pair_metrics(structural,gold),contact=T.pair_metrics(contact,gold),
                structure_pairs=[list(p) for p in sorted(structural)],contact_pairs=[list(p) for p in sorted(contact)],
                logits_path=str(destination/f'{rid}.logits.npy'),probability_path=str(destination/f'{rid}.prob.npy')))
    subsets={'all18':local,'no_exact_training_overlap':[r for r in local if not r['exact_training_overlap']],
             'no_exact_or_containment_training_overlap':[r for r in local if not r['exact_training_overlap'] and not r['training_containment_overlap']]}
    metrics={}
    for subset,chosen in subsets.items():
        assert chosen
        metrics[subset]={}
        for name in ['structure','contact']:
            tp=sum(r[name]['tp'] for r in chosen);fp=sum(r[name]['fp'] for r in chosen);fn=sum(r[name]['fn'] for r in chosen)
            metrics[subset][name]=dict(n_rnas=len(chosen),macro_f1=float(np.mean([r[name]['f1'] for r in chosen])),
                macro_precision=float(np.mean([r[name]['precision'] for r in chosen])),macro_recall=float(np.mean([r[name]['recall'] for r in chosen])),
                micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,tp=tp,fp=fp,fn=fn)
    result=dict(condition=cid,config=config,metrics=metrics,checkpoint_path=str(checkpoint_path),
                checkpoint_sha256=R.sha(checkpoint_path),runtime_seconds=time.monotonic()-start,
                peak_vram_gb=torch.cuda.max_memory_allocated()/1024**3)
    (destination/'per_rna.json').write_text(json.dumps(local,indent=2)+'\n')
    (destination/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    all_records.extend(local);summaries.append(result)
    print(cid,'STRUCTURE_F1',metrics['all18']['structure']['macro_f1'],'n=18',flush=True)
    (OUT/'progress.json').write_text(json.dumps(dict(completed_conditions=len(summaries),total_conditions=30,condition=cid,utc=T.utc()),indent=2)+'\n')

for family in ['D','C']:
    state=E.initialize(family)
    for i in range(1,7):
        legacy_id=family+str(i);cid='old_'+legacy_id
        root=E.DROOT if family=='D' else E.CROOT;path=root/f'checkpoints/{legacy_id}/best.pt'
        assert R.sha(path)==old_expected[legacy_id]
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        head,early,late,enabled=E.modules(state,family,legacy_id,checkpoint)
        for row in rows:
            binary,valid=state['encoder'](row['reactivity'])
            common_binary,common_valid=P.encode_signal(np.array(row['reactivity']),np.array(row['validity']),'binary')
            assert np.array_equal(binary,common_binary) and np.array_equal(valid,common_valid)
        config=dict(generation='historical12',family='DGRNA' if family=='D' else 'RiNALMo',lora=family=='D',
            encoding='none' if i<=2 else 'binary',placement='none' if i<=2 else 'late' if i<=4 else 'early_and_late',physics=enabled,
            training_signal='None' if i<=2 else 'Gold-structure-derived synthetic proxy',inference_signal='Measured Weeks SHAPE')
        def forward(row):
            return E.forward(state,family,row,head,early,late,enabled)
        save_score(cid,config,path,forward)
        del head,early,late,checkpoint;gc.collect();torch.cuda.empty_cache()
    if family=='D':sys.modules['dgrna_audited_loader']._CACHE.clear()
    del state;gc.collect();torch.cuda.empty_cache()

for family in ['DGRNA','RiNALMo']:
    pred=P.Predictor(family,True)
    pred.backbone.eval().requires_grad_(False)
    for item in new_results['conditions']:
        cond=item['condition']
        if cond['family']!=family:continue
        cid='new_'+cond['id'];path=RUN/'conditions'/cond['id']/'best.pt'
        assert R.sha(path)==item['best_checkpoint_sha256']
        checkpoint=torch.load(path,map_location='cpu',weights_only=False)
        assert checkpoint['condition']==cond and not checkpoint['smoke']
        own={n:p for n,p in pred.backbone.named_parameters() if 'lora_' in n}
        assert own.keys()==checkpoint['lora_state_dict'].keys()
        with torch.no_grad():
            for name,tensor in checkpoint['lora_state_dict'].items():own[name].copy_(tensor)
        for module in pred.backbone.modules():
            if isinstance(module,P.LoRALinear):module.enabled=cond['lora']
        head,early,late=pred.build_heads(cond['physics'],cond['encoding'])
        for mod,key in [(head,'head_state_dict'),(early,'early_state_dict'),(late,'late_state_dict')]:
            if mod is not None:mod.load_state_dict(checkpoint[key]);mod.eval().requires_grad_(False)
        config=dict(generation='new18',family=family,lora=cond['lora'],encoding=cond['encoding'],
            placement='none' if cond['encoding']=='none' else 'early_and_late',physics=cond['physics'],
            training_signal='None' if cond['encoding']=='none' else 'Sequence-predicted RNet 2A3',inference_signal='Measured Weeks SHAPE')
        def forward(row):
            s,v=P.encode_signal(np.array(row['reactivity']),np.array(row['validity']),cond['encoding'])
            bpp=torch.from_numpy(np.load(physics[row['id']]['bpp_path'])).cuda().float() if cond['physics'] else None
            return pred.forward(row['sequence'],s,v,bpp,head,early,late)
        save_score(cid,config,path,forward)
        del head,early,late,checkpoint;gc.collect();torch.cuda.empty_cache()
    if family=='DGRNA':sys.modules['rnet_dgrna_loader']._CACHE.clear()
    del pred;gc.collect();torch.cuda.empty_cache()

assert len(summaries)==30 and len(all_records)==30*18
for result in summaries:
    assert R.sha(Path(result['checkpoint_path']))==result['checkpoint_sha256']
(OUT/'all_results.json').write_text(json.dumps(dict(status='COMPLETE',input_signal='Measured Weeks SHAPE',
    full_length_common_RNAs=18,conditions=30,selection='Original dev-selected best checkpoints; no tuning on Weeks panel',
    tau=.5,min_sep=4,decoder='Nested DP <=600, greedy above600; reference pseudoknots retained',
    summaries=summaries,elapsed_seconds=time.monotonic()-started,completed_utc=T.utc()),indent=2)+'\n')
(OUT/'all_per_rna.json').write_text(json.dumps(all_records,indent=2)+'\n')
fields=['condition','family','lora','encoding','placement','physics','macro_f1_all18','macro_f1_no_exact_train','macro_f1_no_exact_or_containment_train']
with (OUT/'comparison.tsv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=fields,delimiter='\t');writer.writeheader()
    for r in summaries:
        c=r['config'];writer.writerow(dict(condition=r['condition'],family=c['family'],lora=c['lora'],encoding=c['encoding'],placement=c['placement'],physics=c['physics'],
            macro_f1_all18=r['metrics']['all18']['structure']['macro_f1'],
            macro_f1_no_exact_train=r['metrics']['no_exact_training_overlap']['structure']['macro_f1'],
            macro_f1_no_exact_or_containment_train=r['metrics']['no_exact_or_containment_training_overlap']['structure']['macro_f1']))
print('ALL 30 MEASURED-SHAPE COMPARISONS COMPLETE',time.monotonic()-started,flush=True)
