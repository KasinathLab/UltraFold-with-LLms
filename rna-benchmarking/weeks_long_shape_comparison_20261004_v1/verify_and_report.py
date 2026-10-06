"""Verify complete-reference long scores and combine the explicitly mixed regimes."""
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import window_protocol as W

OUT,BENCH,RUN,T=W.OUT,W.BENCH,W.RUN,W.T
start=time.monotonic()
results=json.loads((OUT/'all_results.json').read_text());records=json.loads((OUT/'all_per_rna.json').read_text())
panel={r['id']:r for r in json.loads((OUT/'panel_with_coverage.json').read_text())}
assert results['status']=='COMPLETE' and len(results['summaries'])==30 and len(records)==120 and len(panel)==4
short=json.loads((BENCH/'weeks_measured_shape_comparison_20261004_v1/all_results.json').read_text())
short_lookup={r['condition']:r for r in short['summaries']};lookup={r['condition']:r for r in results['summaries']}
assert lookup.keys()==short_lookup.keys()
grouped={cid:[] for cid in lookup};pair_coverage={}
for rid,row in panel.items():
    L=row['length'];counts=np.zeros((L,L),dtype=np.uint8)
    for s in W.starts(L):counts[s:s+W.WINDOW,s:s+W.WINDOW]+=1
    assert np.diag(counts>0).all();pair_coverage[rid]=counts
for record in records:
    rid,cid=record['rna_id'],record['condition'];row=panel[rid];L=row['length']
    prob=np.load(record['probability_path']);counts=np.load(record['coverage_path'])
    assert prob.shape==counts.shape==(L,L) and np.array_equal(counts,pair_coverage[rid])
    assert np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1)) and not prob[counts==0].any()
    gold={tuple(p) for p in row['pairs'] if p[1]-p[0]>=4}
    assert gold=={tuple(p) for p in record['gold_pairs']}
    assert record['covered_gold_pairs']==sum(counts[i,j]>0 for i,j in gold)
    for decoder in ['structure','contact']:
        predicted=T.D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4) if decoder=='structure' else T.D.pairs_threshold(prob,.5,min_sep=4)
        assert predicted=={tuple(p) for p in record[decoder+'_pairs']}
        if decoder=='structure':
            endpoints=[i for pair in predicted for i in pair]
            assert len(endpoints)==len(set(endpoints)) and all(0<=i<j<L and j-i>=4 and counts[i,j]>0 for i,j in predicted)
        recomputed=T.pair_metrics(predicted,gold)
        assert all(abs(record[decoder][k]-v)<1e-12 for k,v in recomputed.items())
    grouped[cid].append(record)
for cid,rows in grouped.items():
    assert len(rows)==4 and {r['rna_id'] for r in rows}==set(panel)
    assert T.R.sha(Path(lookup[cid]['checkpoint_path']))==lookup[cid]['checkpoint_sha256']==short_lookup[cid]['checkpoint_sha256']
    for decoder in ['structure','contact']:
        m=lookup[cid]['metrics'][decoder]
        assert m['n_rnas']==4 and abs(m['macro_f1']-np.mean([r[decoder]['f1'] for r in rows]))<1e-12
        tp=sum(r[decoder]['tp'] for r in rows);fp=sum(r[decoder]['fp'] for r in rows);fn=sum(r[decoder]['fn'] for r in rows)
        assert [m[k] for k in ['tp','fp','fn']]==[tp,fp,fn]
        assert abs(m['micro_f1']-2*tp/(2*tp+fp+fn))<1e-12
for row in json.loads((OUT/'physics_manifest.json').read_text()):assert T.R.sha(Path(row['path']))==row['sha256']
for row in json.loads((OUT/'window_bpp_manifest.json').read_text()):assert T.R.sha(Path(row['path']))==row['sha256']
control_checks=[]
for old,new in [('old_C1','new_13_RiNALMo_loraOFF_none_physicsON'),('old_C2','new_14_RiNALMo_loraOFF_none_physicsOFF')]:
    a={r['rna_id']:r for r in grouped[old]};b={r['rna_id']:r for r in grouped[new]}
    delta=max(float(np.abs(np.load(a[rid]['probability_path'])-np.load(b[rid]['probability_path'])).max()) for rid in panel)
    assert delta==0.;control_checks.append(dict(old=old,new=new,max_probability_difference=delta))
T.verify_lock()
combined=[]
for cid in sorted(lookup):
    row=lookup[cid];s=short_lookup[cid]['metrics']['all18']['structure'];l=row['metrics']['structure']
    combined.append(dict(condition=cid,config=row['config'],short18_macro_f1=s['macro_f1'],long4_macro_f1=l['macro_f1'],
        combined22_macro_f1=(18*s['macro_f1']+4*l['macro_f1'])/22,
        regime='18 short RNAs full-sequence + 4 long RNAs common windows',checkpoint_sha256=row['checkpoint_sha256']))
(OUT/'combined22_results.json').write_text(json.dumps(dict(status='COMPLETE',conditions=combined,
    interpretation='Measured-SHAPE public benchmark; mixed length-dependent inference; not a blind evaluation'),indent=2)+'\n')
with (OUT/'comparison.tsv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=['condition','short18_macro_f1','long4_macro_f1','combined22_macro_f1'],delimiter='\t');writer.writeheader()
    for row in combined:writer.writerow({k:row[k] for k in writer.fieldnames})
verification=dict(status='PASS',conditions=30,long_RNAs=4,full_reference_predictions=120,decoder_records=240,
    windows_per_configuration=12,all_residues_covered=True,reference_pairs_not_cropped=True,
    uncovered_pairs_not_predicted=True,checkpoint_hashes_unchanged=True,frozen_control_checks=control_checks,
    elapsed_seconds=time.monotonic()-start,verified_utc=T.utc())
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')

combined_lookup={r['condition']:r for r in combined}
def new_id(n):return next(cid for cid in lookup if cid.startswith(f'new_{n:02d}_'))
def long_score(cid):return lookup[cid]['metrics']['structure']['macro_f1']
new_pairs=[(1,'DGRNA + LoRA','None'),(3,'DGRNA + LoRA','Binary SHAPE'),(5,'DGRNA + LoRA','Continuous SHAPE'),
           (7,'RiNALMo + LoRA','None'),(9,'RiNALMo + LoRA','Binary SHAPE'),(11,'RiNALMo + LoRA','Continuous SHAPE'),
           (13,'Frozen RiNALMo','None'),(15,'Frozen RiNALMo','Binary SHAPE'),(17,'Frozen RiNALMo','Continuous SHAPE')]
old_pairs=[('D1','DGRNA + LoRA','None'),('D3','DGRNA + LoRA','Late binary SHAPE'),('D5','DGRNA + LoRA','Early + late binary SHAPE'),
           ('C1','Frozen RiNALMo','None'),('C3','Frozen RiNALMo','Late binary SHAPE'),('C5','Frozen RiNALMo','Early + late binary SHAPE')]
lines=['# Four long Weeks RNAs: all 30 fixed models','',
       'All four previously excluded records were scored using measured experimental SHAPE and their complete reference structures. Both backbones use the same explicit window protocol; this is a separate comparison from the 18 full-sequence short RNAs.','',
       '## Protocol','',
       '- Window length 1,000 nt; stride 512 nt; final window anchored at the RNA end. Every residue is included.',
       '- Binary SHAPE is ranked once across the complete RNA before slicing. Continuous published values and validity masks are sliced without recalibration.',
       '- Each physics-ON model receives slices from the same full-RNA sequence-only BPP matrix. No SHAPE or gold structure enters physics generation.',
       '- Overlap probabilities are averaged only over windows containing the pair. Unobserved pairs have probability zero and explicit zero coverage.',
       '- Full-RNA structure scoring uses the original greedy single-partner decoder for lengths >600, tau .5, minimum separation 4. All reference pairs, including pseudoknots and unobservable long-range pairs, remain in scoring.',
       '- Original dev-selected checkpoints are fixed; no retraining, parameter changes, threshold tuning or selection on these four RNAs.','',
       '## Reference-pair coverage','',
       '| RNA | Length | Windows | Observable gold pairs | Maximum possible recall from coverage |',
       '|---|---:|---:|---:|---:|']
for rid,row in panel.items():lines.append(f'| {rid} | {row["length"]} | {row["window_count"]} | {row["gold_pairs_covered_by_a_window"]}/{row["gold_pairs_total"]} | {row["maximum_recall_from_pair_coverage"]:.2%} |')
lines+=['','The 23S RNA has 13 gold pairs that never appear together in a window. These are retained as potential false negatives. The other three RNAs have complete reference-pair coverage. Windows still limit backbone context even where a pair is observable.','',
        '## New 18: long-four structural macro-F1','',
        '| IDs ON / OFF | Model | Measured SHAPE input | Physics ON | Physics OFF |',
        '|---|---|---|---:|---:|']
for n,model,signal in new_pairs:lines.append(f'| {n}/{n+1} | {model} | {signal} | {long_score(new_id(n)):.4f} | {long_score(new_id(n+1)):.4f} |')
lines+=['','## Previous 12: long-four structural macro-F1','',
        '| IDs ON / OFF | Model | Measured SHAPE placement | Physics ON | Physics OFF |',
        '|---|---|---|---:|---:|']
for c,model,signal in old_pairs:
    other=c[0]+str(int(c[1:])+1);lines.append(f'| {c}/{other} | {model} | {signal} | {long_score("old_"+c):.4f} | {long_score("old_"+other):.4f} |')
best_long=max(combined,key=lambda r:r['long4_macro_f1']);best_combined=max(combined,key=lambda r:r['combined22_macro_f1'])
lines+=['','## Full 22-RNA aggregate, explicitly mixed inference','',
        'The combined macro-F1 averages all 22 per-RNA F1 scores equally: 18 short full-sequence results plus four long windowed results. It is not an all-full-sequence evaluation.','',
        f'- Highest long-four score: {best_long["condition"]}, **{best_long["long4_macro_f1"]:.4f}**.',
        f'- Highest combined-22 score: {best_combined["condition"]}, **{best_combined["combined22_macro_f1"]:.4f}**.','',
        '| Configuration | Short 18, full sequence | Long 4, windows | Combined 22 |',
        '|---|---:|---:|---:|']
for row in combined:lines.append(f'| {row["condition"]} | {row["short18_macro_f1"]:.4f} | {row["long4_macro_f1"]:.4f} | {row["combined22_macro_f1"]:.4f} |')
lines+=['','## Individual long-RNA scores','',
        '| Configuration | ecoli_23S | cdiff_16S | hvol_16S | ecoli_16S |',
        '|---|---:|---:|---:|---:|']
for cid in sorted(grouped):
    values={r['rna_id']:r['structure']['f1'] for r in grouped[cid]}
    lines.append('| '+cid+' | '+' | '.join(f'{values[rid]:.4f}' for rid in panel)+' |')
lines+=['','## Exposure, interpretation and verification','',
        '- These are four related public ribosomal-RNA benchmarks, one seed per trained condition. No significance or blind family-generalization claim follows from this panel.',
        '- Exact/containment exposure details were audited before inference and retained in panel_long4.json. Foundation-model pretraining exposure remains unknown. The short-panel exposure warnings continue to apply to the combined score.',
        '- Measured SHAPE replaces the training-time reactivity source. Raw continuous SHAPE differs in assay/scale from predicted RNet 2A3 training.',
        '- Independently verified all 120 probability maps and complete-reference predictions, 240 decoder metric records, window coverage, BPP hashes and all 30 fixed checkpoint hashes.',
        '- Old frozen no-reactivity C1/C2 and new no-reactivity controls 13/14 again produced bit-identical probability maps.',
        '- Source: the same pinned published patteRNA Weeks dataset used for the short comparison. Original data and all excluded-reference pairs are preserved.','',
        'Evidence: comparison.tsv, combined22_results.json, all_per_rna.json, predictions/, protocol.json, physics_manifest.json, window_bpp_manifest.json, verification.json and SHA256SUMS.','']
(OUT/'COMPARISON_REPORT.md').write_text('\n'.join(lines))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,6))
for ax,title,items,new in [(axes[0],'New 18',new_pairs,True),(axes[1],'Previous 12',old_pairs,False)]:
    values=[];labels=[]
    for key,model,signal in items:
        c1=new_id(key) if new else 'old_'+key;c2=new_id(key+1) if new else 'old_'+key[0]+str(int(key[1:])+1)
        values.append([long_score(c1),long_score(c2)]);labels.append(model+' / '+signal.replace(' SHAPE',''))
    arr=np.array(values);ax.imshow(arr,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks([0,1],['Physics ON','Physics OFF']);ax.set_yticks(range(len(labels)),labels,fontsize=9);ax.set_title(title)
    for i in range(len(labels)):
        for j in range(2):ax.text(j,i,f'{arr[i,j]:.4f}',ha='center',va='center',color='white' if arr[i,j]<.65 else 'black')
fig.suptitle('Four long Weeks RNAs: measured SHAPE, common windows, full-reference macro-F1')
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'long_rna_comparison.png',dpi=200,bbox_inches='tight');fig.savefig(OUT/'long_rna_comparison.pdf',bbox_inches='tight');plt.close(fig)
with (OUT/'SHA256SUMS').open('w') as f:
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS' and p.suffix not in ['.log','.pyc']:
            f.write(T.R.sha(p)+'  '+str(p.relative_to(OUT))+'\n')
print('LONG VERIFICATION PASSED',json.dumps(verification),flush=True)
print('BEST LONG',best_long['condition'],best_long['long4_macro_f1'],flush=True)
print('BEST COMBINED',best_combined['condition'],best_combined['combined22_macro_f1'],flush=True)
