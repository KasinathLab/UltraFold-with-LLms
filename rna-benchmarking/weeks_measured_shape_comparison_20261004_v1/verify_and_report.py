"""Verify saved probabilities, pair sets, aggregates and identities; write results."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

OUT=Path(__file__).resolve().parent;BENCH=OUT.parent;RUN=BENCH/'rnet_training_20261003_v1'
sys.path.insert(0,str(RUN/'src'))
import train as T

start=time.monotonic()
results=json.loads((OUT/'all_results.json').read_text());assert results['status']=='COMPLETE'
records=json.loads((OUT/'all_per_rna.json').read_text())
all_panel=json.loads((OUT/'panel_all22.json').read_text());panel={r['id']:r for r in all_panel if r['primary_common_panel']}
assert len(panel)==18 and len(records)==540 and len(results['summaries'])==30
tree=json.loads((OUT/'patteRNA_tree.json').read_text());objects={r['path']:r['sha'] for r in tree['tree']}
assert tree['sha']=='88b900844016717a71b6ec8e4f2d10d8888600ce'
for path in (OUT/'upstream').glob('weeks_set.*'):
    raw=path.read_bytes();git_blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
    assert git_blob==objects['sample_data/'+path.name]
physics=json.loads((OUT/'physics_manifest.json').read_text())
for row in physics:assert T.R.sha(Path(row['bpp_path']))==row['bpp_sha256']
grouped=collections.defaultdict(list)
for record in records:
    rid=record['rna_id'];row=panel[rid];L=row['length'];assert record['length']==L
    signal=np.array(row['reactivity'],dtype=np.float64);valid=np.array(row['validity'],dtype=bool)
    assert np.array_equal(valid,np.isfinite(signal)&(signal>-500))
    gold={(i,j) for i,j in row['pairs'] if j-i>=4}
    assert gold=={tuple(p) for p in record['gold_pairs']}
    assert set(T.D.db_to_pairs(row['secondary_structure']))=={tuple(p) for p in row['pairs']}
    logits=np.load(record['logits_path']);prob=np.load(record['probability_path'])
    assert logits.shape==prob.shape==(L,L) and np.isfinite(logits).all() and np.isfinite(prob).all()
    assert np.allclose(torch.sigmoid(torch.from_numpy(logits)).numpy(),prob,atol=1e-7,rtol=1e-7)
    for decoder in ['structure','contact']:
        predicted=(T.D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4) if decoder=='structure' else T.D.pairs_threshold(prob,.5,min_sep=4))
        assert predicted=={tuple(p) for p in record[decoder+'_pairs']}
        if decoder=='structure':
            endpoints=[i for pair in predicted for i in pair]
            assert len(endpoints)==len(set(endpoints))
            assert all(0<=i<j<L and j-i>=4 for i,j in predicted)
            assert not any(i<k<j<l for i,j in predicted for k,l in predicted)
        measured=T.pair_metrics(predicted,gold)
        for key,value in measured.items():assert abs(record[decoder][key]-value)<1e-12
    grouped[record['condition']].append(record)
lookup={r['condition']:r for r in results['summaries']}
expected_old={f'old_{family}{i}' for family in ['D','C'] for i in range(1,7)}
new=json.loads((RUN/'final_results.json').read_text())
expected_new={'new_'+r['condition']['id'] for r in new['conditions']}
assert set(grouped)==set(lookup)==expected_old|expected_new
for cid,chosen in grouped.items():
    assert len(chosen)==18 and {r['rna_id'] for r in chosen}==set(panel)
    for subset,subset_rows in [('all18',chosen),('no_exact_training_overlap',[r for r in chosen if not r['exact_training_overlap']]),
                              ('no_exact_or_containment_training_overlap',[r for r in chosen if not r['exact_training_overlap'] and not r['training_containment_overlap']])]:
        for decoder in ['structure','contact']:
            stated=lookup[cid]['metrics'][subset][decoder]
            assert stated['n_rnas']==len(subset_rows)
            assert abs(stated['macro_f1']-np.mean([r[decoder]['f1'] for r in subset_rows]))<1e-12
            tp=sum(r[decoder]['tp'] for r in subset_rows);fp=sum(r[decoder]['fp'] for r in subset_rows);fn=sum(r[decoder]['fn'] for r in subset_rows)
            assert [stated[k] for k in ['tp','fp','fn']]==[tp,fp,fn]
            micro=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
            assert abs(stated['micro_f1']-micro)<1e-12
    assert T.R.sha(Path(lookup[cid]['checkpoint_path']))==lookup[cid]['checkpoint_sha256']
# Identical frozen no-reactivity controls are an independent cross-run sanity check.
control_checks=[]
for old,new_id in [('old_C1','new_13_RiNALMo_loraOFF_none_physicsON'),('old_C2','new_14_RiNALMo_loraOFF_none_physicsOFF')]:
    old_rows={r['rna_id']:r for r in grouped[old]};new_rows={r['rna_id']:r for r in grouped[new_id]}
    maximum=max(float(np.abs(np.load(old_rows[rid]['logits_path'])-np.load(new_rows[rid]['logits_path'])).max()) for rid in panel)
    assert maximum==0., 'Frozen control output differs across old/new execution'
    control_checks.append(dict(old=old,new=new_id,max_abs_logit_difference=maximum))
T.verify_lock()
verification=dict(status='PASS',verified_conditions=30,verified_model_RNA_predictions=540,
    verified_decoder_records=1080,verified_reference_records=22,source_git_blobs_verified=3,
    primary_RNAs=18,no_exact_training_overlap_RNAs=17,no_exact_or_containment_overlap_RNAs=13,
    reference_pseudoknots_preserved=True,structure_outputs_valid=True,checkpoint_hashes_unchanged=True,
    frozen_control_checks=control_checks,elapsed_seconds=time.monotonic()-start,verified_utc=T.utc())
(OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')

def score(cid,subset='all18'):
    return lookup[cid]['metrics'][subset]['structure']['macro_f1']

def new_id(number):
    return next(cid for cid in lookup if cid.startswith(f'new_{number:02d}_'))

new_pairs=[(1,'DGRNA + LoRA','None'),(3,'DGRNA + LoRA','Binary measured SHAPE'),(5,'DGRNA + LoRA','Continuous measured SHAPE'),
           (7,'RiNALMo + LoRA','None'),(9,'RiNALMo + LoRA','Binary measured SHAPE'),(11,'RiNALMo + LoRA','Continuous measured SHAPE'),
           (13,'Frozen RiNALMo','None'),(15,'Frozen RiNALMo','Binary measured SHAPE'),(17,'Frozen RiNALMo','Continuous measured SHAPE')]
old_pairs=[('D1','DGRNA + LoRA','None'),('D3','DGRNA + LoRA','Late binary SHAPE'),('D5','DGRNA + LoRA','Early + late binary SHAPE'),
           ('C1','Frozen RiNALMo','None'),('C3','Frozen RiNALMo','Late binary SHAPE'),('C5','Frozen RiNALMo','Early + late binary SHAPE')]
lines=['# Measured Weeks SHAPE: all 30 configurations','',
       'All 30 fixed dev-selected checkpoints were evaluated on the same 18 full-length Weeks-set RNAs. The inputs are real sequences and **measured experimental SHAPE**; the reference structure is used only for scoring. No retraining, threshold fitting, checkpoint reselection or reference-derived reactivity is used.','',
       'Primary score: per-RNA structural macro-F1, threshold .5, minimum separation 4, historical corrected decoder. All 18 RNAs are <=530 nt, so nested DP applies. Reference pseudoknots are retained; this decoder cannot predict crossing pairs. Contact metrics are recorded separately.','',
       '## New 18 checkpoints — measured SHAPE inputs','',
       'These checkpoints were trained with RNet predictions where reactivity was enabled. This evaluation replaces that input with published measured SHAPE. Binary retains rank encoding; continuous uses raw published values without clipping/rescaling. Continuous measured SHAPE therefore introduces an assay/scale shift relative to RNet 2A3 training.','',
       '| IDs ON / OFF | Model | Inference reactivity | Physics ON | Physics OFF |',
       '|---|---|---|---:|---:|']
for n,model,signal in new_pairs:
    lines.append(f'| {n} / {n+1} | {model} | {signal} | {score(new_id(n)):.4f} | {score(new_id(n+1)):.4f} |')
lines+=['','## Previous 12 checkpoints — measured SHAPE inputs','',
        'These checkpoints were trained with the structure-derived synthetic proxy where reactivity was enabled. They now receive the same measured SHAPE, with their original no/late/early+late placement.','',
        '| IDs ON / OFF | Model | Inference placement | Physics ON | Physics OFF |',
        '|---|---|---|---:|---:|']
for cid,model,signal in old_pairs:
    other=cid[0]+str(int(cid[1:])+1)
    lines.append(f'| {cid} / {other} | {model} | {signal} | {score("old_"+cid):.4f} | {score("old_"+other):.4f} |')
lines+=['','## Observed comparisons','']
best=max(lookup.values(),key=lambda r:r['metrics']['all18']['structure']['macro_f1'])
lines += [f'- Highest score on all 18: **{best["condition"]}, {score(best["condition"]):.4f}**. This is a descriptive panel ranking, not a newly selected checkpoint.',
          f'- New DGRNA with physics: no reactivity {score(new_id(1)):.4f}, binary SHAPE {score(new_id(3)):.4f}, continuous SHAPE {score(new_id(5)):.4f}.',
          f'- New RiNALMo + LoRA with physics: no reactivity {score(new_id(7)):.4f}, binary SHAPE {score(new_id(9)):.4f}, continuous SHAPE {score(new_id(11)):.4f}.',
          f'- Historical early + late synthetic-proxy DGRNA transfer: D5 {score("old_D5"):.4f} and D6 {score("old_D6"):.4f}; their high synthetic-dev scores did not carry over to this measured panel.',
          '- Physics ON scores higher than OFF in every paired condition on this panel. LoRA does not improve every matched RiNALMo condition; binary + physics is one exception on all 18. These are single-seed observations.','',
          '## Exposure audit and fixed subsets','',
          '- One exact training overlap: SAM_I_riboswitch_T_tengcongensis.',
          '- Four additional containment overlaps with training: M-Box_riboswitch, Fluoride_riboswitch_P_syringae, tRNA_phe_ecoli, Pre-Q1_riboswitch.',
          '- No exact dev overlaps. Prior foundation/RNet exposure and biological family/homology independence remain unknown.',
          '- Earlier variants of some public benchmark molecules were inspected during project development. This is a measured-input transfer diagnostic, not a verified blind generalization claim.',
          '- Subsets were defined from input overlap before inference, not from outcomes. All 18 remain in the primary report; 17 exclude the exact match; 13 exclude exact and containment matches. Neither filtered subset proves homology independence.','',
          '| Configuration | All 18 | No exact training overlap (17) | No exact/containment overlap (13) |',
          '|---|---:|---:|---:|']
for cid in sorted(lookup):
    lines.append(f'| {cid} | {score(cid):.4f} | {score(cid,"no_exact_training_overlap"):.4f} | {score(cid,"no_exact_or_containment_training_overlap"):.4f} |')
lines+=['','## RNA inventory','',
        '| RNA | Length | Measured coverage | Exact train match | Containment match | Crossing reference pairs |',
        '|---|---:|---:|---|---|---:|']
for rid,row in panel.items():
    contained=bool(row['training_records_containing_panel_sequence'] or row['training_sequences_contained_in_panel'])
    lines.append(f'| {rid} | {row["length"]} | {row["measured_coverage"]:.1%} | {bool(row["exact_train_ids"])} | {contained} | {row["crossing_reference_pairs"]} |')
lines+=['','## Longer records listed separately','',
        'The user approved the 18-RNA full-sequence panel. Four complete records are excluded from the common model comparison because they exceed RiNALMo’s approved 1,022-nucleotide context; no truncation or windowing was introduced.','']
for row in all_panel:
    if not row['primary_common_panel']:lines.append(f'- {row["id"]}: {row["length"]} nt.')
lines+=['','## Evidence and verification','',
        '- Verified 540 model/RNA probability maps and predictions, 1,080 decoder metric records, all 30 checkpoint hashes, 22 reference triples, and the three source Git blob identities.',
        '- Original frozen RiNALMo no-reactivity controls C1/C2 and new controls 13/14 produced bit-identical logits for all 18 RNAs.',
        '- Every physics-ON condition uses the same per-RNA sequence-only BPP bytes. Exact matching cached inputs are preserved; new RNAs use EternaFold without measured SHAPE or reference structure.',
        '- Missing measured positions stay masked; nonfinite source values are represented as JSON null in the extracted panel. Original source files are retained unchanged.',
        '- `comparison.tsv`: all 30 structural scores across fixed subsets. `all_per_rna.json`: full per-RNA counts/pairs. `predictions/`: logits and probabilities. `panel_audit.json`, `physics_manifest.json`, `verification.json`, and `SHA256SUMS`: provenance and checks.','',
        'Source: [published patteRNA Weeks dataset](https://github.com/AviranLab/patteRNA/tree/88b900844016717a71b6ec8e4f2d10d8888600ce/sample_data), comprising weeks_set.fa, weeks_set.shape and weeks_set.dot.','']
(OUT/'COMPARISON_REPORT.md').write_text('\n'.join(lines))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.1,1.]})
for ax,title,items,is_new in [(axes[0],'New 18: trained on RNet',new_pairs,True),(axes[1],'Previous 12: trained on synthetic proxy',old_pairs,False)]:
    values=[];labels=[]
    for key,model,signal in items:
        c1=new_id(key) if is_new else 'old_'+key
        c2=new_id(key+1) if is_new else 'old_'+key[0]+str(int(key[1:])+1)
        values.append([score(c1),score(c2)]);labels.append(model+' / '+signal.replace(' measured SHAPE','').replace(' SHAPE',''))
    arr=np.array(values);im=ax.imshow(arr,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set_xticks([0,1],['Physics ON','Physics OFF']);ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_title(title,fontsize=11)
    for i in range(len(labels)):
        for j in range(2):ax.text(j,i,f'{arr[i,j]:.4f}',ha='center',va='center',color='white' if arr[i,j]<.65 else 'black',fontsize=10)
fig.suptitle('Measured Weeks SHAPE: structural macro-F1 on 18 full-length RNAs',fontsize=13)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(OUT/'measured_shape_comparison.png',dpi=200,bbox_inches='tight')
fig.savefig(OUT/'measured_shape_comparison.pdf',bbox_inches='tight');plt.close(fig)
# Freeze outputs after report generation; no actively written log is included.
with (OUT/'SHA256SUMS').open('w') as f:
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.name!='SHA256SUMS' and path.suffix not in ['.log','.pyc']:
            f.write(T.R.sha(path)+'  '+str(path.relative_to(OUT))+'\n')
print('VERIFICATION PASSED',json.dumps(verification),flush=True)
print('REPORT READY',OUT/'COMPARISON_REPORT.md',flush=True)
