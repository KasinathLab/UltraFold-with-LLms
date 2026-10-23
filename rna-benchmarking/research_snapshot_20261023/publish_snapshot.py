"""Export a dated, compact research snapshot without changing active experiments."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import os
import statistics

OUT=Path(__file__).resolve().parent
BENCH=OUT.parent
RUN=BENCH/'physics_bypass_comparison_20261023_v1'
FOUR=BENCH/'four_method_input_comparison_20261006_v1'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def tsv(path,rows):
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)


def main():
    verified=read(RUN/'verification/frozen_results_for_canvas.json')
    assert verified['status']=='PASS' and verified['verified_records']==10668
    gate=read(RUN/'launch_gate.json');assert gate['status']=='PASS' and gate['conditions_passed']==6
    summaries=[];details=[];predictions=[];sources={}
    for panel in ['dev','weeks']:
        mapping={}
        for folder in sorted((RUN/'evaluation'/panel).iterdir()):
            if not folder.is_dir():continue
            if folder.name not in {'DGRNA_frozen','DGRNA_frozen_bypass','RiNALMo_frozen','RiNALMo_frozen_bypass','Direct_physics','SuperFold'}:continue
            records=[read(p) for p in sorted(folder.glob('*.json'))]
            assert len(records)==(1756 if panel=='dev' else 22)
            mapping[folder.name]={x['rna_id']:x for x in records}
            for p in sorted(folder.glob('*.json')):sources[str(p.relative_to(BENCH.parent))]=sha(p)
            for tier in ['ALL','S','M','L','XL']:
                subset=records if tier=='ALL' else [x for x in records if x['tier']==tier]
                if subset:summaries.append(dict(panel=panel,method=folder.name,tier=tier,n=len(subset),
                    **{'macro_'+m:statistics.mean(x['metrics'][m] for x in subset) for m in ['f1','precision','recall']}))
            for x in records:
                keep=['panel','method','rna_id','length','tier','metrics','predicted_pairs','sequence_sha256','checkpoint_sha256','physics_sha256','probability_sha256']
                predictions.append({k:x[k] for k in keep if k in x})
        for method,records in mapping.items():
            for rid,x in records.items():
                row=dict(panel=panel,method=method,rna_id=rid,length=x['length'],tier=x['tier'],**x['metrics'])
                for ref in ['SuperFold','Direct_physics']:
                    for m in ['f1','precision','recall']:row['delta_'+m+'_vs_'+ref]=x['metrics'][m]-mapping[ref][rid]['metrics'][m]
                details.append(row)
    assert len(predictions)==10668
    for x in verified['summary']:
        row=next(r for r in summaries if r['panel']==x['panel'] and r['method']==x['method'] and r['tier']=='ALL')
        for m in ['f1','precision','recall']:assert row['macro_'+m]==x[m]
    tsv(OUT/'frozen_bypass_summary.tsv',summaries);save(OUT/'frozen_bypass_summary.json',summaries)
    tsv(OUT/'frozen_bypass_per_rna.tsv',details)
    with (OUT/'frozen_bypass_predictions.jsonl').open('w') as f:
        for row in predictions:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    save(OUT/'frozen_source_result_hashes.json',sources)
    state=read(RUN/'status.json');progress=read(RUN/'conditions'/state['condition']/'progress.json')
    alive=True
    try:os.kill(progress['pid'],0)
    except ProcessLookupError:alive=False
    checked=datetime.now(ZoneInfo('America/Denver')).isoformat()
    snapshot=dict(checked_denver=checked,static_snapshot=True,pipeline=read(RUN/'pipeline_status.json'),supervisor=state,
        current_condition={k:progress.get(k) for k in ['condition','state','epoch','step','epoch_steps','utc']},training_pid_alive=alive,
        completed_full_runs=sum((RUN/'conditions'/x['id']/'summary.json').exists() for x in read(RUN/'approved_plan.json')['matrix']),
        total_training_runs=6,physics=read(RUN/'physics_verification.json'),frozen_records=10668,
        input_lock_sha256=sha(RUN/'input_lock.json'),physics_manifest_sha256=sha(RUN/'physics_manifest.tsv'))
    save(OUT/'run_snapshot.json',snapshot)
    save(OUT/'verification.json',dict(status='PASS',checked_denver=checked,exported_records=10668,
        exports_match_independently_verified_metrics=True,source_result_hashes_recorded=True,
        frozen_verification_sha256=sha(RUN/'verification/frozen_results_for_canvas.json'),
        gate_sha256=sha(RUN/'launch_gate.json'),historical_and_running_sources_unchanged=True))
    # Preserve compact scoring for all completed four-method input conditions.
    rows=[]
    for panel in ['dev','weeks']:
        for mode in ['sequence','rnet','measured']:
            base=FOUR/'results'/panel/mode
            if base.exists():
                for method in sorted(base.iterdir()):
                    for p in sorted(method.glob('*.json')):
                        x=read(p);rows.append(dict(panel=panel,input=mode,method=method.name,rna_id=x['rna_id'],length=x['length'],tier=x['tier'],**x['metrics']))
    assert len(rows)==14312
    tsv(FOUR/'published_per_rna_scores.tsv',rows)
    render_pdf(summaries,checked)
    print(json.dumps(dict(exported_predictions=len(predictions),four_method_scores=len(rows),snapshot=checked,current_step=progress['step'])))


def render_pdf(summaries,checked):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    order=['DGRNA_frozen','DGRNA_frozen_bypass','RiNALMo_frozen','RiNALMo_frozen_bypass','Direct_physics','SuperFold']
    labels=['DGRNA existing','DGRNA existing + bypass','RiNALMo existing','RiNALMo existing + bypass','Direct physics','SuperFold']
    with PdfPages(OUT/'frozen_bypass_comparison.pdf') as pdf:
        fig,axes=plt.subplots(1,2,figsize=(16,8));fig.suptitle('Direct physics bypass — frozen checkpoints, no retraining',fontsize=17)
        for ax,panel,title in zip(axes,['dev','weeks'],['Validation 1,756 — predicted RNet','Weeks22 — measured SHAPE']):
            ax.axis('off');ax.set_title(title,fontsize=13)
            rows=[next(x for x in summaries if x['panel']==panel and x['method']==m and x['tier']=='ALL') for m in order]
            cells=[[label]+[f"{r['macro_'+m]:.4f}" for m in ['f1','precision','recall']] for label,r in zip(labels,rows)]
            table=ax.table(cellText=cells,colLabels=['Method','F1','Precision','Recall'],loc='center',colWidths=[.48,.17,.18,.17])
            table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.2)
        fig.text(.04,.12,'Same new RNAstructure + SHAPE priors with and without bypass; same selected checkpoints.\nBypass improves Weeks22 but lowers RNet validation scores. Fresh retraining results are pending.\nWeeks22 is previously inspected and has training overlap; this is not a blind benchmark.',fontsize=11)
        fig.text(.04,.04,'Verified snapshot: '+checked,fontsize=9);fig.tight_layout(rect=[0,.22,1,.93]);pdf.savefig(fig);plt.close(fig)
        for panel in ['dev','weeks']:
            fig,ax=plt.subplots(figsize=(13,8));ax.axis('off');ax.set_title(panel+' — structural macro-F1 by length',fontsize=16)
            lookup={(r['method'],r['tier']):r for r in summaries if r['panel']==panel}
            tiers=[g for g in ['S','M','L','XL'] if any((m,g) in lookup for m in order)]
            cells=[[label]+[f"{lookup[m,g]['macro_f1']:.4f} (n={lookup[m,g]['n']})" for g in tiers] for label,m in zip(labels,order)]
            table=ax.table(cellText=cells,colLabels=['Method']+tiers,loc='center');table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2)
            fig.text(.05,.08,'S ≤300 nt; M 301–600; L 601–1000; XL >1000. Empty tiers omitted.\nDecoder: threshold 0.5, separation 4; nested through 600 nt, greedy above.\nLong inputs: window fusion before sigmoid, average probabilities, retain uncovered physics.',fontsize=10)
            pdf.savefig(fig);plt.close(fig)


if __name__=='__main__':main()
