"""Recompute all scores/deltas and export tables, predictions and comparison PDF."""
import csv
from pathlib import Path
import sys
import numpy as np
import common as C
sys.path.insert(0,str(C.RUN/'src'))
import train as T
from evaluate import conditions,panels,key


def aggregate(records):
    return dict(n=len(records),macro_f1=float(np.mean([r['metrics']['f1'] for r in records])),
        macro_precision=float(np.mean([r['metrics']['precision'] for r in records])),
        macro_recall=float(np.mean([r['metrics']['recall'] for r in records])))


def tsv(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
    temp.replace(path)


def main():
    T.verify_lock();methods=['Direct_physics','SuperFold']+[c['id'] for c in conditions()]
    all_records=[];summaries=[];deltas=[]
    for panel,rows in panels():
        by_id={r['id']:r for r in rows};references={}
        for method in methods:
            records=[]
            for row in rows:
                record=C.read(C.RUN/'evaluation'/panel/method/(key(row['id'])+'.json'))
                pairs={tuple(p) for p in record['predicted_pairs']}
                gold={tuple(p) for p in row['pairs'] if p[1]-p[0]>=4}
                assert record['metrics']==T.pair_metrics(pairs,gold)
                assert record['input_lock_sha256']==C.sha(C.RUN/'input_lock.json')
                if 'probability_path' in record:
                    path=Path(record['probability_path']);assert C.sha(path)==record['probability_sha256']
                    prob=np.load(path)
                    assert prob.shape==(row['length'],row['length']) and np.isfinite(prob).all()
                    assert ((prob>=0)&(prob<=1)).all()
                    assert T.D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)==pairs
                else:assert C.sha(record['source_result'])==record['source_sha256']
                records.append(record)
            all_records.extend(records)
            references[method]={r['rna_id']:r for r in records}
            for group in ['ALL','S','M','L','XL']:
                subset=records if group=='ALL' else [r for r in records if r['tier']==group]
                if subset:summaries.append(dict(panel=panel,method=method,tier=group,**aggregate(subset)))
        for method in methods:
            for rid,r in references[method].items():
                deltas.append(dict(panel=panel,method=method,rna_id=rid,length=r['length'],tier=r['tier'],
                    **r['metrics'],delta_f1_vs_SuperFold=r['metrics']['f1']-references['SuperFold'][rid]['metrics']['f1'],
                    delta_f1_vs_Direct_physics=r['metrics']['f1']-references['Direct_physics'][rid]['metrics']['f1'],
                    delta_precision_vs_SuperFold=r['metrics']['precision']-references['SuperFold'][rid]['metrics']['precision'],
                    delta_recall_vs_SuperFold=r['metrics']['recall']-references['SuperFold'][rid]['metrics']['recall'],
                    delta_precision_vs_Direct_physics=r['metrics']['precision']-references['Direct_physics'][rid]['metrics']['precision'],
                    delta_recall_vs_Direct_physics=r['metrics']['recall']-references['Direct_physics'][rid]['metrics']['recall']))
    assert len(all_records)==12*(1756+22)
    tsv(C.RUN/'comparison.tsv',summaries);tsv(C.RUN/'per_rna_differences.tsv',deltas)
    C.save(C.RUN/'comparison.json',summaries);C.save(C.RUN/'per_rna_predictions.json',all_records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    temp=C.RUN/'comparison.tmp.pdf'
    notes=['Same 33,356 train / 1,756 validation RNAs; three epochs; one seed per backbone.',
        'Fresh runs: unweighted BCE, zero final head layer, shared initial weights, original LR/optimizer/orders.',
        'Control: head physics ON, bypass OFF. A: head OFF, bypass ON. B: both ON.',
        'Frozen: original checkpoints unchanged; same new RNAstructure SHAPE priors with/without bypass.',
        'Fusion: physics log-odds (epsilon 1e-6) + neural score after late SHAPE; fixed unit strengths.',
        'Training/validation: RNet 2A3. Weeks22: measured SHAPE; no Weeks checkpoint selection.',
        'Direct physics: original cached probabilities decoded directly, without sigmoid or neural branch.',
        'Decoder: threshold 0.5, separation 4, nested through 600 nt, greedy above 600 nt.',
        'Long neural windows: 1000 nt / stride 512; average fused probabilities; retain uncovered priors.',
        'Physics: fixed RNAstructure 6.6, slope 1.8/intercept -0.6, 310.15 K, max distance 600, cutoff 0.001.',
        'SuperFold: previously audited repository implementation using the same panel and signal source.',
        'Internal validation split is not established family/clan disjoint; Weeks22 was previously inspected.',
        'Weeks has exact/containment training exposure; foundation-model pretraining exposure is unknown.',
        'References retain pseudoknots and noncanonical pairs; nested short decoding cannot recover crossings.',
        'Native SHAPE-guided partition + shared decoder is a different workflow from SuperFold assembly.',
        'A direct path guarantees physics recovery only with the neural branch bypassed; improvement is measured.']
    with PdfPages(temp) as pdf:
        fig,axes=plt.subplots(1,2,figsize=(17,9));fig.suptitle('Direct physics bypass: matched comparison',fontsize=18)
        for ax,panel,title in zip(axes,['dev','weeks'],['Validation 1,756 — RNet','Weeks22 — measured SHAPE']):
            ax.axis('off');ax.set_title(title,fontsize=14)
            data=[[r['method'],str(r['n']),f"{r['macro_f1']:.4f}",f"{r['macro_precision']:.4f}",f"{r['macro_recall']:.4f}"] for r in summaries if r['panel']==panel and r['tier']=='ALL']
            table=ax.table(cellText=data,colLabels=['Method','N','F1','Precision','Recall'],loc='center',colWidths=[.48,.09,.14,.15,.14])
            table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.9)
        fig.text(.04,.06,'Control: head ON / bypass OFF     A: head OFF / bypass ON     B: head ON / bypass ON\nCheckpoints selected on validation macro-F1 only. Weeks22 is a previously inspected public panel.',fontsize=10)
        fig.tight_layout(rect=[0,.12,1,.95]);pdf.savefig(fig);plt.close(fig)
        for panel in ['dev','weeks']:
            fig,ax=plt.subplots(figsize=(14,10));ax.axis('off');ax.set_title(panel+' — length tiers (macro-F1)',fontsize=16)
            groups=[g for g in ['S','M','L','XL'] if any(r['panel']==panel and r['tier']==g for r in summaries)]
            lookup={(r['method'],r['tier']):r for r in summaries if r['panel']==panel}
            cells=[[m]+[f"{lookup[m,g]['macro_f1']:.4f} (n={lookup[m,g]['n']})" for g in groups] for m in methods]
            tb=ax.table(cellText=cells,colLabels=['Method']+groups,loc='center');tb.auto_set_font_size(False);tb.set_fontsize(10);tb.scale(1,2)
            fig.text(.05,.05,'S ≤300 nt; M 301–600 nt; L 601–1000 nt; XL >1000 nt. Empty tiers omitted.\nPer-RNA F1/precision/recall and differences vs SuperFold/direct physics are in per_rna_differences.tsv.',fontsize=10)
            pdf.savefig(fig);plt.close(fig)
        fig,ax=plt.subplots(figsize=(14,10));ax.axis('off');ax.set_title('Protocol and interpretation',fontsize=16)
        for i,line in enumerate(notes):ax.text(0,.95-i*.055,'• '+line,fontsize=10,va='top',transform=ax.transAxes)
        pdf.savefig(fig);plt.close(fig)
    temp.replace(C.RUN/'comparison.pdf')
    (C.RUN/'COMPARISON_REPORT.md').write_text('# Direct physics bypass comparison\n\n'+ '\n'.join('- '+s for s in notes)+'\n\nSee comparison.pdf, comparison.tsv and per_rna_differences.tsv.\n')
    T.verify_lock()
    C.save(C.RUN/'evaluation_verification.json',dict(status='PASS',predictions=len(all_records),all_scores_recomputed=True,
        all_probabilities_redecoded=True,source_and_checkpoint_hashes_verified=True,utc=C.utc()))
    C.save(C.RUN/'final_results.json',dict(status='COMPLETE',predictions=len(all_records),summary=summaries,utc=C.utc()))
    print('FINAL REPORT VERIFIED',len(all_records),flush=True)


if __name__=='__main__':main()
