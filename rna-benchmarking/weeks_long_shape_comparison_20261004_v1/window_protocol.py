"""Common explicit windowing for long inputs; preserve full-RNA signal ranks."""
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent;BENCH=OUT.parent;RUN=BENCH/'rnet_training_20261003_v1'
sys.path.insert(0,str(RUN/'src'))
import train as T

WINDOW=1000
STRIDE=512

def starts(length):
    assert length>WINDOW
    result=list(range(0,length-WINDOW+1,STRIDE))
    if result[-1]!=length-WINDOW:result.append(length-WINDOW)
    assert result[0]==0 and result[-1]+WINDOW==length and len(result)==len(set(result))
    return result

def windows(row):
    return [dict(id=f"{row['id']}_w{s+1}_{s+WINDOW}",parent_id=row['id'],start=s,end=s+WINDOW,
                 sequence=row['sequence'][s:s+WINDOW],reactivity=row['reactivity'][s:s+WINDOW])
            for s in starts(row['length'])]

def assemble(row,forward_window):
    L=row['length'];accumulator=np.zeros((L,L),dtype=np.float32);counts=np.zeros((L,L),dtype=np.uint8)
    for window in windows(row):
        prob=forward_window(window)
        assert prob.shape==(WINDOW,WINDOW) and np.isfinite(prob).all() and np.all((prob>=0)&(prob<=1))
        s,e=window['start'],window['end'];accumulator[s:e,s:e]+=prob;counts[s:e,s:e]+=1
    covered=counts>0
    assert np.diag(covered).all(), 'A sequence residue was dropped'
    accumulator[covered]/=counts[covered]
    assert not accumulator[~covered].any()
    return accumulator,counts

def prepare():
    panel=json.loads((OUT/'panel_long4.json').read_text());physics={r['rna_id']:r for r in json.loads((OUT/'physics_manifest.json').read_text())}
    folder=OUT/'window_bpp';folder.mkdir(exist_ok=False)
    inventory=[]
    for row in panel:
        bpp=np.load(physics[row['id']]['path']);assert T.R.sha(Path(physics[row['id']]['path']))==physics[row['id']]['sha256']
        L=row['length'];counts=np.zeros((L,L),dtype=np.uint8)
        for window in windows(row):
            s,e=window['start'],window['end'];matrix=bpp[s:e,s:e].copy()
            assert matrix.shape==(WINDOW,WINDOW)
            path=folder/f"{window['id']}_bpp.npy";np.save(path,matrix,allow_pickle=False)
            counts[s:e,s:e]+=1
            inventory.append(dict(rna_id=row['id'],window_id=window['id'],start0=s,end0=e,path=str(path),sha256=T.R.sha(path)))
        gold=[(i,j) for i,j in row['pairs'] if j-i>=4]
        available=sum(counts[i,j]>0 for i,j in gold)
        row['window_starts0']=starts(L);row['window_count']=len(starts(L))
        row['gold_pairs_covered_by_a_window']=int(available);row['gold_pairs_total']=len(gold)
        row['maximum_recall_from_pair_coverage']=available/len(gold)
        row['maximum_f1_from_pair_coverage']=2*available/(len(gold)+available)
    (OUT/'panel_with_coverage.json').write_text(json.dumps(panel,indent=2,allow_nan=False)+'\n')
    (OUT/'window_bpp_manifest.json').write_text(json.dumps(inventory,indent=2)+'\n')
    protocol=dict(window_nt=WINDOW,stride_nt=STRIDE,backbones='Same windows for DGRNA and RiNALMo',
        assembly='Mean probability only across windows containing each pair; never divide by total windows',
        uncovered_pairs='Not predicted: probability zero, explicit counts zero; full reference retained for scoring',
        reactivity='Rank/binarize once across valid positions of the FULL RNA, then slice; continuous published values sliced without normalization',
        physics='Slice one full-sequence BPP matrix shared by all physics-ON models; no SHAPE/reference used in its generation',
        decoder='Existing pairs_deployed: greedy one partner/base for full RNA lengths >600; tau .5, min separation 4',
        reference='Complete original pair set, including pseudoknots; no cropped scoring',
        selection='Same original dev-selected best checkpoints as short panel; no tuning or retraining',
        scope_authorization='User requested all excluded long RNAs; common-window default announced after optional protocol question',
        inference_windows=len(inventory),prepared_utc=T.utc())
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('LONG WINDOW INPUTS READY',len(inventory),flush=True)

if __name__=='__main__':prepare()
