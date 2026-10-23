"""Isolate trained heads receiving only measured-SHAPE-guided RNAstructure BPP."""
from pathlib import Path
import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
TRAIN = BENCH/'rnet_training_20261003_v1'
GUIDED = BENCH/'shape_guided_physics_weeks22_20261009_v1'
ORIGINAL = BENCH/'four_method_input_comparison_20261006_v1'
sys.path.insert(0,str(ORIGINAL))
import common as C
sys.path.insert(0,str(TRAIN/'src'))
import locked_decoder as D
MODELS = dict(C.MODELS)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    sys.modules[name]=value
    spec.loader.exec_module(value)
    return value


def windows(length):
    if length<=1022:
        return [(0,length)]
    starts=list(range(0,length-1000+1,512))
    if starts[-1]!=length-1000:
        starts.append(length-1000)
    return [(start,start+1000) for start in starts]


def coverage(length):
    count=np.zeros((length,length),dtype=np.uint8)
    for start,end in windows(length):
        count[start:end,start:end]+=1
    assert np.diag(count).all()
    return count


def pure_forward(head,family,bpp):
    length=bpp.shape[0]
    dim=768 if family=='DGRNA' else 1280
    embeddings=torch.zeros((1,length,dim),device=bpp.device,dtype=torch.float32)
    # No backbone or SHAPE adapter is constructed or called.
    logits=head(embeddings,bpp=bpp.unsqueeze(0))[0]
    assert logits.shape==(length,length) and torch.isfinite(logits).all()
    return logits


def manual_physics_forward(head,family,bpp):
    # Independent reference omits both embedding projections entirely.
    if family=='DGRNA':
        weight=head.proj_bpp.weight
        bias=head.bias
    else:
        weight=head.proj.weight[:,2*head.in_dim:]
        bias=head.proj.bias
    features=bpp[None,:,:,None]*weight.view(1,1,1,-1)+bias.view(1,1,1,-1)
    x=features.permute(0,3,1,2)
    for block in head.blocks:
        x=block(x)
    x=head.out(x).squeeze(1)
    if family=='DGRNA':
        return ((x+x.transpose(1,2))/2)[0]
    x=x.triu(1)
    return (x+x.transpose(-1,-2))[0]


def scored(name,row,prob,**details):
    pairs=D.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
    metrics=C.score(pairs,row)
    path=OUT/'probabilities'/name/(C.key(row)+'.npy')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.save(path,prob,allow_pickle=False)
    return dict(method=name,rna_id=row['id'],length=row['length'],tier=C.tier(row['length']),
                metrics=metrics,predicted_pairs=sorted(pairs),probability_path=str(path),
                probability_sha256=C.sha(path),**details)


def aggregate(rows):
    return C.aggregate(rows)


def run():
    lock=(OUT/'process.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (OUT/'verification.json').exists(),'Completed run already exists'
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(20260912)
    panel=C.read(ORIGINAL/'panels/weeks.json')
    assert len(panel)==22 and len({r['id'] for r in panel})==22
    files={ORIGINAL/'panels/weeks.json',GUIDED/'verification.json',Path(__file__),Path(D.__file__)}
    matrices={}
    for row in panel:
        path=GUIDED/'bpp/RNAstructure/shape_physics'/(C.key(row)+'.npy')
        metadata=C.read(path.with_suffix('.json'))
        assert C.sha(path)==metadata['bpp_sha256']
        matrix=np.load(path).astype(np.float32)
        assert matrix.shape==(row['length'],row['length']) and np.isfinite(matrix).all()
        assert np.array_equal(matrix,matrix.T) and (matrix>=0).all() and (matrix<=1).all()
        matrices[row['id']]=matrix
        files.update([path,path.with_suffix('.json')])
        for method in MODELS:
            files.add(GUIDED/'results'/method/'RNAstructure/shape_physics'/(C.key(row)+'.json'))
        files.add(ORIGINAL/'results/weeks/measured/SuperFold'/(C.key(row)+'.json'))
    sources={
        'DGRNA':BENCH/'professor unified dgrna rinalmo/dgrna/source_evidence/dgrna_probe_head.py',
        'RiNALMo':BENCH/'rinalmo professor 6way repair/source_evidence/rinalmo_probe_head.py'}
    for method,condition in MODELS.items():
        files.update([sources[method],TRAIN/'conditions'/condition/'best.pt',TRAIN/'conditions'/condition/'summary.json'])
    hashes={str(path):C.sha(path) for path in files}
    C.save(OUT/'input_lock.json',dict(files=hashes,utc=C.utc()))
    C.save(OUT/'protocol.json',dict(
        scope='Weeks22 measured SHAPE; fixed existing RNet-trained DGRNA binary and RiNALMo continuous heads',
        upstream_inputs='Sequence embeddings exactly zero; backbone and LoRA never executed',
        direct_shape='Early and late SHAPE adapters never constructed or called; SHAPE appears only inside cached native physics',
        retained='Exact trained head, learned physics projection, CNN blocks, normalization and biases',
        physical_input='Same full-RNA RNAstructure + measured SHAPE BPP as the completed engine comparison',
        physics_settings='Slope1.8, intercept-0.6, maxdistance600; common cutoff0.001 and float16 storage',
        long_protocol='Same 1000nt/stride512 windows, final end anchor; average only windows covering a pair',
        decoder='Same pairs_deployed, tau0.5, minsep4, nested DP<=600 else greedy',
        direct_control='Decode the same probabilities without sigmoid or neural head; same pair coverage and decoder',
        full_physics_control='Additional whole-matrix direct decode records window-coverage differences',
        comparator='Previously verified full-neural RNAstructure+SHAPE results and original measured-SHAPE SuperFold results',
        interpretation='Physics-only input is outside the head training distribution. A difference from SuperFold alone does not diagnose a head bug.',
        no_retraining=True,selection='No fitting or selection on Weeks',utc=C.utc()))
    records=[]
    trusted={}
    for row in panel:
        matrix=matrices[row['id']]
        count=coverage(row['length'])
        masked=np.where(count>0,matrix,0.).astype(np.float32)
        confident={tuple(int(v) for v in pair) for pair in np.argwhere(np.triu((masked>=.99),4))}
        gold={(i,j) for i,j in row['pairs'] if j-i>=4}
        trusted[row['id']]=(confident,confident&gold)
        records.append(scored('Physics_direct_matched_windows',row,masked))
        records.append(scored('Physics_direct_full_matrix',row,matrix))
    checks=[]
    for method,condition in MODELS.items():
        checkpoint_path=TRAIN/'conditions'/condition/'best.pt'
        summary=C.read(TRAIN/'conditions'/condition/'summary.json')
        assert C.sha(checkpoint_path)==summary['best_checkpoint_sha256']
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        source=module('physics_only_'+method,sources[method])
        if method=='DGRNA':
            head=source.DGRNAProbeHead(in_dim=768,hidden=128,n_blocks=4,kernel=5,use_physics=True).cuda()
        else:
            head=source.RiNALMoProbeHead(in_dim=1280,hidden=128,physics=True).cuda()
        state=checkpoint['head_state_dict']
        head.load_state_dict(state,strict=True)
        head.eval().requires_grad_(False)
        with torch.inference_mode():
            for row in panel:
                length=row['length']
                matrix=matrices[row['id']]
                prob=np.zeros((length,length),dtype=np.float32)
                count=coverage(length)
                for start,end in windows(length):
                    bpp=torch.as_tensor(matrix[start:end,start:end].copy(),device='cuda')
                    logits=pure_forward(head,method,bpp)
                    if row['id'] in ['SAM_I_riboswitch_T_tengcongensis','ecoli_23S'] and start==0:
                        reference=manual_physics_forward(head,method,bpp)
                        difference=float((logits-reference).abs().max())
                        torch.testing.assert_close(logits,reference,rtol=1e-5,atol=1e-5)
                        repeat=pure_forward(head,method,bpp)
                        torch.testing.assert_close(logits,repeat,rtol=0,atol=0)
                        without=pure_forward(head,method,torch.zeros_like(bpp))
                        checks.append(dict(method=method,rna_id=row['id'],
                            manual_physics_only_max_logit_difference=difference,
                            repeated_logits_bit_identical=True,
                            real_vs_zero_physics_max_logit_difference=float((logits-without).abs().max())))
                    prob[start:end,start:end]+=torch.sigmoid(logits.float()).cpu().numpy()
                covered=count>0
                prob[covered]/=count[covered]
                assert not prob[~covered].any()
                result=scored(method+'_head_physics_only',row,prob,
                              checkpoint_sha256=C.sha(checkpoint_path))
                confident,correct=trusted[row['id']]
                predicted={tuple(p) for p in result['predicted_pairs']}
                result.update(physics_confident_pairs=len(confident),
                    correct_physics_confident_pairs=len(correct),
                    confident_pairs_retained=len(confident&predicted),
                    correct_confident_pairs_retained=len(correct&predicted))
                records.append(result)
                print('PHYSICS-ONLY HEAD',method,row['id'],result['metrics']['f1'],flush=True)
        for name,tensor in head.state_dict().items():
            assert torch.equal(tensor.cpu(),state[name]),'Head weight/state changed: '+name
        del head,checkpoint,state
        gc.collect()
        torch.cuda.empty_cache()
    assert len(records)==88
    for method in MODELS:
        for row in panel:
            saved=C.read(GUIDED/'results'/method/'RNAstructure/shape_physics'/(C.key(row)+'.json'))
            assert saved['metrics']==C.score(saved['predicted_pairs'],row)
            records.append(dict(saved,method=method+'_full_neural'))
    for row in panel:
        saved=C.read(ORIGINAL/'results/weeks/measured/SuperFold'/(C.key(row)+'.json'))
        assert saved['metrics']==C.score(saved['predicted_pairs'],row)
        records.append(dict(saved,method='SuperFold'))
    assert len(records)==154
    comparisons=[]
    for row in panel:
        selected={r['method']:r for r in records if r['rna_id']==row['id']}
        reference={tuple(p) for p in selected['SuperFold']['predicted_pairs']}
        direct={tuple(p) for p in selected['Physics_direct_matched_windows']['predicted_pairs']}
        for name,r in selected.items():
            pairs={tuple(p) for p in r['predicted_pairs']}
            comparisons.append(dict(rna_id=row['id'],method=name,
                exact_SuperFold_pair_match=pairs==reference,
                exact_direct_physics_pair_match=pairs==direct,
                f1=r['metrics']['f1'],delta_vs_direct_physics=r['metrics']['f1']-selected['Physics_direct_matched_windows']['metrics']['f1']))
    for r in records:
        if r.get('probability_path') and r['method'] not in ['DGRNA_full_neural','RiNALMo_full_neural','SuperFold']:
            assert C.sha(r['probability_path'])==r['probability_sha256']
            row=next(row for row in panel if row['id']==r['rna_id'])
            pairs=D.pairs_deployed(np.load(r['probability_path']),.5,dp_maxlen=600,min_sep=4)
            assert pairs=={tuple(p) for p in r['predicted_pairs']}
            assert C.score(pairs,row)==r['metrics']
    for path,expected in hashes.items():
        assert C.sha(path)==expected,'Original source/input/checkpoint changed: '+path
    order=['Physics_direct_matched_windows','DGRNA_head_physics_only','RiNALMo_head_physics_only',
           'DGRNA_full_neural','RiNALMo_full_neural','SuperFold','Physics_direct_full_matrix']
    summaries=[]
    for name in order:
        rows=[r for r in records if r['method']==name]
        summaries.append(dict(method=name,metrics={tier:aggregate(rows if tier=='All' else [r for r in rows if r['tier']==tier])
            for tier in ['All','S','M','XL']},
            exact_SuperFold_matches=sum(c['exact_SuperFold_pair_match'] for c in comparisons if c['method']==name),
            exact_direct_physics_matches=sum(c['exact_direct_physics_pair_match'] for c in comparisons if c['method']==name)))
    C.save(OUT/'all_per_rna.json',records)
    C.save(OUT/'pair_comparisons.json',comparisons)
    C.save(OUT/'summary.json',dict(status='COMPLETE',summaries=summaries,execution_checks=checks,
        elapsed_seconds=time.monotonic()-started,utc=C.utc()))
    labels={
        'Physics_direct_matched_windows':'Physics directly decoded (matched windows)',
        'DGRNA_head_physics_only':'DGRNA head: physics input only',
        'RiNALMo_head_physics_only':'RiNALMo head: physics input only',
        'DGRNA_full_neural':'DGRNA: all inputs active',
        'RiNALMo_full_neural':'RiNALMo: all inputs active',
        'SuperFold':'SuperFold',
        'Physics_direct_full_matrix':'Physics directly decoded (full matrix)'}
    report=['# Physics-only input to the trained heads: Weeks22','',
        '| Method | All22 | S13 | M5 | XL4 | Exact SuperFold folds |',
        '|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        values=' | '.join(f'{r["metrics"][tier]["macro_f1"]:.4f}' for tier in ['All','S','M','XL'])
        report.append(f'| {labels[r["method"]]} | {values} | {r["exact_SuperFold_matches"]}/22 |')
    report += ['', '## Exact ablation','',
        '- RNAstructure receives measured numeric SHAPE; the previously verified physics matrices are reused unchanged.',
        '- Sequence embeddings and both embedding projections are zero. The backbone and LoRA are never run.',
        '- Early and late SHAPE adapters are never constructed or called. No separate SHAPE input enters the head or adjusts its logits.',
        '- The trained physics projection, CNN, normalization and head biases remain intact. No weights, thresholds or data are fitted or changed.',
        '- Independent manual physics-only computation agrees with each head on SAM-I and a 1000-nt window of the longest RNA; repeated logits are identical.',
        '- Direct-physics controls use the same stored probabilities and structural decoder. The primary control also shares the neural pair-coverage mask.',
        '', '## Interpretation','',
        '- Exact SuperFold agreement is not required by this architecture: SuperFold uses native folding, window-derived constraints and consensus assembly; these heads use learned transformations and the existing structure decoder.',
        '- A loss relative to directly decoded identical physics shows the trained head degrades this isolated-input condition. It alone does not prove a code bug or failure in normal combined-input inference.',
        '- These heads were trained with sequence features and sequence-only mixed-engine physics, not trained on physics-only SHAPE-guided inputs. This is an inference ablation outside that training distribution.',
        '- The all-input rows reuse verified fixed-model RNAstructure+SHAPE results. No fresh RNAstructure-SHAPE model training has begun.',
        '- Full Weeks references and pseudoknots are retained. Original short-decoder, long-window and training/exposure caveats remain.',
        '', 'Evidence: protocol.json, input_lock.json, all_per_rna.json, pair_comparisons.json, summary.json, probabilities/ and verification.json.']
    (OUT/'COMPARISON_REPORT.md').write_text('\n'.join(report)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,8))
    ax.axis('off')
    ax.set_title('Weeks22: SHAPE-guided physics through the trained head',fontsize=16,pad=25)
    body=[[labels[r['method']]]+[f'{r["metrics"][t]["macro_f1"]:.4f}' for t in ['All','S','M','XL']]
          +[f'{r["exact_SuperFold_matches"]}/22'] for r in summaries]
    table=ax.table(cellText=body,colLabels=['Method','All (22)','S (13)','M (5)','XL (4)','Exact SF folds'],
                   cellLoc='center',loc='center',colWidths=[.43,.115,.105,.105,.105,.14])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1,2.4)
    for (i,j),cell in table.get_celld().items():
        if i==0:
            cell.set_facecolor('#18344b');cell.set_text_props(color='white',weight='bold')
        elif i%2:
            cell.set_facecolor('#eef3f7')
    fig.text(.055,.10,'Only RNAstructure + measured-SHAPE pairing probabilities enter the ablated heads.\n'
        'Sequence features and separate SHAPE adapters are bypassed; trained head weights and biases are retained.\n'
        'No training. Same decoder and long neural windows. Direct probability decoding is not native SuperFold folding.\n'
        'S <=300 nt, M 301-600 nt, XL >1000 nt. Public previously inspected panel; exposure caveats apply.',fontsize=10)
    fig.savefig(OUT/'physics_only_comparison.pdf',bbox_inches='tight')
    fig.savefig(OUT/'physics_only_comparison.png',dpi=150,bbox_inches='tight')
    plt.close(fig)
    C.save(OUT/'verification.json',dict(status='PASS',head_predictions=44,direct_physics_predictions=44,
        reused_full_neural_predictions=44,reused_SuperFold_predictions=22,
        original_source_input_checkpoint_hashes_unchanged=True,
        head_states_unchanged=True,execution_checks=checks,
        all_saved_predictions_redecoded=True,all_metrics_recomputed=True,
        pdf_sha256=C.sha(OUT/'physics_only_comparison.pdf'),utc=C.utc()))
    print('PHYSICS-ONLY HEAD COMPARISON COMPLETE',time.monotonic()-started,flush=True)


if __name__=='__main__':
    run()
