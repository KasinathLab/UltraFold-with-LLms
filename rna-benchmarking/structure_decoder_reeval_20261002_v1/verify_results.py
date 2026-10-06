"""Independently validate saved predictions, memberships, metrics and input hashes."""
import collections as co
import csv
import hashlib
import json
from pathlib import Path
import torch

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read_tsv(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def f1(tp,fp,fn):
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.

def nested(pairs):
    stack=[]
    for i,j in sorted(pairs):
        while stack and stack[-1]<i:stack.pop()
        if stack and j>stack[-1]:return False
        stack.append(j)
    return True

manifest=json.loads((OUT/'identity_manifest.json').read_text())
expected=manifest['evaluated_ids']
assert len(expected)==len(set(expected))==1756
data={r['id']:r for r in json.loads((BENCH/'dataset_35374_plus_22_WITH_SHAPE.json').read_text())}
summary=json.loads((OUT/'all_epoch_summary.json').read_text())
assert len(summary)==72
old_d=read_tsv(BENCH/'professor unified dgrna rinalmo/dgrna_evidence_repair/DGRNA_DEV_PER_RNA_REEVAL.tsv')
old={f'D{i}':{r['rna_id']:r for r in old_d if r['condition']==f'D{i}'} for i in range(1,7)}
for i in range(1,7):old[f'C{i}']={r['rna_id']:r for r in read_tsv(BENCH/f'rinalmo professor 6way repair/RINALMO_C{i}_DEV_SCORES.tsv')}
hashes={}
for base in [BENCH/'professor unified dgrna rinalmo/dgrna',BENCH/'rinalmo professor 6way repair']:
    for r in read_tsv(base/'CHECKPOINT_SHA_MANIFEST.tsv'):
        hashes[str(base/r['relative_path'])]=r['sha256']
validated=[]
for family in ['D','C']:
    for i in range(1,7):
        cid=f'{family}{i}'
        for epoch in [1,2,3]:
            path=OUT/f'results/{cid}_epoch_{epoch}'
            rows=read_tsv(path/'per_rna.tsv')
            pair_rows=[json.loads(line) for line in (path/'predicted_pairs.jsonl').read_text().splitlines()]
            assert [r['rna_id'] for r in pair_rows]==expected
            grouped={name:[r for r in rows if r['decoder']==name] for name in ['contact','structure']}
            lookup={(r['rna_id'],r['decoder']):r for r in rows}
            metric_error=0.;bad_struct=0;changed_contact_counts=0
            for rr in pair_rows:
                rid=rr['rna_id'];L=len(data[rid]['sequence']);gold={(i,j) for i,j in data[rid]['pairs'] if j-i>=4}
                contact={tuple(p) for p in rr['contact']};structure={tuple(p) for p in rr['structure']}
                assert len(contact)==len(rr['contact']) and len(structure)==len(rr['structure'])
                assert structure<=contact
                degrees=co.Counter(i for pair in structure for i in pair)
                if any(v>1 for v in degrees.values()) or not all(0<=i<j<L and j-i>=4 for i,j in structure) or (L<=600 and not nested(structure)):bad_struct+=1
                for name,pred in [('contact',contact),('structure',structure)]:
                    r=lookup[rid,name]
                    counts=(len(pred&gold),len(pred-gold),len(gold-pred))
                    assert counts==tuple(int(r[k]) for k in ['tp','fp','fn'])
                    metric_error=max(metric_error,abs(f1(*counts)-float(r['f1'])))
                if epoch==3:
                    new=lookup[rid,'contact'];prev=old[cid][rid]
                    changed_contact_counts+=tuple(int(new[k]) for k in ['tp','fp','fn'])!=tuple(int(prev[k]) for k in ['tp','fp','fn'])
            for name,rr in grouped.items():
                assert [r['rna_id'] for r in rr]==expected
                reported=next(s for s in summary if s['condition']==cid and s['epoch']==epoch and s['decoder']==name)
                actual=sum(float(r['f1']) for r in rr)/len(rr)
                assert abs(actual-reported['macro_f1'])<1e-12
                ckpt=Path(reported['checkpoint_path'])
                assert sha(ckpt)==reported['checkpoint_sha256']==hashes[str(ckpt)]
            assert bad_struct==0 and metric_error<1e-12
            validated.append({'condition':cid,'epoch':epoch,'validated_predictions':len(pair_rows),'invalid_structures':bad_struct,'metric_max_error':metric_error,'historical_contact_count_changes_epoch3':changed_contact_counts if epoch==3 else None})

comparisons=[]
best_checkpoint_equivalence=[]
for cid in old:
    cc=next(s for s in summary if s['condition']==cid and s['epoch']==3 and s['decoder']=='contact')
    ss=next(s for s in summary if s['condition']==cid and s['epoch']==3 and s['decoder']=='structure')
    best=max((s for s in summary if s['condition']==cid and s['decoder']=='structure'),key=lambda s:s['macro_f1'])
    historical=sum(float(r['f1']) for r in old[cid].values())/1756
    epoch_path=Path(cc['checkpoint_path'])
    selected=torch.load(epoch_path.parent/'best.pt',map_location='cpu',weights_only=True)
    third=torch.load(epoch_path,map_location='cpu',weights_only=True)
    matched=[]
    for key in ['lora_state_dict','head_state_dict','early_state_dict','late_state_dict']:
        a,b=selected.get(key),third.get(key)
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
        matched.append(key)
    best_checkpoint_equivalence.append({'condition':cid,'matched_state_dicts':matched,'best_sha256':sha(epoch_path.parent/'best.pt'),'epoch3_sha256':sha(epoch_path)})
    del selected,third
    comparisons.append({'condition':cid,'historical_contact_macro_f1':historical,'fresh_contact_macro_f1_same_epoch3':cc['macro_f1'],
        'structure_macro_f1_same_epoch3':ss['macro_f1'],'paired_decoder_delta':ss['macro_f1']-cc['macro_f1'],
        'best_structure_epoch':best['epoch'],'best_structure_macro_f1':best['macro_f1'],
        'fresh_minus_historical_contact':cc['macro_f1']-historical})
sources_unchanged=all(sha(Path(p))==h for p,h in manifest['source_sha256'].items())
assert sources_unchanged
foundations=[(Path('/home/vemu9934/.cache/torch/hub/checkpoints/checkpoint_best_100M.pt'),'479cf6fb0f4b93a10dd6fd2d870862e8806eff2a86d5399ca942f1f50668708d'),
    (Path('/home/vemu9934/.cache/huggingface/hub/models--multimolecule--rinalmo-giga-ss/snapshots/91fb955de36712b0910b4ea058bb08679eb6edf9/model.safetensors'),'1a614f0ae5a865f7ba0f7b550b599b89c324854c4662086a0c594df2c8921b3c')]
foundation_checks=[{'path':str(p),'sha256':sha(p),'matches_historical':sha(p)==h} for p,h in foundations]
assert all(r['matches_historical'] for r in foundation_checks)
gate={'status':'VERIFIED_PAIRED_DECODER_COMPARISON','validated_checkpoints':len(validated),'validated_rnas_per_checkpoint':1756,
    'checkpoint_hashes_match_historical_manifest':len(validated)==36,'source_hashes_unchanged':sources_unchanged,
    'foundations':foundation_checks,'details':validated,'best_epoch3_weight_equivalence':best_checkpoint_equivalence,
    'strict_historical_contact_reproduction_status':'NOT_CLAIMED; measured deltas are in decoder_comparison.tsv',
    'selection':'old best was epoch3 under contact metric; structural best chosen using dev only, not an independent test',
    'input_modifications':'No historical checkpoint, dataset, manifest, cache or source-of-truth document was written by the evaluation.'}
for name,obj in [('verification.json',gate),('decoder_comparison.json',comparisons)]:
    p=OUT/name
    if p.exists():raise RuntimeError(f'Preserving {p}')
    p.write_text(json.dumps(obj,indent=2)+'\n')
with (OUT/'decoder_comparison.tsv').open('x') as f:
    writer=csv.DictWriter(f,fieldnames=list(comparisons[0]),delimiter='\t');writer.writeheader();writer.writerows(comparisons)
for r in comparisons:print(json.dumps(r))
print(f'Validated {len(validated)} checkpoints and {len(validated)*1756} per-RNA paired comparisons.')
