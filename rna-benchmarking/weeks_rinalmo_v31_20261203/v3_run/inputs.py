"""Plan and verify the broader dataset's sequence-only feature cache."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
ARM = ROOT.parent/'george_arm_a_dataset_20261125_v1'
STRICT = ROOT.parent/'george_v31_20261201'
TEST = STRICT/'19_training_v3_1/data/test.jsonl.gz'
SHARDS = 16


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content,sort_keys=True,separators=(',',':'))+'\n')
    tmp.replace(path)


def records(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            yield json.loads(line)


def cache_file(root, rid):
    return root/'inputs'/rid[4:6]/(rid+'.npz')


def screen():
    prep = read(ROOT/'preparation.json')
    exact = read(ROOT/'verification.json')
    strict = read(STRICT/'v31_training_inputs.json')
    old = read(ARM/'training/cache_verified.json')
    assert exact['status']==strict['status']==old['status']=='PASS'
    assert sha(ARM/'cache/engine.json')==sha(STRICT/'cache/engine.json')==strict['feature_engine_sha256']==old['engine_sha256']
    engine = old['engine_sha256']
    paths = {split:ROOT/(split+'.jsonl.gz') for split in ('train','validation')}
    paths['test'] = TEST
    digests = {k:sha(p) for k,p in paths.items()}
    assert digests['test']==prep['inputs_sha256']['test.jsonl.gz']==strict['labels_sha256']['test']
    seen=set()
    by_split={}
    sources={}
    missing={}
    for split, path in paths.items():
        if split!='test':
            assert digests[split]==prep['output_sha256'][path.name]
        selected=[]
        absent=[]
        for row in records(path):
            rid=row['id']
            assert rid not in seen and row['split']==split
            seen.add(rid)
            if split=='test' and rid in strict['excluded']['test']:
                continue
            assert set(row['sequence'])<=set('ACGU') and rid=='seq_'+hashlib.sha256(row['sequence'].encode()).hexdigest()
            selected.append(row)
            if rid in strict['entries']:
                sources[rid]=strict['entries'][rid]
            elif rid in old['entry_sha256']:
                sources[rid]=['arm_a',old['entry_sha256'][rid]]
            elif split!='test':
                absent.append(row)
            else:
                raise ValueError('Missing immutable test feature: '+rid)
        if split!='test':
            assert len(selected)==prep['counts'][split]['rows']
        by_split[split]=selected
        missing[split]=absent
    return digests,engine,strict['excluded']['test'],by_split,sources,missing


def shard_of(rid):
    return int(rid[4:16],16)%SHARDS


def plan():
    digests,engine,_,splits,sources,missing=screen()
    report=dict(status='PASS',labels_sha256=digests,feature_engine_sha256=engine,
        counts={k:dict(rows=len(v),cached=len(v)-len(missing[k]),missing=len(missing[k])) for k,v in splits.items()},
        shards=SHARDS)
    save(ROOT/'jobs/feature_plan.json',report)
    print(json.dumps(report,indent=2),flush=True)


def verify():
    digests,engine,excluded,splits,sources,missing=screen()
    assert sha(ROOT/'cache/engine.json')==engine
    for split in ('train','validation'):
        for shard in range(SHARDS):
            ids=sorted(r['id'] for r in missing[split] if shard_of(r['id'])==shard)
            receipt=read(ROOT/'cache'/f'{split}-{shard}-{SHARDS}.json')
            assert receipt['status']=='PASS' and receipt['split']==split and receipt['examples']==len(ids)
            assert receipt['examples_sha256']==hashlib.sha256('\n'.join(ids).encode()).hexdigest()
            for rid in ids:
                p=cache_file(ROOT/'cache',rid)
                cert=read(p.with_suffix('.json'))
                assert cert['sequence_id']==rid and cert['sha256']==sha(p) and rid not in sources
                sources[rid]=['broader',cert['sha256']]
    assert len(sources)==sum(map(len,splits.values()))
    train=splits['train']
    short=min((r for r in train if 75<=r['length']<=200 and r['has_pk']),key=lambda r:(r['length'],r['id']))
    long=min((r for r in train if r['length']>1022 and r['pk_visible_to_window_loss']),key=lambda r:(r['length'],r['id']))
    report=dict(status='PASS',labels_sha256=digests,feature_engine_sha256=engine,
        entries=sources,excluded={'test':excluded},pilot_ids=[short['id'],long['id']],
        splits={k:dict(usable=len(v),dataset_rows=len(v)+(len(excluded) if k=='test' else 0)) for k,v in splits.items()})
    save(ROOT/'jobs/training_inputs.json',report)
    print('CACHE_GATE_PASS',len(sources),Counter(v[0] for v in sources.values()),flush=True)


def generate():
    # Reuse the pinned feature engine and restrict it to IDs absent from verified caches.
    _,_,_,_,_,missing=screen()
    sys.path.insert(0,str(ARM/'project/rna-benchmarking/george_arm_a_dataset_20261125_v1'))
    import features
    features.rows=lambda split:iter(missing[split])
    features.main()


if __name__=='__main__':
    if sys.argv[1:]==['plan']:
        plan()
    elif sys.argv[1:]==['verify']:
        verify()
    else:
        generate()
