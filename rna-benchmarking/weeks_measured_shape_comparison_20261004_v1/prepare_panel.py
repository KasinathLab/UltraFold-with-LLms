"""Align the published Weeks triples and audit exposure before inference."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
BENCH=OUT.parent
RUN=BENCH/'rnet_training_20261003_v1'
UPSTREAM=OUT/'upstream'
COMMIT='88b900844016717a71b6ec8e4f2d10d8888600ce'
sys.path.insert(0,str(RUN/'src'))
import train as T

def records(path):
    result={};rid=None
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            rid=line[1:].strip();assert rid and rid not in result
            result[rid]=[]
        elif line.strip():
            assert rid is not None;result[rid].append(line.strip())
    return result

def parse_pairs(db):
    opening={'(':')','[':']','{':'}','<':'>'};closing={v:k for k,v in opening.items()}
    stacks={c:[] for c in opening};pairs=[]
    for i,c in enumerate(db):
        if c in opening:stacks[c].append(i)
        elif c in closing:
            assert stacks[closing[c]], 'Unbalanced reference'
            pairs.append((stacks[closing[c]].pop(),i))
        else:assert c=='.', 'Unsupported reference symbol: '+c
    assert all(not s for s in stacks.values())
    endpoints=[i for pair in pairs for i in pair]
    assert len(set(endpoints))==len(endpoints)
    return sorted(pairs)

fa=records(UPSTREAM/'weeks_set.fa');shape=records(UPSTREAM/'weeks_set.shape');dot=records(UPSTREAM/'weeks_set.dot')
assert fa.keys()==shape.keys()==dot.keys() and len(fa)==22
dataset,ids=T.R.dataset(); train_ids={rid for split,rid in ids if split=='train'};dev_ids={rid for split,rid in ids if split=='dev'}
normalize=lambda seq:seq.upper().replace('T','U')
train_seqs={rid:normalize(dataset[rid]['sequence']) for rid in train_ids}
dev_seqs={rid:normalize(dataset[rid]['sequence']) for rid in dev_ids}
panel=[]
for rid,lines in fa.items():
    original=''.join(lines);seq=normalize(original)
    assert len(dot[rid])==2 and normalize(dot[rid][0])==seq
    db=dot[rid][1];raw=np.array([float(x) for line in shape[rid] for x in line.split()],dtype=np.float64)
    assert len(seq)==len(db)==len(raw) and not set(seq)-set('ACGU')
    valid=np.isfinite(raw)&(raw>-500)
    assert valid.any() and not np.any(np.isfinite(raw)&(raw>-900)&(raw<=-500))
    pairs=parse_pairs(db)
    # Preserve pseudoknots rather than silently discarding reference pairs.
    crossing={p for p in pairs for q in pairs if p[0]<q[0]<p[1]<q[1] or q[0]<p[0]<q[1]<p[1]}
    exact_train=[r for r,s in train_seqs.items() if s==seq]
    exact_dev=[r for r,s in dev_seqs.items() if s==seq]
    containing_train=[r for r,s in train_seqs.items() if s!=seq and seq in s]
    contained_train=[r for r,s in train_seqs.items() if s!=seq and s in seq]
    panel.append(dict(id=rid,sequence=seq,original_sequence=original,
        sequence_normalization='Uppercase; T represented as U; original sequence retained',
        secondary_structure=db,pairs=pairs,reactivity=[float(x) if np.isfinite(x) else None for x in raw],validity=valid.astype(int).tolist(),
        missing_storage='Nonfinite unmeasured source values stored as JSON null; original files retained',
        length=len(seq),valid_measured_positions=int(valid.sum()),measured_coverage=float(valid.mean()),
        reactivity_min=float(raw[valid].min()),reactivity_max=float(raw[valid].max()),
        reference_pairs=len(pairs),scored_pairs=sum(j-i>=4 for i,j in pairs),crossing_reference_pairs=len(crossing),
        primary_common_panel=len(seq)<=1022,exclusion_reason=None if len(seq)<=1022 else 'Exceeds approved full-sequence RiNALMo nucleotide context (1022)',
        exact_train_ids=sorted(exact_train),exact_dev_ids=sorted(exact_dev),
        training_records_containing_panel_sequence=sorted(containing_train),
        training_sequences_contained_in_panel=sorted(contained_train),
        previously_inspected_legacy_RNA=rid in ['Adenine_riboswitch_V_vulnificus','cyclic_di-GMP_riboswitch','ecoli_16S','Hepatitis_C_virus_IRES_domain'],
        prior_foundation_and_rnet_exposure='UNKNOWN',input_signal='Measured experimental SHAPE, not predicted RNet or structure-derived proxy'))
eligible=[r for r in panel if r['primary_common_panel']]
assert len(eligible)==18
for p in [OUT/'panel_all22.json',OUT/'panel_audit.json']:
    assert not p.exists(), 'Preserve existing audit: '+str(p)
(OUT/'panel_all22.json').write_text(json.dumps(panel,indent=2,allow_nan=False)+'\n')
audit=dict(status='PASS',source_repository='https://github.com/AviranLab/patteRNA',source_commit=COMMIT,
    source_description='Published patteRNA Weeks set; authentic SHAPE and reference structures',
    source_files={str(p):T.R.sha(p) for p in UPSTREAM.glob('weeks_set.*')},
    all_complete_records=22,primary_full_length_records=18,long_records=4,
    eligibility='Primary common comparison uses full sequences <=1022; no truncation/windowing',
    excluded_long=[dict(id=r['id'],length=r['length'],reason=r['exclusion_reason']) for r in panel if not r['primary_common_panel']],
    exact_training_overlap_ids=[r['id'] for r in eligible if r['exact_train_ids']],
    exact_dev_overlap_ids=[r['id'] for r in eligible if r['exact_dev_ids']],
    training_containment_overlap_ids=[r['id'] for r in eligible if r['training_records_containing_panel_sequence'] or r['training_sequences_contained_in_panel']],
    legacy_panel_status='Public benchmark transfer diagnostic; not a verified blind or family-disjoint test',
    independent_subset_definition='No exact training-sequence overlap; still not proven homology/pretraining independent',
    measured_continuous_policy='Use published raw measured values; no clipping, fitting, or rescaling to reference structure; 1M7/etc differs from RNet 2A3 training',
    measured_binary_policy='Within-RNA rank binarization and explicit missing mask; original model placement retained',
    golden_structure_usage='Scoring only; never passed to backbone, adapters or physics engine',
    prepared_utc=T.utc())
(OUT/'panel_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2),flush=True)
