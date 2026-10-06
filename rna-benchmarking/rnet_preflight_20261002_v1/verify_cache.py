import csv,json
from pathlib import Path
import numpy as np
import rnet_common as R

root=R.ROOT/'matched_rnet_cache';data,ids=R.dataset()
with (root/'per_rna_manifest.tsv').open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
assert [(r['split'],r['rna_id']) for r in rows]==ids
supported=missing=0
for r in rows:
    rid=r['rna_id'];seq=data[rid]['sequence'];L=len(seq);p=Path(r['profile_path']);v=Path(r['validity_path'])
    assert R.sha(p)==r['profile_sha256'] and R.sha(v)==r['validity_sha256']
    assert __import__('hashlib').sha256(seq.encode()).hexdigest()==r['sequence_sha256']
    raw=np.load(p);valid=np.load(v);assert raw.shape==(L,2) and valid.shape==(L,)
    if set(seq)-R.TOKENS.keys():
        assert r['status']=='MISSING_UNSUPPORTED_SEQUENCE_USER_APPROVED' and not valid.any() and np.isnan(raw).all();missing+=1
    else:
        assert r['status']=='RNET_INFERRED' and valid.all() and np.isfinite(raw).all();supported+=1
assert supported==34878 and missing==234
p=root/'verification.json'
if p.exists():raise RuntimeError('Preserving verification')
p.write_text(json.dumps({'verified_rows':len(rows),'inferred_rows':supported,'unsupported_missing_rows':missing,
    'status':'PASS','manifest_sha256':R.sha(root/'per_rna_manifest.tsv')},indent=2)+'\n')
print('CACHE VERIFIED',supported,missing,flush=True)
