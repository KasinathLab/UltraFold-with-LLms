"""Common sequence-only physics inputs; preserve matching cache bytes."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

OUT=Path(__file__).resolve().parent;BENCH=OUT.parent;RUN=BENCH/'rnet_training_20261003_v1'
sys.path.insert(0,str(RUN/'src'))
import train as T
ROOT=BENCH.parent
BIN=ROOT/'tools/physics/EternaFold/src/contrafold'
PARAMS=ROOT/'tools/physics/EternaFold/parameters/EternaFoldParams.v1'
assert BIN.is_file() and PARAMS.is_file()
records=json.loads((OUT/'panel_all22.json').read_text());eligible=[r for r in records if r['primary_common_panel']]
data,ids=T.R.dataset();by_seq={}
for _,rid in ids:
    by_seq.setdefault(data[rid]['sequence'].upper().replace('T','U'),[]).append(rid)
manifest={row['rna_id']:row for row in T.read_rows(BENCH/'professor unified dgrna rinalmo/dgrna/DGRNA_FULL_BPP_MANIFEST.tsv')}
folder=OUT/'bpp';folder.mkdir(exist_ok=False)
evidence=OUT/'physics_raw';evidence.mkdir()
rows=[]
for row in eligible:
    rid,seq,L=row['id'],row['sequence'],row['length'];path=folder/f'{rid}_bpp.npy'
    candidates=by_seq.get(seq,[])
    if candidates:
        source_id=candidates[0];item=manifest[source_id];source=Path(item['bpp_path'])
        assert T.R.sha(source)==item['bpp_sha256']
        shutil.copyfile(source,path)
        policy='Original matched cache, exact sequence; identical bytes';details=dict(source_rna_id=source_id,source_path=str(source))
    else:
        fa=evidence/f'{rid}.fa';posterior=evidence/f'{rid}.posterior.txt';log=evidence/f'{rid}.log'
        fa.write_text(f'>{rid}\n{seq}\n')
        command=[str(BIN),'predict',str(fa),'--params',str(PARAMS),'--posteriors','0.001',str(posterior)]
        result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
        log.write_text(result.stdout);assert result.returncode==0 and posterior.is_file(),f'EternaFold failed: {rid}'
        # Same sparse threshold and float16 storage as the canonical EternaFold cache.
        matrix=np.zeros((L,L),dtype=np.float16)
        lines=posterior.read_text().splitlines()
        assert len(lines)==L
        for i,line in enumerate(lines):
            fields=line.split();assert int(fields[0])==i+1 and fields[1]==seq[i]
            for cell in fields[2:]:
                partner,value=cell.split(':');j=int(partner)-1;prob=float(value)
                assert 0<=i<j<L and 0<=prob<=1
                matrix[i,j]=prob;matrix[j,i]=prob
        np.save(path,matrix,allow_pickle=False)
        policy='New sequence-only EternaFold; no measured SHAPE or reference supplied'
        details=dict(command=command,posterior_sha256=T.R.sha(posterior),binary_sha256=T.R.sha(BIN),parameters_sha256=T.R.sha(PARAMS))
    matrix=np.load(path)
    assert matrix.shape==(L,L) and np.isfinite(matrix).all() and np.any(matrix)
    assert np.array_equal(matrix,matrix.T) and not np.diag(matrix).any()
    rows.append(dict(rna_id=rid,length=L,bpp_path=str(path),bpp_sha256=T.R.sha(path),policy=policy,**details))
    print('PHYSICS READY',rid,L,policy,flush=True)
(OUT/'physics_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print('COMMON PHYSICS INPUTS VERIFIED',len(rows),flush=True)
