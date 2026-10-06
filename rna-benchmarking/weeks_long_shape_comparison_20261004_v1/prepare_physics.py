"""Full-RNA sequence-only priors shared by all long-RNA configurations."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np

OUT=Path(__file__).resolve().parent;BENCH=OUT.parent;ROOT=BENCH.parent
sys.path.insert(0,str(BENCH/'rnet_training_20261003_v1/src'))
import train as T
BIN=ROOT/'tools/physics/EternaFold/src/contrafold';PARAMS=ROOT/'tools/physics/EternaFold/parameters/EternaFoldParams.v1'
dataset=json.loads((BENCH/'dataset_35374_plus_22_WITH_SHAPE.json').read_text())
by_seq={}
for row in dataset:by_seq.setdefault(row['sequence'].upper().replace('T','U'),[]).append(row['id'])
for folder in (BENCH/'shape_benchmark/data').iterdir():
    if (folder/'gold.json').exists():
        row=json.loads((folder/'gold.json').read_text());by_seq.setdefault(row['sequence'].upper().replace('T','U'),[]).append(row['id'])
bpp=OUT/'bpp';raw=OUT/'physics_raw';bpp.mkdir(exist_ok=False);raw.mkdir()
panel=json.loads((OUT/'panel_long4.json').read_text());manifest=[];started=time.monotonic()
for row in panel:
    rid,seq,L=row['id'],row['sequence'],row['length'];path=bpp/f'{rid}_bpp.npy'
    source=None
    for source_id in by_seq.get(seq,[]):
        candidate=BENCH/f'prompt fourteen/run_20260827_071151/full_run/bpp/{source_id}_bpp.npy'
        if candidate.is_file() and np.load(candidate,mmap_mode='r').shape==(L,L):source=candidate;break
    if source:
        shutil.copyfile(source,path)
        details=dict(policy='Preserved original sequence-matched cache',source_path=str(source),source_sha256=T.R.sha(source))
    else:
        fa=raw/f'{rid}.fa';posterior=raw/f'{rid}.posterior.txt';log=raw/f'{rid}.log'
        fa.write_text(f'>{rid}\n{seq}\n')
        command=[str(BIN),'predict',str(fa),'--params',str(PARAMS),'--posteriors','0.001',str(posterior)]
        t=time.monotonic();print('COMPUTING FULL-RNA PHYSICS',rid,L,flush=True)
        completed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=900)
        log.write_text(completed.stdout);assert completed.returncode==0 and posterior.is_file()
        matrix=np.zeros((L,L),dtype=np.float16);lines=posterior.read_text().splitlines();assert len(lines)==L
        for i,line in enumerate(lines):
            fields=line.split();assert int(fields[0])==i+1 and fields[1]==seq[i]
            for cell in fields[2:]:
                j,p=cell.split(':');j=int(j)-1;p=float(p)
                assert 0<=i<j<L and 0<=p<=1;matrix[i,j]=p;matrix[j,i]=p
        np.save(path,matrix,allow_pickle=False)
        details=dict(policy='New full-sequence EternaFold; no SHAPE or reference supplied',command=command,
                     binary_sha256=T.R.sha(BIN),params_sha256=T.R.sha(PARAMS),posterior_sha256=T.R.sha(posterior),seconds=time.monotonic()-t)
    matrix=np.load(path);assert matrix.shape==(L,L) and np.isfinite(matrix).all() and matrix.any()
    assert np.array_equal(matrix,matrix.T) and not np.diag(matrix).any()
    manifest.append(dict(rna_id=rid,length=L,path=str(path),sha256=T.R.sha(path),**details))
    print('FULL-RNA PHYSICS VERIFIED',rid,details['policy'],flush=True)
(OUT/'physics_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('PHYSICS COMPLETE',time.monotonic()-started,flush=True)
