"""Require exact recovery of every saved training state before the next update."""
import numpy as np
import torch


def same(a,b,path='checkpoint'):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu()),'State restore mismatch: '+path
    elif isinstance(a,np.ndarray):
        assert np.array_equal(a,b),'State restore mismatch: '+path
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same(a[k],b[k],path+'.'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'.'+str(i))
    else:assert a==b,'State restore mismatch: '+path


def verify(trainer,saved):
    current=trainer.payload()
    same(saved,current)
    from train import atomic_json,utc
    atomic_json(trainer.output/'restoration_verification.json',dict(status='PASS',
        all_saved_fields_bit_identical=True,weights=True,optimizer=True,
        python_numpy_torch_cuda_rng=True,cursor_and_history=True,
        restored_epoch=trainer.cursor['epoch'],restored_step=trainer.cursor['next_index'],utc=utc()))
