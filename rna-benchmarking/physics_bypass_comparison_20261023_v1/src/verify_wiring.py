"""Numerical and real-model integration gates for the production fusion path."""
import json
import numpy as np
import torch
import bypass as B


def numerics():
    p=torch.tensor([[0.,1.,.5],[1.,0.,.1],[.5,.1,0.]])
    n=torch.zeros_like(p,requires_grad=True)
    assert B.fuse_logits(n,p,False) is n
    z=B.fuse_logits(n,p,True)
    assert torch.isfinite(z).all()
    torch.nn.functional.binary_cross_entropy_with_logits(z,torch.zeros_like(z)).backward()
    assert torch.isfinite(n.grad).all() and n.grad.abs().sum()>0
    assert torch.allclose(torch.sigmoid(z),p.clamp(B.EPS,1-B.EPS),atol=1e-7)
    class NeverCalled:
        def forward(self,*a,**k):
            raise AssertionError('Physics-only called neural model')
    rng=np.random.default_rng(20261023)
    raw=rng.random((1030,1030),dtype=np.float32);raw=(raw+raw.T)/2
    raw[0,0]=0;raw[1,1]=1
    out=B.predict_probabilities(NeverCalled(),None,None,None,'A'*1030,None,None,raw,False,True,True)
    assert out.dtype==raw.dtype and np.array_equal(out,raw)
    assert B.windows(1022)==[(0,1022)]
    assert B.windows(1023)==[(0,1000),(23,1023)]
    # Nonzero corrections distinguish probability averaging from logit averaging.
    class Stub:
        def __init__(self):self.count=0
        def forward(self,seq,s,v,bpp,*args):
            assert bpp is None
            self.count+=1
            return torch.full((len(seq),len(seq)),float(self.count),device='cuda')
    p=np.full((1030,1030),.2,dtype=np.float32)
    stub=Stub()
    out=B.predict_probabilities(stub,None,None,None,'A'*1030,np.zeros(1030),np.zeros(1030),p,False,True)
    a=float(torch.sigmoid(torch.tensor(np.log(.2/.8)+1)))
    b=float(torch.sigmoid(torch.tensor(np.log(.2/.8)+2)))
    assert stub.count==2 and np.isclose(out[50,60],(a+b)/2)
    assert np.isclose(out[0,5],a) and np.isclose(out[1020,1025],b)
    assert out[0,1029]==p[0,1029] and out[1029,0]==p[1029,0]
    return dict(finite_extremes=True,unit_logit_sum=True,raw_physics_exact=True,
                no_neural_calls_physics_only=True,window_boundaries=True,
                overlap_averages_probabilities=True,uncovered_physics_retained=True)


def real_model(trainer):
    t=trainer
    rid=next(r for r in t.orders[1] if t.get_signal(r)[1].any() and len(t.data[r]['sequence'])<350)
    seq=t.data[rid]['sequence'];s,v=t.get_signal(rid);p=t.get_bpp(rid)
    modules=(t.head,t.early,t.late)
    modes=[m.training for m in modules]
    for m in modules:m.eval()
    saved=t.head.out.weight.detach().clone()
    # Deterministic nonzero readout makes middle-input influence observable.
    with torch.no_grad():
        t.head.out.weight.fill_(.001)
        legacy=t.pred.forward(seq,s,v,p,t.head,t.early,t.late)
        assert torch.equal(legacy,B.fuse_logits(legacy,p,False))
        neural=t.pred.forward(seq,s,v,p if t.cond['head_physics'] else None,t.head,t.early,t.late)
        original=t.cond['direct_physics'];t.cond['direct_physics']=False
        assert torch.equal(t.forward(rid),neural)
        t.cond['direct_physics']=True
        assert torch.equal(t.forward(rid),B.fuse_logits(neural,p,True))
        t.cond['direct_physics']=original
        # An OFF head must ignore even an explicitly supplied middle matrix.
        flipped=1-p
        changed=t.pred.forward(seq,s,v,flipped,t.head,t.early,t.late)
        if not t.cond['head_physics']:
            assert torch.equal(changed,legacy)
        else:
            assert not torch.equal(changed,legacy)
        assert not torch.equal(B.fuse_logits(neural,p,True),B.fuse_logits(neural,flipped,True))
        missing=t.pred.forward(seq,np.zeros_like(s),np.zeros_like(v),p if t.cond['head_physics'] else None,t.head,t.early,t.late)
        assert torch.isfinite(B.fuse_logits(missing,p,True)).all()
        t.head.out.weight.copy_(saved)
    for m,mode in zip(modules,modes):m.train(mode)
    from train import atomic_json
    atomic_json(t.output/'wiring.json',dict(status='PASS',condition=t.cond,
        bypass_off_matches_legacy=True,independent_head_and_direct_flags=True,
        middle_off_ignores_bpp=not t.cond['head_physics'],missing_shape_finite=True,
        numerical_checks=numerics()))
