"""Fixed physics log-odds plus a learned correction, with exact raw-physics mode."""
import hashlib
from pathlib import Path
import numpy as np
import torch

EPS = 1e-6


def fuse_logits(neural, physics, direct_physics):
    if not direct_physics:
        return neural
    assert physics is not None and physics.shape == neural.shape
    p = physics.float().clamp(EPS, 1-EPS)
    return neural.float() + torch.log(p) - torch.log1p(-p)


def windows(length):
    if length <= 1022:
        return [(0, length)]
    starts = list(range(0, length-1000+1, 512))
    if starts[-1] != length-1000:
        starts.append(length-1000)
    return [(start, start+1000) for start in starts]


def predict_probabilities(pred, head, early, late, sequence, signal, valid, physics,
                          head_physics, direct_physics, physics_only=False):
    """Fuse inside each window, then average probabilities; retain uncovered priors."""
    length = len(sequence)
    if physics_only:
        assert physics is not None
        # No clipping, sigmoid, window averaging, model calls, or dtype conversion.
        return physics.copy()
    assert physics is not None or not (head_physics or direct_physics)
    sums = np.zeros((length, length), dtype=np.float32)
    counts = np.zeros((length, length), dtype=np.uint8)
    for start, end in windows(length):
        p = torch.as_tensor(physics[start:end, start:end], device='cuda', dtype=torch.float32) if physics is not None else None
        neural = pred.forward(sequence[start:end],signal[start:end],valid[start:end],
                              p if head_physics else None,head,early,late)
        probability = torch.sigmoid(fuse_logits(neural,p,direct_physics)).float().cpu().numpy()
        assert np.isfinite(probability).all()
        sums[start:end,start:end] += probability
        counts[start:end,start:end] += 1
    result = physics.astype(np.float32).copy() if direct_physics else np.zeros_like(sums)
    np.divide(sums,counts,out=result,where=counts>0)
    assert np.isfinite(result).all() and np.array_equal(result,result.T)
    return result


def initialize(pred, cond, bench):
    head, early, late = pred.build_heads(cond['head_physics'],cond['encoding'])
    root = Path(bench)/('professor unified dgrna rinalmo/dgrna' if cond['family']=='DGRNA' else 'rinalmo professor 6way repair')
    name = 'INIT_HEAD_PHYSICS_ON.pt' if cond['family']=='DGRNA' else 'INIT_PHYSICS_ON.pt'
    state = torch.load(root/name,map_location='cpu',weights_only=True)
    if not cond['head_physics']:
        if cond['family']=='DGRNA':
            state.pop('proj_bpp.weight')
        else:
            state['proj.weight'] = state['proj.weight'][:,:2560].clone()
    head.load_state_dict(state)
    torch.nn.init.zeros_(head.out.weight)
    torch.nn.init.zeros_(head.out.bias)
    for module, name in [(early,'INIT_EARLY_ADAPTER.pt'),(late,'INIT_LATE_ADAPTER.pt')]:
        module.load_state_dict(torch.load(root/name,map_location='cpu',weights_only=True))
    return head,early,late


def fingerprint(pred,head,early,late,cond):
    def digest(items):
        h=hashlib.sha256()
        for name,tensor in sorted(items):
            t=tensor.detach().cpu().contiguous()
            h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(t.numpy().tobytes())
        return h.hexdigest()
    common = dict(head.state_dict())
    if cond['family']=='DGRNA':
        common.pop('proj_bpp.weight',None)
    else:
        common['proj.weight']=common['proj.weight'][:,:2560].contiguous()
    return dict(family=cond['family'],shared_head_sha256=digest(common.items()),
                lora_sha256=digest((n,p) for n,p in pred.backbone.named_parameters() if 'lora_' in n),
                early_sha256=digest(early.state_dict().items()),late_sha256=digest(late.state_dict().items()),
                output_zero=not bool(torch.count_nonzero(head.out.weight) or torch.count_nonzero(head.out.bias)))
