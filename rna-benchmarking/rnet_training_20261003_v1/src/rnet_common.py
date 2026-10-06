"""Strict local inference using the official pinned RNet reactivity checkpoint."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parent
BENCH=ROOT.parent
REPO=ROOT/'rnet-inference'
ARCH=REPO/'RibonanzaNet'
WEIGHTS=REPO/'RibonanzaNet-Weights/RibonanzaNet.pt'
TOKENS={c:i for i,c in enumerate('ACGU')}
CHANNELS=['2A3_SHAPE','DMS']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def dataset():
    p=BENCH/'dataset_35374_plus_22_WITH_SHAPE.json'
    assert sha(p)=='3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899'
    indexed={r['id']:r for r in json.loads(p.read_text())}
    base=BENCH/'rinalmo professor 6way repair'
    train=base/'RINALMO_MATCHED_TRAIN_IDS.txt';dev=base/'RINALMO_MATCHED_DEV_IDS.txt'
    assert sha(train)=='f05a5500562631526525128dd2a561b532ce15f19f91e396b6ebea030ec60c6a'
    assert sha(dev)=='ce35fde12a00849ace40c2e446754288dd96f94ec617646ac434d40bc2458024'
    ids=[('train',rid) for rid in train.read_text().splitlines()]+[('dev',rid) for rid in dev.read_text().splitlines()]
    assert len(ids)==len({rid for _,rid in ids})==35112
    return indexed,ids

def load_model():
    sys.path.insert(0,str(ARCH))
    from Network import RibonanzaNet
    config=yaml.safe_load((ARCH/'configs/pairwise.yaml').read_text())
    model=RibonanzaNet(SimpleNamespace(**config))
    state=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model=model.cuda().eval().requires_grad_(False)
    return model,config

def infer(model,seqs):
    lengths={len(seq) for seq in seqs}
    assert len(lengths)==1,'Only exact-length batches are allowed; no padding'
    if any(set(seq)-TOKENS.keys() for seq in seqs):
        raise ValueError('Unsupported nucleotide; do not substitute a canonical base')
    tokens=torch.tensor([[TOKENS[c] for c in seq] for seq in seqs],dtype=torch.long,device='cuda')
    torch.cuda.synchronize()
    with torch.inference_mode():
        values=model(tokens,torch.ones_like(tokens))
    torch.cuda.synchronize()
    values=values.float().cpu().numpy()
    expected=(len(seqs),next(iter(lengths)),2)
    assert values.shape==expected and np.isfinite(values).all()
    return values

def base_identity():
    import subprocess
    commit=lambda p:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
    assert commit(REPO)=='25996e720f25fc3c0c7e9679a45d54ff2d5f5500'
    assert commit(ARCH)=='efebd44e79615fb23f685971875e8903b04cbdce'
    return {'repository':'https://github.com/DasLab/rnet-inference','wrapper_commit':commit(REPO),
        'architecture_repository':'https://github.com/Shujun-He/RibonanzaNet','architecture_commit':commit(ARCH),
        'weights_path':str(WEIGHTS),'weights_bytes':WEIGHTS.stat().st_size,'weights_sha256':sha(WEIGHTS),
        'output_channels':CHANNELS,'conditioning_channel':'2A3_SHAPE, column 0','dtype':'FP32, no autocast',
        'input':'sequence only; official ACGU token mapping; no BOS/EOS; no truncation or windowing',
        'ambiguous_sequence_policy':'USER_APPROVED: preserve RNA; entire RNet profile MISSING',
        'batching_policy':'exact-length batches only; no padding',
        'source_sha256':{str(p):sha(p) for p in [REPO/'src/rnet_shape.py',REPO/'src/utils.py',ARCH/'Network.py',ARCH/'dropout.py',ARCH/'configs/pairwise.yaml',Path(__file__)]},
        'experimental_measurement':False,'prior_training_exposure':'UNKNOWN_PENDING_AUDIT'}
