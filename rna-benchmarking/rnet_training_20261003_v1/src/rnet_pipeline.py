"""Matched structural predictors with genuine cached RNet signals and optional LoRA.

The canonical sequence, gold pairs, frozen BPP and historic head architectures
are retained. Encodings differ only in the representation of column-0 2A3.
"""
from contextlib import nullcontext
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F
import rnet_common as R

DSRC=R.BENCH/'professor unified dgrna rinalmo/dgrna/source_evidence'
CSRC=R.BENCH/'rinalmo professor 6way repair/source_evidence'
HF=Path('/home/vemu9934/.cache/huggingface/hub/models--multimolecule--rinalmo-giga-ss/snapshots/91fb955de36712b0910b4ea058bb08679eb6edf9')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def encode_signal(raw_2a3,valid,encoding):
    raw=np.asarray(raw_2a3,dtype=np.float32);valid=np.asarray(valid,dtype=np.uint8)
    assert raw.ndim==valid.ndim==1 and raw.shape==valid.shape
    assert np.all((valid==0)|(valid==1))
    assert np.isfinite(raw[valid!=0]).all()
    signal=np.zeros_like(raw)
    positions=np.flatnonzero(valid)
    if encoding=='continuous':signal[positions]=raw[positions]
    elif encoding=='binary':
        if len(positions)>1:
            ranks=rankdata(raw[positions],method='average')
            signal[positions]=((ranks-1)/(len(positions)-1)>=.5).astype(np.float32)
    elif encoding!='none':raise ValueError(encoding)
    return signal,valid.astype(np.float32)

def features(signal,valid):
    # Sanitize invalid positions BEFORE multiplying; NaN*0 would still be NaN.
    signal=torch.where(valid>0,signal,torch.zeros_like(signal))
    f1=signal*valid
    pad=F.pad(f1,(2,2));vp=F.pad(valid,(2,2))
    kernel=torch.ones(1,1,5,device=signal.device,dtype=torch.float32)
    sums=F.conv1d(pad.unsqueeze(1),kernel).squeeze(1)
    count=F.conv1d(vp.unsqueeze(1),kernel).squeeze(1)
    avg=torch.where(count>0,sums/count.clamp(min=1),torch.zeros_like(sums))*valid
    p=F.pad(f1,(1,1));v=F.pad(valid,(1,1))
    gradient=(p[:,2:]-p[:,:-2]).abs()/2
    keep=(v[:,2:]>0)&(v[:,:-2]>0)&(valid>0)
    gradient=torch.where(keep,gradient,torch.zeros_like(gradient))
    return torch.stack([f1,avg,gradient],dim=1)

class SignalEarlyAdapter(nn.Module):
    def __init__(self,dim):
        super().__init__();self.conv1=nn.Conv1d(3,128,5,padding=2)
        self.act=nn.GELU();self.conv2=nn.Conv1d(128,dim,1,bias=False)
        nn.init.zeros_(self.conv2.weight)
    def forward(self,emb,signal,valid):
        signal=signal.to(device=emb.device,dtype=torch.float32)
        valid=valid.to(device=emb.device,dtype=torch.float32)
        delta=self.conv2(self.act(self.conv1(features(signal,valid)))).transpose(1,2)
        delta=delta*valid.unsqueeze(-1)
        return emb+delta,delta

class SignalLateAdapter(nn.Module):
    def __init__(self):
        super().__init__();self.fc1=nn.Linear(2,32);self.act=nn.GELU();self.fc2=nn.Linear(32,1,bias=False)
        nn.init.zeros_(self.fc2.weight)
    def forward(self,logits,signal,valid):
        signal=torch.where(valid>0,signal,torch.zeros_like(signal))
        left,right=signal[:,None],signal[None,:]
        a,b=torch.broadcast_tensors(left,right)
        pair=torch.stack([torch.minimum(a,b),torch.maximum(a,b)],dim=-1)
        delta=self.fc2(self.act(self.fc1(pair))).squeeze(-1)
        delta=delta*(valid[:,None]*valid[None,:])
        delta=(delta+delta.T)/2
        return logits+delta,delta

class LoRALinear(nn.Module):
    def __init__(self,base,rank=32,alpha=32):
        super().__init__();self.base=base.requires_grad_(False);self.scaling=alpha/rank;self.enabled=True
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=5**.5)
    def forward(self,x):
        base=self.base(x)
        if not self.enabled:return base
        delta=F.linear(F.linear(x.float(),self.lora_A),self.lora_B)*self.scaling
        return base+delta.to(base.dtype)

def inject_rinalmo_lora(backbone):
    backbone.requires_grad_(False)
    names=[n for n,m in backbone.model.named_modules() if isinstance(m,nn.Linear)
        and n.startswith('encoder.layer.') and n.endswith(('.attention.self.query','.attention.self.value'))]
    assert len(names)==66
    modules=dict(backbone.model.named_modules())
    for name in names:
        parent,_,attr=name.rpartition('.')
        setattr(modules[parent],attr,LoRALinear(getattr(modules[parent],attr)))
    return names

class Predictor:
    def __init__(self,family,lora=True):
        self.family=family;self.lora=lora;self.dim=768 if family=='DGRNA' else 1280
        if family=='DGRNA':
            sys.path.insert(0,str(R.BENCH/'third_party'))
            loader=module('rnet_dgrna_loader',DSRC/'dgrna_backbone.py')
            self.backbone,alphabet,_=loader.load_dgrna('cuda');self.convert=alphabet.get_batch_converter()
            self.lora_module=module('rnet_dgrna_lora',DSRC/'lora_dgrna.py')
            self.lora_module.inject_lora(self.backbone,r=32,alpha=32.,targets=('in_proj','out_proj','attn_layers','hidden_fc'),verbose=False)
            self.head_module=module('rnet_dgrna_head',DSRC/'dgrna_probe_head.py')
        elif family=='RiNALMo':
            from multimolecule import RiNALMoForSecondaryStructurePrediction,RnaTokenizer
            self.tokenizer=RnaTokenizer.from_pretrained(HF,local_files_only=True)
            self.backbone=RiNALMoForSecondaryStructurePrediction.from_pretrained(HF,local_files_only=True).cuda().eval()
            self.backbone.model.embeddings.token_dropout=False;self.backbone.config.token_dropout=False
            self.lora_names=inject_rinalmo_lora(self.backbone)
            self.head_module=module('rnet_rinalmo_head',CSRC/'rinalmo_probe_head.py')
        else:raise ValueError(family)
        self.backbone.eval()
        for name,p in self.backbone.named_parameters():p.requires_grad_('lora_' in name and lora)
        for m in self.backbone.modules():
            if isinstance(m,LoRALinear):m.enabled=lora
        self.activation_checkpointing=False

    def enable_long_checkpointing(self):
        """Retain eval-mode arithmetic; recompute long-RNA layer activations."""
        if self.family!='RiNALMo' or self.activation_checkpointing:return
        from torch.utils.checkpoint import checkpoint
        for layer in self.backbone.model.encoder.layer:
            original=layer.forward
            def checked(*args,_original=original,**kwargs):
                if torch.is_grad_enabled() and args[0].shape[1]>600:
                    return checkpoint(_original,*args,use_reentrant=False,**kwargs)
                return _original(*args,**kwargs)
            layer.forward=checked
        self.activation_checkpointing=True

    def build_heads(self,physics,encoding):
        if self.family=='DGRNA':head=self.head_module.DGRNAProbeHead(in_dim=768,hidden=128,n_blocks=4,kernel=5,use_physics=physics).cuda()
        else:head=self.head_module.RiNALMoProbeHead(in_dim=1280,hidden=128,physics=physics).cuda()
        early=SignalEarlyAdapter(self.dim).cuda() if encoding!='none' else None
        late=SignalLateAdapter().cuda() if encoding!='none' else None
        return head,early,late

    def forward(self,seq,signal,valid,bpp,head,early,late,amp=False):
        L=len(seq);signal=torch.as_tensor(signal,dtype=torch.float32,device='cuda')
        valid=torch.as_tensor(valid,dtype=torch.float32,device='cuda')
        assert signal.shape==valid.shape==(L,) and torch.isfinite(signal).all()
        if self.family=='DGRNA':
            _,_,toks=self.convert([('x',seq)]);toks=toks.cuda();assert toks.shape[1]==L+2
            with torch.amp.autocast('cuda',dtype=torch.bfloat16):
                if early is not None:
                    s=F.pad(signal,(1,1)).unsqueeze(0);v=F.pad(valid,(1,1)).unsqueeze(0)
                    emb=self.backbone.backbone.embedding(toks);fused,_=early(emb,s,v)
                    h=self.backbone(inputs_embeds=fused.to(self.backbone.backbone.embedding.weight.dtype))
                else:h=self.backbone(toks)
                h=h[0,1:L+1].float()
            logits=head(h,bpp=bpp)
        else:
            tokens=self.tokenizer(seq,return_tensors='pt')['input_ids'].cuda();assert tokens.shape[1]==L+2 and tokens.shape[1]<=1024
            with torch.amp.autocast('cuda',dtype=torch.bfloat16) if amp else nullcontext():
                if early is not None:
                    emb=self.backbone.model.embeddings.word_embeddings(tokens)
                    s=F.pad(signal,(1,1)).unsqueeze(0);v=F.pad(valid,(1,1)).unsqueeze(0)
                    fused,_=early(emb,s,v);h=self.backbone.model(inputs_embeds=fused).last_hidden_state[:,1:L+1].float()
                else:h=self.backbone.model(input_ids=tokens).last_hidden_state[:,1:L+1].float()
            logits=head(h,bpp=bpp.unsqueeze(0) if bpp is not None else None)[0]
        if late is not None:logits,_=late(logits,signal,valid)
        assert logits.shape==(L,L)
        return logits

    def trainable_groups(self,head,early,late):
        lora=[p for n,p in self.backbone.named_parameters() if 'lora_' in n and p.requires_grad]
        other=list(head.parameters())
        for m in [early,late]:
            if m is not None:other+=list(m.parameters())
        groups=[{'params':other,'lr':1e-4,'role':'head_adapters'}]
        if lora:groups.insert(0,{'params':lora,'lr':5e-5,'role':'lora'})
        return groups
