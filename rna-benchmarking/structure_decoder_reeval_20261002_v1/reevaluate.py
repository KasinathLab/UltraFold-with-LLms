"""Compare historical contact thresholding with the existing structure decoder.

Loads historical checkpoints; writes only this new evaluation directory.
Both decoders consume the same fresh probabilities, with tau=.5 and min_sep=4.
"""
import argparse
import collections as co
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
BENCH = OUT.parent
DROOT = BENCH / 'professor unified dgrna rinalmo/dgrna'
CROOT = BENCH / 'rinalmo professor 6way repair'
DSRC, CSRC = DROOT / 'source_evidence', CROOT / 'source_evidence'
BPP = BENCH / 'prompt fourteen/run_20260827_071151/full_run/bpp'
HF = Path('/home/vemu9934/.cache/huggingface/hub/models--multimolecule--rinalmo-giga-ss/snapshots/91fb955de36712b0910b4ea058bb08679eb6edf9')
sys.path.insert(0, str(BENCH / 'third_party'))
sys.path.insert(0, str(DSRC))

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def tsv_rows(p):
    with p.open() as f:
        return list(csv.DictReader(f, delimiter='\t'))

def metrics(pred, gold):
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    p = tp / (tp + fp) if tp + fp else float(not gold)
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    return tp, fp, fn, p, r, f

def validate_structure(pred, L):
    endpoints = [i for pair in pred for i in pair]
    assert len(endpoints) == len(set(endpoints)), 'Multiple partners in structure decoder'
    assert all(0 <= i < j < L and j-i >= 4 for i, j in pred)

def initialize(family):
    if family == 'D':
        loader = load_module('dgrna_audited_loader', DSRC / 'dgrna_backbone.py')
        backbone, alphabet, dim = loader.load_dgrna('cuda')
        lora = load_module('lora_dgrna', DSRC / 'lora_dgrna.py')
        lora.inject_lora(backbone, r=32, alpha=32., targets=('in_proj','out_proj','attn_layers','hidden_fc'), verbose=False)
        head_module = load_module('dgrna_audited_head', DSRC / 'dgrna_probe_head.py')
        adapter = load_module('binary_adapter', DSRC / 'binary_adapter.py')
        encoder = load_module('binary_reactivity', DSRC / 'binary_reactivity.py')
        return {'backbone':backbone, 'convert':alphabet.get_batch_converter(), 'dim':dim, 'lora':lora, 'head_module':head_module, 'adapter':adapter, 'encoder':encoder.encode_binary_reactivity}
    from multimolecule import RiNALMoForSecondaryStructurePrediction, RnaTokenizer
    tokenizer = RnaTokenizer.from_pretrained(HF, local_files_only=True)
    backbone = RiNALMoForSecondaryStructurePrediction.from_pretrained(HF, local_files_only=True).to('cuda').eval()
    backbone.model.embeddings.token_dropout = False
    backbone.config.token_dropout = False
    head_module = load_module('rinalmo_audited_head', CSRC / 'rinalmo_probe_head.py')
    adapter = load_module('rinalmo_audited_adapter', CSRC / 'rinalmo_binary_adapter.py')
    return {'backbone':backbone, 'tokenizer':tokenizer, 'head_module':head_module, 'adapter':adapter, 'encoder':adapter.encode_binary_reactivity}

def modules(state, family, cid, checkpoint):
    i = int(cid[1:])
    physics, early_on, late_on = i % 2 == 1, i >= 5, i >= 3
    if family == 'D':
        head = state['head_module'].DGRNAProbeHead(in_dim=state['dim'], hidden=128, n_blocks=4, kernel=5, use_physics=physics).cuda()
        early = state['adapter'].BinaryEarlyAdapter(embed_dim=state['dim']).cuda() if early_on else None
        late = state['adapter'].BinaryLateAdapter(hidden_dim=32).cuda() if late_on else None
        state['lora'].load_lora_state_dict(state['backbone'], checkpoint['lora_state_dict'])
    else:
        head = state['head_module'].RiNALMoProbeHead(in_dim=1280, hidden=128, physics=physics).cuda()
        early = state['adapter'].RiNALMoBinaryEarlyAdapter(embed_dim=1280).cuda() if early_on else None
        late = state['adapter'].RiNALMoBinaryLateAdapter(hidden_dim=32).cuda() if late_on else None
    head.load_state_dict(checkpoint['head_state_dict'])
    if early is not None: early.load_state_dict(checkpoint['early_state_dict'])
    if late is not None: late.load_state_dict(checkpoint['late_state_dict'])
    for mod in [state['backbone'], head, early, late]:
        if mod is not None:
            mod.eval()
            mod.requires_grad_(False)
    return head, early, late, physics

def forward(state, family, row, head, early, late, physics):
    seq, L = row['sequence'], len(row['sequence'])
    b, v = state['encoder'](row['reactivity'])
    b = torch.from_numpy(b).unsqueeze(0).cuda().long()
    v = torch.from_numpy(v).unsqueeze(0).cuda().long()
    bpp = torch.from_numpy(np.load(BPP / f"{row['id']}_bpp.npy")).cuda().float() if physics else None
    if family == 'D':
        _, _, toks = state['convert']([('x', seq)])
        toks = toks.cuda()
        assert toks.shape[1] == L+2
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            if early is not None:
                b_tok, v_tok = torch.zeros_like(toks), torch.zeros_like(toks)
                b_tok[:,1:L+1], v_tok[:,1:L+1] = b, v
                base = state['backbone'].backbone.embedding(toks)
                fused, _ = early(base, b=b_tok, v=v_tok, use_reactivity=True)
                emb = state['backbone'](inputs_embeds=fused.to(state['backbone'].backbone.embedding.weight.dtype))
            else:
                emb = state['backbone'](toks)
            emb = emb[0,1:L+1].float()
        logits = head(emb, bpp=bpp)
        if late is not None: logits, _ = late(logits,b=b,v=v,use_reactivity=True)
    else:
        toks = state['tokenizer'](seq, return_tensors='pt')['input_ids'].cuda()
        assert toks.shape[1] == L+2 and toks.shape[1] <= 1024
        if early is not None:
            b_tok, v_tok = torch.zeros_like(toks), torch.zeros_like(toks)
            b_tok[:,1:L+1], v_tok[:,1:L+1] = b, v
            base = state['backbone'].model.embeddings.word_embeddings(toks)
            fused, _ = early(base,b_tok,v_tok)
            emb = state['backbone'].model(inputs_embeds=fused).last_hidden_state[:,1:L+1,:].float()
        else:
            emb = state['backbone'].model(input_ids=toks).last_hidden_state[:,1:L+1,:].float()
        logits = head(emb,bpp=bpp.unsqueeze(0) if bpp is not None else None)
        if late is not None: logits, _ = late(logits,b,v)
        logits = logits[0]
    assert logits.shape == (L,L) and bool(torch.isfinite(logits).all()), row['id']
    return logits.float()

def evaluate(state, family, cid, epoch, selection, indexed, scorer, pilot):
    root = DROOT if family == 'D' else CROOT
    checkpoint_path = root / f'checkpoints/{cid}/epoch_{epoch}.pt'
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    head, early, late, physics = modules(state,family,cid,checkpoint)
    dest = OUT / ('pilot' if pilot else 'results') / f'{cid}_epoch_{epoch}'
    if dest.exists(): raise RuntimeError(f'Preserving existing evaluation: {dest}')
    dest.mkdir(parents=True)
    total_time = time.monotonic()
    stats = {'contact':[], 'structure':[]}
    decoder_seconds = 0.
    start_vram = torch.cuda.reset_peak_memory_stats()
    fields = ['condition','epoch','rna_id','length','decoder','tp','fp','fn','precision','recall','f1','predicted_pair_count','gold_pair_count','max_partners_per_base']
    with (dest/'per_rna.tsv').open('w') as f, (dest/'predicted_pairs.jsonl').open('w') as pairs_out:
        writer = csv.DictWriter(f,fieldnames=fields,delimiter='\t'); writer.writeheader()
        with torch.inference_mode():
            for idx, rid in enumerate(selection,1):
                row = indexed[rid]; L = len(row['sequence'])
                logits = forward(state,family,row,head,early,late,physics)
                prob = torch.sigmoid(logits).cpu().numpy()
                # Save original float32 logits; no lossy representation is used by either decoder.
                np.save(dest/f'{rid}_logits.npy',logits.cpu().numpy(),allow_pickle=False)
                t = time.monotonic()
                contact = scorer.pairs_threshold(prob,.5,min_sep=4)
                structure = scorer.pairs_deployed(prob,.5,dp_maxlen=600,min_sep=4)
                decoder_seconds += time.monotonic()-t
                validate_structure(structure,L)
                assert structure <= contact
                gold = {(i,j) for i,j in row['pairs'] if j-i >= 4}
                for name, pred in [('contact',contact),('structure',structure)]:
                    values = metrics(pred,gold); stats[name].append(values)
                    deg = co.Counter(i for pair in pred for i in pair)
                    writer.writerow(dict(zip(fields,[cid,epoch,rid,L,name,*values,len(pred),len(gold),max(deg.values(),default=0)])))
                pairs_out.write(json.dumps({'rna_id':rid,'contact':sorted(contact),'structure':sorted(structure)},separators=(',',':'))+'\n')
                if idx%100==0 or idx==len(selection):
                    print(f'{cid} epoch {epoch}: {idx}/{len(selection)} RNAs; elapsed {time.monotonic()-total_time:.1f}s',flush=True)
    summaries = []
    for name, ss in stats.items():
        tp, fp, fn = [sum(s[i] for s in ss) for i in range(3)]
        summaries.append({'condition':cid,'epoch':epoch,'decoder':name,'n_rnas':len(ss),
            'macro_precision':sum(s[3] for s in ss)/len(ss),'macro_recall':sum(s[4] for s in ss)/len(ss),
            'macro_f1':sum(s[5] for s in ss)/len(ss),'micro_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
            'tp':tp,'fp':fp,'fn':fn,'checkpoint_path':str(checkpoint_path),'checkpoint_sha256':sha(checkpoint_path),
            'elapsed_seconds':time.monotonic()-total_time,'decoder_seconds':decoder_seconds,
            'peak_vram_gb':torch.cuda.max_memory_allocated()/1024**3})
    (dest/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    print(f'FINISHED {cid} epoch {epoch}: contact={summaries[0]["macro_f1"]:.6f}; structure={summaries[1]["macro_f1"]:.6f}',flush=True)
    del head,early,late,checkpoint
    gc.collect(); torch.cuda.empty_cache()
    return summaries

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');args=parser.parse_args()
    torch.manual_seed(20261002)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dataset = BENCH/'dataset_35374_plus_22_WITH_SHAPE.json'
    dev_path = CROOT/'RINALMO_MATCHED_DEV_IDS.txt'
    assert sha(dataset)=='3f7150b5594dd0e56481c581c6eef84aab7f3dd5221c0abd751a24906b55b899'
    assert sha(dev_path)=='ce35fde12a00849ace40c2e446754288dd96f94ec617646ac434d40bc2458024'
    dev=dev_path.read_text().splitlines();assert len(dev)==len(set(dev))==1756
    indexed={r['id']:r for r in json.loads(dataset.read_text())}
    selection=dev
    if args.pilot:
        ordered=sorted(dev,key=lambda r:len(indexed[r]['sequence']))
        selection=list(dict.fromkeys([ordered[int((len(ordered)-1)*p)] for p in [0,.25,.5,.75,.9,.95,.98,.99,1]]))
    scorer=load_module('audited_benchmark_real',BENCH/'benchmark_real.py')
    manifest_path=OUT/('pilot_identity.json' if args.pilot else 'identity_manifest.json')
    if manifest_path.exists():raise RuntimeError('Preserving manifest')
    manifest={'task':'historical_checkpoints_paired_decoder_reevaluation','pilot':args.pilot,
        'dataset_sha256':sha(dataset),'dev_ids_sha256':sha(dev_path),'dev_count':len(dev),'evaluated_ids':selection,
        'tau':.5,'min_sep':4,'contact_decoder':'benchmark_real.pairs_threshold',
        'structure_decoder':'benchmark_real.pairs_deployed: nested DP <=600; greedy >600',
        'physics':'unchanged Prompt14 cache; ON in odd numbered conditions',
        'reactivity':'historical SYNTHETIC_BINARY_REACTIVITY_PROXY with original per-backbone encoder',
        'model_training':False,'checkpoint_modification':False,'torch_version':torch.__version__,
        'gpu':torch.cuda.get_device_name(0),'tf32_matmul':True,'tf32_cudnn':True,
        'source_sha256':{str(p):sha(p) for p in [Path(__file__),BENCH/'benchmark_real.py',DSRC/'dgrna_backbone.py',DSRC/'dgrna_probe_head.py',DSRC/'binary_adapter.py',DSRC/'binary_reactivity.py',DSRC/'lora_dgrna.py',CSRC/'rinalmo_probe_head.py',CSRC/'rinalmo_binary_adapter.py']}}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    summaries=[]
    for family in ['D','C']:
        state=initialize(family)
        cids=[family+'5'] if args.pilot else [family+str(i) for i in range(1,7)]
        for cid in cids:
            for epoch in ([3] if args.pilot else [1,2,3]):
                summaries+=evaluate(state,family,cid,epoch,selection,indexed,scorer,args.pilot)
        if family=='D':
            sys.modules['dgrna_audited_loader']._CACHE.clear()
        del state
        gc.collect();torch.cuda.empty_cache()
    p=OUT/('pilot_summary.json' if args.pilot else 'all_epoch_summary.json')
    p.write_text(json.dumps(summaries,indent=2)+'\n')
    print('ALL REQUESTED CHECKPOINTS EVALUATED',flush=True)

if __name__=='__main__':main()
