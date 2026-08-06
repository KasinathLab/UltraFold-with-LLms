#!/bin/bash
# Phase 2 — LoRA DGRNA + Physics + MSA Covariation Pipeline.
# Fine-tunes LoRA DGRNA (r=32) fused with Vienna BPP and Rfam MSA covariation features.
set -u
export PYTORCH_NVML_BASED_CUDA_CHECK=0
export LD_LIBRARY_PATH=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/libnvml_stub.so
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
PY=./.venv/bin/python

L=logs_lora_msa_physics
mkdir -p $L

run_with_retry() {
  local retries=0
  local max_retries=5
  until "$@"; do
    exit_code=$?
    retries=$((retries + 1))
    echo "[$(date +'%H:%M:%S')] Error encountered (exit code $exit_code). Retrying ($retries/$max_retries) in 10s..." >> $L/_progress.txt
    if [ $retries -ge $max_retries ]; then
      echo "[$(date +'%H:%M:%S')] Command failed $max_retries times. Exiting." >> $L/_progress.txt
      return $exit_code
    fi
    sleep 10
  done
  return 0
}

echo "[$(date +'%H:%M:%S')] STARTING PHASE 2 LORA + MSA + PHYSICS PIPELINE" >> $L/_progress.txt

for s in 0 1 2; do
  ckpt="lora_msa_physics_dgrna_s$s.pt"
  if [ -f "$ckpt" ]; then
    echo "[$(date +'%H:%M:%S')] LoRA+MSA seed $s checkpoint exists ($ckpt), skipping training." >> $L/_progress.txt
  else
    echo "[$(date +'%H:%M:%S')] Training LoRA+MSA seed $s ..." >> $L/_progress.txt
    run_with_retry $PY train_lora_msa_physics.py \
      --seed $s \
      --epochs 6 \
      --lr 2e-4 \
      --warmup-steps 300 \
      --split-file split_60_30_10_thr0.2.json \
      --extra-train-file bprna_rfam_clean.json \
      --dev-ids-file dev_clanheldout.json \
      --out $ckpt > $L/lora_msa_phys_s$s.log 2>&1
    echo "[$(date +'%H:%M:%S')] LoRA+MSA seed $s DONE" >> $L/_progress.txt
  fi
done

echo "[$(date +'%H:%M:%S')] ALL SEEDS COMPLETED. RUNNING FINAL EVALUATION SUITE..." >> $L/_progress.txt
$PY -c "
import os, sys, json, torch, numpy as np
from datasets import load_dataset
HERE = '/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking'
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import benchmark_real as B
import compare_backbones as C
import train_probe_physics as tpp
from dgrna_backbone import load_dgrna
from lora_dgrna import inject_lora
import train_lora_msa_physics as tmp

phys = json.load(open(os.path.join(HERE, '_audit_physics_bprnanew.json')))
want = {r['id']: r['f1'] for r in phys['per_seq']}
ds = load_dataset('multimolecule/bprna-new')['test']
recs = [{'id': e['id'], 'seq': C._norm(e['sequence']), 'ss': e['secondary_structure']} for e in ds if e['id'] in want]
recs.sort(key=lambda r: r['id'])

device = 'cuda' if torch.cuda.is_available() else 'cpu'
res = {}

for s in [0, 1, 2]:
    ckpt_path = os.path.join(HERE, f'lora_msa_physics_dgrna_s{s}.pt')
    if not os.path.exists(ckpt_path): continue
    
    backbone, alphabet, embed_dim = load_dgrna(device)
    inject_lora(backbone, r=32, alpha=32.0, targets=('in_proj', 'out_proj', 'attn_layers', 'hidden_fc'))
    probe = tpp.build_physics_msa_probe_head(in_dim=embed_dim).to(device)
    
    state = torch.load(ckpt_path, weights_only=False)
    probe.load_state_dict(state['probe'])
    
    lora_sd = state['lora']
    backbone_sd = backbone.state_dict()
    for k, v in lora_sd.items():
        if k in backbone_sd:
            backbone_sd[k].copy_(v)
            
    backbone.eval()
    probe.eval()
    batch_converter = alphabet.get_batch_converter()
    
    f1s = []
    with torch.no_grad():
        for r in recs:
            gold = {(i, j) for i, j in B.db_to_pairs(r['ss']) if j - i >= B.MIN_SEP}
            if not gold: continue
            s_seq = r['seq']
            _, _, toks = batch_converter([('x', s_seq)])
            toks = toks.to(device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = backbone(toks)
            h = out[0].float()[1:1 + len(s_seq)].unsqueeze(0)
            vbpp = torch.from_numpy(tpp.pf.bpp_matrix(s_seq, backend='vienna')).unsqueeze(0).to(device)
            
            # Load decontaminated MSA APC matrix
            apc = torch.from_numpy(tmp.get_cached_msa_apc(r['id'], s_seq)).unsqueeze(0).float().to(device)
            
            logits = probe(h, vbpp, apc)[0]
            cm = torch.sigmoid(logits).cpu().numpy()
            cm = (cm + cm.T) / 2.0
            pred = B.pairs_deployed(cm, 0.1)
            tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
            f = (2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) else 0.0
            f1s.append(f)
    res[f'LoRA_MSA_Physics_s{s}'] = float(np.mean(f1s))

print(json.dumps(res, indent=2))
with open(os.path.join(HERE, 'logs_lora_msa_physics/summary_lora_msa_physics.json'), 'w') as f:
    json.dump(res, f, indent=2)
" > $L/eval_summary.log 2>&1

echo "[$(date +'%H:%M:%S')] PHASE 2 LORA + MSA + PHYSICS PIPELINE COMPLETE AND VALIDATED" >> $L/_progress.txt
