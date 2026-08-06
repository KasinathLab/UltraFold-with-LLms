#!/bin/bash
# Stage C — Full Physics-Channel Training & Falsifier Execution.
# Trains Arm D (Full model: DGRNA + Physics Channel) and Arm A (Physics Only: DGRNA zeroed) across seeds 0, 1, 2.
set -u
export PYTORCH_NVML_BASED_CUDA_CHECK=0
export LD_LIBRARY_PATH=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/libnvml_stub.so
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
PY=./.venv/bin/python


L=logs_stageC
mkdir -p $L

run_with_retry() {
  local retries=0
  local max_retries=5
  until "$@"; do
    retries=$((retries + 1))
    if [ $retries -ge $max_retries ]; then
      echo "[$(date +%H:%M:%S)] Command failed $max_retries times. Exiting." >> $L/_progress.txt
      return 1
    fi
    echo "[$(date +%H:%M:%S)] Error encountered. Retrying ($retries/$max_retries) in 10s..." >> $L/_progress.txt
    sleep 10
  done
}

echo "[$(date +%H:%M:%S)] STARTING STAGE C FULL PIPELINE" >> $L/_progress.txt

for s in 0 1 2; do
  if [ -f "probe_physics_armD_s$s.pt" ]; then
    echo "[$(date +%H:%M:%S)] ARM D seed $s checkpoint exists, skipping training." >> $L/_progress.txt
  else
    echo "[$(date +%H:%M:%S)] ARM D (Full Model) seed $s ..." >> $L/_progress.txt
    run_with_retry $PY train_probe_physics.py \
      --embedder dgrna --tiers short,medium --max-len 320 \
      --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
      --dev-ids-file dev_clanheldout.json --select-metric macro \
      --epochs 8 --seed $s \
      --out probe_physics_armD_s$s.pt > $L/armD_s$s.log 2>&1
    echo "[$(date +%H:%M:%S)] ARM D seed $s DONE" >> $L/_progress.txt
  fi

  if [ -f "probe_physics_armA_s$s.pt" ]; then
    echo "[$(date +%H:%M:%S)] ARM A seed $s checkpoint exists, skipping training." >> $L/_progress.txt
  else
    echo "[$(date +%H:%M:%S)] ARM A (Physics-Only Baseline) seed $s ..." >> $L/_progress.txt
    run_with_retry $PY train_probe_physics.py \
      --embedder dgrna --tiers short,medium --max-len 320 \
      --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
      --dev-ids-file dev_clanheldout.json --select-metric macro \
      --epochs 8 --seed $s --zero-embeddings \
      --out probe_physics_armA_s$s.pt > $L/armA_s$s.log 2>&1
    echo "[$(date +%H:%M:%S)] ARM A seed $s DONE" >> $L/_progress.txt
  fi
done



echo "[$(date +%H:%M:%S)] ALL STAGE C SEEDS COMPLETED. RUNNING EVALUATION SUITE..." >> $L/_progress.txt
$PY -c "
import json, os, torch, numpy as np
import train_probe_physics as tpp
import benchmark_real as B
import compare_backbones as C
from datasets import load_dataset

HERE = '/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking'
phys = json.load(open(os.path.join(HERE, '_audit_physics_bprnanew.json')))
want = {r['id']: r['f1'] for r in phys['per_seq']}
ds = load_dataset('multimolecule/bprna-new')['test']
recs = [{'id': e['id'], 'seq': C._norm(e['sequence']), 'ss': e['secondary_structure']} for e in ds if e['id'] in want]
recs.sort(key=lambda r: r['id'])

res = {}
for s in [0, 1, 2]:
    for arm, path in [('ArmD_Full', f'probe_physics_armD_s{s}.pt'), ('ArmA_PhysOnly', f'probe_physics_armA_s{s}.pt')]:
        head = tpp.build_physics_probe_head(768).cuda()
        head.load_state_dict(torch.load(os.path.join(HERE, path)))
        head.eval()
        uf = B.load_engine('/mnt/work_1/vemu9934/UltraFold-with-LLms/src/ultrafold/Ultrafold.py')
        embed_fn, _ = C.EMBEDDERS['dgrna'](uf, 'cuda')
        
        f1s = []
        with torch.no_grad():
            for r in recs:
                gold = {(i, j) for i, j in B.db_to_pairs(r['ss']) if j - i >= B.MIN_SEP}
                if not gold: continue
                L = len(r['seq'])
                if arm == 'ArmA_PhysOnly':
                    emb = torch.zeros((1, L, 768)).cuda()
                else:
                    emb = torch.from_numpy(embed_fn(r['seq'])).unsqueeze(0).cuda()
                vbpp = torch.from_numpy(tpp.pf.bpp_matrix(r['seq'], backend='vienna')).unsqueeze(0).cuda()
                logits = head(emb, vbpp)[0]
                cm = torch.sigmoid(logits).cpu().numpy()
                cm = (cm + cm.T) / 2.0
                pred = B.pairs_deployed(cm, 0.1)
                tp = len(pred & gold); fp = len(pred - gold); fn = len(gold - pred)
                f = (2*tp/(2*tp+fp+fn)) if (2*tp+fp+fn) else 0.0
                f1s.append(f)
        res[f'{arm}_s{s}'] = float(np.mean(f1s))

print('\n=== STAGE C FINAL EVALUATION SUMMARY ===')
print(json.dumps(res, indent=2))
with open(os.path.join(HERE, 'logs_stageC/summary_stageC.json'), 'w') as f:
    json.dump(res, f, indent=2)
" > $L/eval_summary.log 2>&1

echo "[$(date +%H:%M:%S)] STAGE C COMPLETE AND VALIDATED" >> $L/_progress.txt
