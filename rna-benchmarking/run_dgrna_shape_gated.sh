#!/bin/bash
# Retraining DGRNA with Gated SHAPE Reactivity Fusion + EternaFold BPP Physics Fusion Pipeline.
set -u
export PYTORCH_NVML_BASED_CUDA_CHECK=0
export LD_LIBRARY_PATH=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/libnvml_stub.so
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
PY="./.venv/bin/python -u"

L=logs_dgrna_shape_gated
mkdir -p $L

s=0
ckpt="lora_dgrna_shape_gated_s$s.pt"

echo "[$(date +'%H:%M:%S')] STARTING GATED SHAPE-IN-BACKBONE TRAINING (Seed $s)" >> $L/_progress.txt

$PY train_dgrna_shape_gated.py \
  --seed $s \
  --epochs 6 \
  --lr 2e-4 \
  --warmup-steps 300 \
  --split-file split_60_30_10_thr0.2.json \
  --extra-train-file bprna_rfam_clean.json \
  --dev-ids-file dev_clanheldout.json \
  --out $ckpt >> $L/shape_gated_s$s.log 2>&1

echo "[$(date +'%H:%M:%S')] GATED SHAPE-in-backbone Seed $s DONE" >> $L/_progress.txt
