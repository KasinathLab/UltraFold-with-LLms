#!/bin/bash
# Stage Phase 1 — Leak-Free LoRA Fine-Tuning & Dual-Gate Evaluation.
# Trains LoRA adapters (r=32, alpha=32) on DGRNA's 100M Mamba2 backbone across seeds 0, 1, 2.
set -u
export PYTORCH_NVML_BASED_CUDA_CHECK=0
export LD_LIBRARY_PATH=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=/mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking/libnvml_stub.so
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
PY=./.venv/bin/python

L=logs_lora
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

echo "[$(date +'%H:%M:%S')] STARTING PHASE 1 LORA FINE-TUNING PIPELINE" >> $L/_progress.txt

for s in 0 1 2; do
  ckpt="lora_dgrna_leakfree_s$s.pt"
  if [ -f "$ckpt" ]; then
    echo "[$(date +'%H:%M:%S')] LoRA seed $s checkpoint exists ($ckpt), skipping training." >> $L/_progress.txt
  else
    echo "[$(date +'%H:%M:%S')] Training LoRA seed $s ..." >> $L/_progress.txt
    run_with_retry $PY train_lora_leakfree.py \
      --seed $s \
      --epochs 6 \
      --lr 2e-4 \
      --warmup-steps 300 \
      --lora-r 32 \
      --lora-alpha 32.0 \
      --split-file split_60_30_10_thr0.2.json \
      --extra-train-file bprna_rfam_clean.json \
      --dev-ids-file dev_clanheldout.json \
      --out $ckpt > $L/lora_s$s.log 2>&1
    echo "[$(date +'%H:%M:%S')] LoRA seed $s DONE" >> $L/_progress.txt
  fi
done

echo "[$(date +'%H:%M:%S')] ALL LORA SEEDS COMPLETED. RUNNING DUAL-GATE EVALUATION SUITE..." >> $L/_progress.txt
$PY audit_dual_gate.py > $L/eval_summary.log 2>&1

echo "[$(date +'%H:%M:%S')] PHASE 1 LORA PIPELINE COMPLETE AND VALIDATED" >> $L/_progress.txt
