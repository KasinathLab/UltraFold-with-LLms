#!/bin/bash
# Stage A — plain leak-free heads. Usage: ./run_stageA.sh <seed> [<seed> ...]
# For each seed: band head (short/medium, family-disjoint dev, macro-F1) then tiled head
# (medium/long/xl, cluster-disjoint split-val). Fresh random init. Sequential (one DGRNA at a time).
set -u
cd /mnt/work_1/vemu9934/UltraFold-with-LLms/rna-benchmarking
PY=./.venv/bin/python
L=logs_stageA
for s in "$@"; do
  echo "[$(date +%H:%M:%S)] BAND seed $s ..." >> $L/_progress.txt
  $PY train_probe.py --embedder dgrna --tiers short,medium --max-len 320 \
    --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
    --dev-ids-file dev_clanheldout.json --select-metric macro \
    --train-n 0 --epochs 8 --seed $s \
    --out probe_dgrna_leakfree_band_s$s.pt > $L/band_s$s.log 2>&1
  echo "[$(date +%H:%M:%S)] BAND seed $s DONE (rc=$?)" >> $L/_progress.txt
  echo "[$(date +%H:%M:%S)] TILED seed $s ..." >> $L/_progress.txt
  $PY train_probe_tiled.py --embedder dgrna --tiers medium,long,xl \
    --split-file split_60_30_10_thr0.2.json --extra-train-file bprna_rfam_clean.json \
    --seed $s \
    --out probe_dgrna_leakfree_tiled_s$s.pt > $L/tiled_s$s.log 2>&1
  echo "[$(date +%H:%M:%S)] TILED seed $s DONE (rc=$?)" >> $L/_progress.txt
done
echo "[$(date +%H:%M:%S)] SEEDS [$*] ALL DONE" >> $L/_progress.txt
